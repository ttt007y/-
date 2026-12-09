# -*- coding: utf-8 -*-
"""btlib.py —— B 部分回测引擎（共享模块）
约定：
  * shares 记账：持仓以"份额"保存，市值 = Σ shares × 复权价（缺失价格 ffilled，即停牌/退市后冻结）
  * 调仓日按当日收盘价成交，成本 = 单边换手率 × cost_bps/1e4
  * 每期净值在构造上首尾相接，并用 assert 校验
"""
import pandas as pd, numpy as np

def zscore(s):
    s = s.astype(float); sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and np.isfinite(sd) and sd > 0 else s * np.nan

def build_picks(fac, d, model, n=30):
    """返回 (入选代码list, 该期可投票池大小)"""
    x = fac[(fac.trade_date == d) & fac.tradable].copy()
    if model == "BM":
        x = x.dropna(subset=["size", "bp"])
        x["score"] = zscore(x["size"]) + zscore(x["bp"])
    elif model == "RM":
        x = x.dropna(subset=["size", "bp", "TM2_neu"])
        x["score"] = zscore(x["size"]) + zscore(x["bp"]) + zscore(x["TM2_neu"])
    elif model == "TM2":
        x = x.dropna(subset=["TM2_neu"]); x["score"] = x["TM2_neu"]
    elif model == "TM2RAW":
        x = x.dropna(subset=["TM2"]); x["score"] = x["TM2"]
    elif model == "STRONG":     # MOM 前50% 中 TC_z 最高的 30 只
        x = x.dropna(subset=["MOM_z", "TC_z"]); x = x[x["MOM_z"] >= x["MOM_z"].median()]
        x["score"] = x["TC_z"]
    elif model == "STRONG_NEU":
        x = x.dropna(subset=["MOM_z", "TC_neu"]); x = x[x["MOM_z"] >= x["MOM_z"].median()]
        x["score"] = x["TC_neu"]
    elif model == "MOM":
        x = x.dropna(subset=["MOM_z"]); x["score"] = x["MOM_z"]
    x = x.sort_values("score", ascending=False)
    return x.head(n).ts_code.tolist(), len(x)

def backtest(fac, ret, reb, model, n=30, cost_bps=0.0, cutoff=20241031, exec_lag=0):
    """exec_lag=0：调仓日收盘成交（研报口径）；exec_lag=1：信号取调仓日收盘，次日收盘成交（防未来函数对照）"""
    shares, px_now, V = {}, {}, 1.0
    nav_list, logs = [], []
    periods = [d for d in reb if d <= cutoff]
    for k, d0 in enumerate(periods):
        d1 = periods[k + 1] if k + 1 < len(periods) else cutoff
        if d1 <= d0: continue
        codes, pool_n = build_picks(fac, d0, model, n)
        # 1) 调仓前市值（旧持仓按最后可知价，等价于 d0 当日或之前最后成交价）
        V_before = sum(sh * px_now[c] for c, sh in shares.items()) if shares else V
        if not np.isfinite(V_before) or V_before <= 0:
            raise ValueError(f"V_before 异常 {d0} {V_before}")
        # 2) 单边换手率：Σ|Δw|/2
        old_w = pd.Series({c: sh * px_now[c] / V_before for c, sh in shares.items()})
        new_w = pd.Series(1.0 / len(codes), index=codes)
        idx = new_w.index.union(old_w.index)
        turn = 0.5 * (new_w.reindex(idx, fill_value=0) - old_w.reindex(idx, fill_value=0)).abs().sum()
        cost = turn * cost_bps / 1e4
        V_after = V_before * (1 - cost)
        # 3) 成交日用哪一天：0 = 调仓日收盘；1 = 下一交易日收盘
        px_date = d0
        if exec_lag:
            nxt = ret.loc[ret.trade_date > d0, "trade_date"]
            px_date = int(nxt.min()) if len(nxt) else d0
            px_date = min(px_date, d1)
        px = ret[ret.trade_date == px_date].set_index("ts_code")["close_adj"]
        shares = {}
        valid = [c for c in codes if np.isfinite(px.get(c, np.nan)) and px.get(c, 0) > 0]
        for c in valid:
            p = px[c]; shares[c] = V_after / len(valid) / p; px_now[c] = p
        if not valid:
            raise ValueError(f"d0={d0} 无可成交标的")
        # 4) 持有期逐日估值
        seg = ret[(ret.trade_date >= px_date) & (ret.trade_date <= d1) & ret.ts_code.isin(list(shares))]
        P = seg.pivot_table(index="trade_date", columns="ts_code", values="close_adj", aggfunc="last")
        P = P.reindex(columns=list(shares))
        base = pd.Series({c: px_now[c] for c in P.columns})
        P = pd.concat([pd.DataFrame([base.values], index=[px_date], columns=P.columns), P]).sort_index().ffill()
        val = P.mul(pd.Series(shares).reindex(P.columns), axis=1).sum(axis=1)
        scale = V_after / val.iloc[0]
        val = val * scale if np.isfinite(scale) else val
        nav_list.append(val)
        # 5) 期末更新价格
        px_now = {c: float(P[c].dropna().iloc[-1]) for c in P.columns if P[c].notna().any()}
        V = float(val.iloc[-1])
        logs.append({"rebalance_date": int(d0), "exec_date": int(px_date), "next_date": int(d1),
                     "n_pick": len(codes), "n_valid": len(valid), "pool_size": int(pool_n), "turnover": float(turn),
                     "cost": float(cost), "value_before": float(V_before), "value_after": float(V_after),
                     "value_end": V, "picks": ",".join(codes)})
    nav = pd.concat(nav_list).sort_index()
    nav = nav[~nav.index.duplicated(keep="last")]
    nav = nav / nav.iloc[0]
    log = pd.DataFrame(logs)
    # 一致性校验：期末 == 下一期期初
    d = np.abs(log.value_end.values[:-1] / log.value_before.values[1:] - 1)
    assert d.max() < 1e-5, f"净值链断裂，最大偏差 {d.max():.2e} @ 第{int(np.argmax(d))}期"
    return nav, log

def weekly(nav):
    dt = pd.to_datetime(nav.index.astype(str), format="%Y%m%d")
    df = pd.DataFrame({"date": dt, "nav": nav.values})
    df["wk"] = df["date"].dt.to_period("W")
    out = df.groupby("wk", as_index=False).agg(date=("date", "last"), nav=("nav", "last"))
    out["week"] = out["wk"].astype(str)
    out["ret"] = out["nav"].pct_change()
    return out[["week", "date", "nav", "ret"]]

def period_returns(nav, log):
    """逐期（半年）收益：期末 / 该期期初净值"""
    r = []
    for k, row in log.iterrows():
        end = log.value_before.iloc[k + 1] if k + 1 < len(log) else nav.iloc[-1]
        r.append({"rebalance_date": int(row.rebalance_date), "next_date": int(row.next_date),
                  "ret": end / row.value_after - 1,
                  "days": (pd.to_datetime(str(int(row.next_date)), format="%Y%m%d")
                           - pd.to_datetime(str(int(row.rebalance_date)), format="%Y%m%d")).days})
    return pd.DataFrame(r)

def metrics(nav, log, bench_weekly=None):
    pr = period_returns(nav, log)
    full = pr[pr.days >= 170]
    years = (pd.to_datetime(str(int(log.next_date.iloc[-1])), format="%Y%m%d")
             - pd.to_datetime(str(int(log.rebalance_date.iloc[0])), format="%Y%m%d")).days / 365.25
    w = weekly(nav); r = w["ret"].dropna()
    cum = nav.iloc[-1] / nav.iloc[0] - 1
    ann = (1 + cum) ** (1 / years) - 1
    vol = r.std(ddof=1) * np.sqrt(52)
    half_vol = full.ret.std(ddof=1)
    m = {"期数": len(pr), "完整期数": len(full), "年数": round(years, 2), "周数": len(r),
         "累计收益率": cum, "几何年化": ann, "算术年化": full.ret.mean() * 2,
         "累计收益(算术)": pr.ret.sum(), "平均半年收益": full.ret.mean(),
         "年化波动(周)": vol, "夏普(几何)": ann / vol,
         "夏普(标准)": r.mean() * 52 / vol,
         "夏普(算术)": full.ret.mean() * 2 / (half_vol * np.sqrt(2)),
         "最大回撤(周)": (w["nav"] / w["nav"].cummax() - 1).min(),
         "周胜率": (r > 0).mean(), "半年胜率": (full.ret > 0).mean(),
         "T值(周)": r.mean() / (r.std(ddof=1) / np.sqrt(len(r))),
         "T值(期)": full.ret.mean() / (half_vol / np.sqrt(len(full))),
         "平均单边换手": log.turnover.mean()}
    if bench_weekly is not None:
        al = pd.concat([w.set_index("date")["ret"], bench_weekly.set_index("date")["ret"].rename("b")],
                       axis=1).dropna()
        ex = al["ret"] - al["b"]
        b_ann = (1 + (1 + al["b"]).prod() - 1) ** (1 / years) - 1
        m.update({"年化超额": ann - b_ann,
                  "超额T值": ex.mean() / (ex.std(ddof=1) / np.sqrt(len(ex))),
                  "超额周胜率": (ex > 0).mean()})
    return m
