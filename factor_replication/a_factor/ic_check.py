# -*- coding: utf-8 -*-
"""IC 校验 v4（最终口径）

相对 v3 的三处改动：
1. 未来 6 个月收益改为在原始日收益 ret 上累乘，(d, d2] 区间，停牌日不产生记录、
   自然不计入（等价收益 0，因为持股仍在、价格未变）。不再用期末价格比值，
   因此期末停牌不再导致样本被整体丢弃。
2. 持有期内退市：主口径剔除；另跑保留版（按最后交易日价格近似清算）。
3. 持有期停牌过滤：无成交交易日数 / 区间交易日数 > 1/3 剔除。

时间区间：t 到 t+6 个月的月末，交易日口径。
IC：月度截面 Spearman（rank 后 Pearson）。ICIR 不年化，与研报一致。
HAC：Newey-West 5 阶滞后（6 个月持有期月度滚动，重叠 5 个月）。
"""
import os
import sys
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import paths  # 仓库统一路径配置
BASE = str(paths.DATA)
RAW = os.path.join(BASE, "raw")
HAND = os.path.join(BASE, "handoff")

COLS = ["TC", "MOM", "TM1", "TM2", "TC_neu", "MOM_neu", "TM1_neu", "TM2_neu"]
MAX_SUSP = 1.0 / 3.0        # 持有期无成交占比上限
Y0, Y1 = "201201", "202410"  # 研报对标区间


def shift_month(d, k):
    y, m = int(d[:4]), int(d[4:6])
    m2 = m - 1 + k
    y += m2 // 12
    m2 = m2 % 12 + 1
    return f"{y}{m2:02d}"


def hac_t(x, lag=5):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    T = len(x)
    if T < 20:
        return np.nan
    xd = x - x.mean()
    s2 = (xd @ xd) / T
    for j in range(1, lag + 1):
        gj = (xd[j:] @ xd[:-j]) / T
        s2 += 2 * (1 - j / (lag + 1)) * gj
    return x.mean() / np.sqrt(max(s2, 1e-18) / T)


# ---------- 数据 ----------
fac = pd.read_parquet(os.path.join(HAND, "factor_data.parquet"))
ret = pd.read_parquet(os.path.join(HAND, "ret_day.parquet"),
                      columns=["ts_code", "trade_date", "ret", "close_adj"])
fac["trade_date"] = fac.trade_date.astype(str)
ret["trade_date"] = ret.trade_date.astype(str)
fac = fac[fac.tradable.fillna(False)].copy()

R = ret.pivot(index="trade_date", columns="ts_code", values="ret").astype("float64")
P = ret.pivot(index="trade_date", columns="ts_code", values="close_adj")
cal = R.index.to_numpy()
pos = {d: i for i, d in enumerate(cal)}
code_pos = {c: i for i, c in enumerate(R.columns)}
codes = R.columns.to_numpy()

# 日收益矩阵 -> 对数累乘。无成交日记 0（持股不变，价格不变）
LR = np.log1p(R.to_numpy())
LR = np.where(np.isfinite(LR), LR, 0.0)
CS = np.cumsum(LR, axis=0)

# 有成交日累计计数，用于算持有期停牌占比
TR = np.cumsum(np.isfinite(P.to_numpy()), axis=0)

sb = pd.read_parquet(os.path.join(RAW, "stock_basic.parquet"),
                     columns=["ts_code", "delist_date"])
sb["delist_date"] = pd.to_numeric(sb.delist_date, errors="coerce")
dl_date = sb.set_index("ts_code").delist_date.reindex(R.columns)

dates = sorted(fac.trade_date.unique())
me_map = {d[:6]: d for d in dates}

rows = []
stat = {"n_pool": 0, "no_d2": 0, "no_trade": 0, "delist": 0, "longsusp": 0, "ok": 0}

for d, g0 in fac.groupby("trade_date", sort=True):
    ym2 = shift_month(d, 6)
    if ym2 not in me_map:
        stat["no_d2"] += len(g0)
        continue
    d2 = me_map[ym2]
    i0, i1 = pos[d], pos[d2]
    n_day = i1 - i0                       # 区间交易日数

    ci = codes.searchsorted(g0.ts_code.to_numpy())
    ci = np.clip(ci, 0, len(codes) - 1)
    # 子集内的 code 顺序与 g0 对齐（ts_code 均为日历内代码）
    ok_code = codes[ci] == g0.ts_code.to_numpy()

    fwd = np.full(len(g0), np.nan)
    ratio = np.full(len(g0), np.nan)
    if ok_code.any():
        cc = ci[ok_code]
        fwd[ok_code] = np.exp(CS[i1, cc] - CS[i0, cc]) - 1.0
        ntr = TR[i1, cc] - TR[i0, cc]
        ratio[ok_code] = 1.0 - ntr / n_day

    dlv = dl_date.reindex(g0.ts_code).to_numpy()
    di = np.nan_to_num(dlv, nan=9e9)
    in_win_delist = (di > int(d)) & (di <= int(d2))

    m_alive = np.isfinite(fwd)
    m_delist = m_alive & in_win_delist
    m_susp = m_alive & (ratio > MAX_SUSP)

    stat["n_pool"] += len(g0)
    stat["no_trade"] += int((~m_alive).sum())
    stat["delist"] += int(m_delist.sum())
    stat["longsusp"] += int((m_susp & ~in_win_delist).sum())

    m_main = m_alive & ~in_win_delist & (ratio <= MAX_SUSP)

    for tag, m in (("main", m_main), ("alt", m_alive & (ratio <= MAX_SUSP))):
        if m.sum() < 100:
            continue
        sub = g0.loc[m]
        r = {"trade_date": d, "n": int(m.sum()), "ver": tag}
        y = fwd[m]
        yr = pd.Series(y).rank().to_numpy()
        for c in COLS:
            v = sub[c].to_numpy(dtype="float64")
            ok = np.isfinite(v) & np.isfinite(y)
            if ok.sum() > 50:
                r[c] = pd.Series(v[ok]).rank().corr(pd.Series(y[ok]).rank())
            else:
                r[c] = np.nan
        rows.append(r)
    stat["ok"] += int(m_main.sum())

ic = pd.DataFrame(rows)
ic["ym"] = ic.trade_date.str[:6]

print("===== 样本筛选诊断 =====")
print(f"池内股票-月 {stat['n_pool']:,}")
print(f"  无 t+6 月末截面      {stat['no_d2']:,}")
print(f"  无成交(区间内无一笔) {stat['no_trade']:,}")
print(f"  持有期内退市         {stat['delist']:,}  ({stat['delist']/stat['n_pool']*100:.3f}%)")
print(f"  持有期停牌>1/3        {stat['longsusp']:,}  ({stat['longsusp']/stat['n_pool']*100:.3f}%)")
print(f"  主口径保留           {stat['ok']:,}  ({stat['ok']/stat['n_pool']*100:.2f}%)")
print(f"IC 序列 {ic.trade_date.nunique()} 个月：{ic.trade_date.min()} ~ {ic.trade_date.max()}\n")

out_all = []
for ver, vname in (("main", "主口径（剔除退市）"), ("alt", "保留版（按末笔价近似）")):
    v = ic[ic.ver == ver]
    for label, sub in [(f"{vname} · 研报区间 {Y0}~{Y1}",
                        v[(v.ym >= Y0) & (v.ym <= Y1)]),
                       (f"{vname} · 全样本", v)]:
        print(f"===== {label}（{len(sub)} 个月，平均 {sub.n.mean():.0f} 只）=====")
        o = []
        for c in COLS:
            s = sub[c].dropna()
            o.append({"因子": c, "IC均值": s.mean(), "IC标准差": s.std(),
                      "ICIR": s.mean() / s.std() if s.std() > 0 else np.nan,
                      "胜率": (s > 0).mean(),
                      "t值": s.mean() / (s.std() / np.sqrt(len(s))),
                      "t_HAC": hac_t(s)})
        df = pd.DataFrame(o)
        print(df.round(4).to_string(index=False))
        print()
        for _, r in df.iterrows():
            out_all.append({"ver": ver, "span": label, "factor": r["因子"],
                            "IC": r["IC均值"], "ICIR": r["ICIR"],
                            "win": r["胜率"], "t": r["t值"], "t_HAC": r["t_HAC"]})

print("===== 研报对标 =====")
print("TM2 0.0401 / 0.81 / 74.32%   TM2_neu 0.0372 / 0.99 / 84.56%")
print("TM1 0.0309 / 0.50 / 69.59%   MOM -0.0065 / -0.05 / 45.64%")

ic.to_csv(os.path.join(BASE, "ic_series.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(out_all).to_csv(os.path.join(BASE, "ic_summary.csv"),
                             index=False, encoding="utf-8-sig")
print("\n已写出 ic_series.csv / ic_summary.csv")