# -*- coding: utf-8 -*-
"""十分组 / 多空检验（4.1 证据层）

口径（与 ic_check.py v4 完全一致）：
- 未来 6 个月收益：原始 ret 在 (d, d2] 上累乘，停牌日不计入
- 剔除：持有期内退市、持有期无成交占比 > 1/3
- 分组：按因子值升序分 10 组，第 1 组=最低，第 10 组=最高
- 多空 = 第 10 组 − 第 1 组（等价于研报的"组1 − 组10"，只是编号方向相反）
- 权重：组内等权；不计交易费用

两条收益序列分开给，不要混：
① 月度滚动重叠版：每月都形成一次 6 个月持有组合。相邻月重叠 5 个月，
   只能报"月均组收益"，不能把这串数当连续月收益复利。
② 半年非重叠版：只在 6/12 月末形成，持有 6 个月，可与研报表 12 对齐，
   可以连续复利，用于画累计净值。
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
NG = 10
MAX_SUSP = 1.0 / 3.0


def shift_month(d, k):
    y, m = int(d[:4]), int(d[4:6])
    m2 = m - 1 + k
    y += m2 // 12
    m2 = m2 % 12 + 1
    return f"{y}{m2:02d}"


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
codes = R.columns.to_numpy()

LR = np.log1p(R.to_numpy())
LR = np.where(np.isfinite(LR), LR, 0.0)
CS = np.cumsum(LR, axis=0)
TR = np.cumsum(np.isfinite(P.to_numpy()), axis=0)

sb = pd.read_parquet(os.path.join(RAW, "stock_basic.parquet"),
                     columns=["ts_code", "delist_date"])
sb["delist_date"] = pd.to_numeric(sb.delist_date, errors="coerce")
dl_date = sb.set_index("ts_code").delist_date.reindex(R.columns)

dates = sorted(fac.trade_date.unique())
me_map = {d[:6]: d for d in dates}

recs = []
for d, g0 in fac.groupby("trade_date", sort=True):
    ym2 = shift_month(d, 6)
    if ym2 not in me_map:
        continue
    d2 = me_map[ym2]
    i0, i1 = pos[d], pos[d2]

    ci = np.clip(codes.searchsorted(g0.ts_code.to_numpy()), 0, len(codes) - 1)
    okc = codes[ci] == g0.ts_code.to_numpy()
    fwd = np.full(len(g0), np.nan)
    if okc.any():
        cc = ci[okc]
        fwd[okc] = np.exp(CS[i1, cc] - CS[i0, cc]) - 1.0
        ratio = 1.0 - (TR[i1, cc] - TR[i0, cc]) / (i1 - i0)
    else:
        continue

    keep = np.isfinite(fwd)
    if okc.any():
        kk = np.full(len(g0), False)
        kk[okc] = ratio <= MAX_SUSP
        keep &= kk
    dlv = dl_date.reindex(g0.ts_code).to_numpy()
    di = np.nan_to_num(dlv, nan=9e9)
    keep &= ~((di > int(d)) & (di <= int(d2)))

    sub = g0.loc[keep].copy()
    sub["fwd"] = fwd[keep]
    if len(sub) < 200:
        continue

    half = d[4:6] in ("06", "12")
    r = {"trade_date": d, "n": len(sub), "semi": half}
    for c in COLS:
        v = sub[c].to_numpy(dtype="float64")
        ok = np.isfinite(v)
        if ok.sum() < 200:
            continue
        q = pd.qcut(pd.Series(v[ok]).rank(method="first"), NG, labels=False) + 1
        y = sub["fwd"].to_numpy()[ok]
        for gi in range(1, NG + 1):
            r[f"{c}_G{gi}"] = y[q == gi].mean()
        r[f"{c}_LS"] = r[f"{c}_G{NG}"] - r[f"{c}_G1"]
    recs.append(r)

g = pd.DataFrame(recs)
print(f"月度截面 {len(g)} 个：{g.trade_date.min()} ~ {g.trade_date.max()}")
print(f"平均截面 {g.n.mean():.0f} 只；其中半年形成点 {int(g.semi.sum())} 个\n")


def stat_block(dat, title):
    print(f"===== {title}（{len(dat)} 期）=====")
    hdr = "因子    " + "".join([f"G{i:<6d}" for i in range(1, NG + 1)])
    print(hdr + "   多空      单调性  多空t")
    rows = []
    for c in COLS:
        cols = [f"{c}_G{i}" for i in range(1, NG + 1)]
        if cols[0] not in dat:
            continue
        m = dat[cols].mean().to_numpy()
        ls = dat[f"{c}_LS"].dropna()
        mono = pd.Series(pd.Series(m).rank()).corr(
            pd.Series(np.arange(1, NG + 1)).rank())
        t = ls.mean() / (ls.std() / np.sqrt(len(ls))) if len(ls) > 2 else np.nan
        print(f"{c:<8s}" + "".join([f"{x*100:6.2f}" for x in m]) +
              f"{ls.mean()*100:8.2f}{mono:8.2f}{t:8.2f}")
        rows.append({"factor": c, "LS_mean": ls.mean(), "LS_t": t,
                     "mono": mono, **{f"G{i}": m[i-1] for i in range(1, NG+1)}})
    print()
    return rows


summ = stat_block(g, "月度滚动（重叠，154 个月全样本 185 个月）")
summ_all = []
summ_all += [dict(r, span="rolling_all") for r in summ]
summ_rep = stat_block(g[(g.trade_date >= "20120101") & (g.trade_date <= "20241031")],
                      "月度滚动 · 研报区间 2012-01~2024-10")
summ_all += [dict(r, span="rolling_rep") for r in summ_rep]

semi = g[g.semi]
summ_semi = stat_block(semi, "半年非重叠（6/12 月末形成，可复利）")
summ_all += [dict(r, span="semi") for r in summ_semi]

# 半年非重叠的累计净值
nv = pd.DataFrame({"trade_date": semi.trade_date})
nv["bench"] = semi["TM2_G1"] * 0  # 占位，不含基准
for c in COLS:
    for gi in (1, 5, 10):
        k = f"{c}_G{gi}"
        if k in semi:
            nv[k] = (1 + semi[k]).cumprod()
    k = f"{c}_LS"
    if k in semi:
        nv[k] = (1 + semi[k]).cumprod()

print("===== 半年非重叠 · 多空年化 =====")
for c in COLS:
    s = semi[f"{c}_LS"].dropna()
    if len(s) < 5:
        continue
    tot = (1 + s).prod()
    ann = tot ** (2 / len(s)) - 1
    shp = s.mean() / s.std() * np.sqrt(2) if s.std() > 0 else np.nan
    mdd = ((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min()
    print(f"{c:<8s} 年化 {ann*100:7.2f}%   夏普 {shp:5.2f}   最大回撤 {mdd*100:7.2f}%")

g.to_csv(os.path.join(BASE, "group_monthly.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(summ_all).to_csv(os.path.join(BASE, "group_summary.csv"),
                              index=False, encoding="utf-8-sig")
nv.to_csv(os.path.join(BASE, "netvalue_semi.csv"), index=False, encoding="utf-8-sig")

# 累计 IC（ΣIC，不做复利）
ic = pd.read_csv(os.path.join(BASE, "ic_series.csv"))
ic = ic[ic.ver == "main"].sort_values("trade_date")
cum = pd.DataFrame({"trade_date": ic.trade_date, "ym": ic.ym})
for c in COLS:
    cum[c] = ic[c].fillna(0).cumsum()
cum.to_csv(os.path.join(BASE, "ic_cum.csv"), index=False, encoding="utf-8-sig")

print("\n已写出 group_monthly.csv / group_summary.csv / netvalue_semi.csv / ic_cum.csv")

# 稳健性：换缩尾收益、换价格水平 221 窗口不在此处，另表处理