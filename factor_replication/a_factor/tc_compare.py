# -*- coding: utf-8 -*-
"""TC 口径对照：对数价格 vs 价格水平；240 窗口 vs 221 窗口

A) log240 : 累积对数价格，窗口 240 个观测（当前生产口径）
B) lvl240 : 复权价格水平，窗口 240 个观测
C) lvl221 : 复权价格水平，窗口 221 个观测（字面 T-240 ~ T-20 含两端）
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
OUT = os.path.join(BASE, "handoff")
TMP = os.path.join(BASE, "tc_variants.parquet")


def log(*a):
    print(*a, flush=True)


cal = pd.read_parquet(os.path.join(RAW, "trade_cal.parquet"))
cal = cal[(cal.exchange == "SSE") & (cal.is_open == 1)]
cal["cal_date"] = cal.cal_date.astype(str)
days = pd.Index(sorted(d for d in cal.cal_date.unique() if "20100101" <= d <= "20261231"))
pos = {d: i for i, d in enumerate(days)}
ds = pd.Series(days)
me = ds.groupby(ds.str[:6]).max().values.tolist()
me = [d for d in me if d <= "20261130"]
log(f"交易日 {len(days)}，月末 {len(me)}")

codes_all = set()
for y in range(2010, 2027):
    codes_all |= set(pd.read_parquet(os.path.join(RAW, "daily", f"{y}.parquet"),
                                     columns=["ts_code"]).ts_code.unique())
sb = pd.read_parquet(os.path.join(RAW, "stock_basic.parquet"), columns=["ts_code"])
codes_all |= set(sb.ts_code.unique())
codes_all = sorted(c for c in codes_all if not c.endswith(".BJ"))
CAT = pd.CategoricalDtype(categories=codes_all)

frames = []
for y in range(2010, 2027):
    d = pd.read_parquet(os.path.join(RAW, "daily", f"{y}.parquet"))
    a = pd.read_parquet(os.path.join(RAW, "adj_factor", f"{y}.parquet"))
    d = d[~d.ts_code.str.endswith(".BJ")]
    a = a[~a.ts_code.str.endswith(".BJ")]
    d["ts_code"] = d.ts_code.astype(CAT)
    a["ts_code"] = a.ts_code.astype(CAT)
    d["trade_date"] = d.trade_date.astype("int32")
    a["trade_date"] = a.trade_date.astype("int32")
    frames.append(d.merge(a, on=["ts_code", "trade_date"], how="left"))
df = pd.concat(frames, ignore_index=True)
del frames
df = df[df.ts_code.notna()].copy()
df["close_adj"] = df.close.astype("float64") * df.adj_factor.astype("float64")
df["pct_chg"] = df.pct_chg.astype("float64")
df = df[df.trade_date.isin(set(int(x) for x in days))]
df = df.drop_duplicates(["ts_code", "trade_date"])
log(f"长表 {len(df):,} 行")

DAY_IDX = np.array([pos[str(t)] for t in df.trade_date.values])


def r2_closed(Yv, tvec, n):
    SY = Yv.sum(0)
    SY2 = (Yv * Yv).sum(0)
    STY = (Yv * tvec[:, None]).sum(0)
    SUM_T = n * (n + 1) / 2.0
    SUM_T2 = n * (n + 1) * (2 * n + 1) / 6.0
    SXX = n * SUM_T2 - SUM_T ** 2
    num = (n * STY - SUM_T * SY) ** 2
    den = SXX * (n * SY2 - SY ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-12, num / den, np.nan)


res = []
codes = list(CAT.categories)
CHUNK = 1500
for ci in range(0, len(codes), CHUNK):
    sc = codes[ci:ci + CHUNK]
    sub = df[df.ts_code.isin(sc)]
    ca = sub.pivot(index="trade_date", columns="ts_code", values="close_adj").reindex(
        int(x) for x in days)
    ca_ff = ca.ffill()
    valid = sub.pivot(index="trade_date", columns="ts_code", values="pct_chg").reindex(
        int(x) for x in days).notna()

    with np.errstate(invalid="ignore", divide="ignore"):
        lp = np.log(ca_ff.where(ca_ff > 0))
    Rlog = lp.diff().fillna(0.0).cumsum()      # = log(P_t) - log(P_start)

    for d in me:
        i = pos[d]
        if i < 259:
            continue
        row = {"trade_date": d}

        # A) 对数价格，240 窗口
        a, b = i - 259, i - 20
        W = Rlog.iloc[a:b + 1]
        Ya = (W - W.iloc[0])
        cnt240 = valid.iloc[a:b + 1].sum(0).values.astype(np.int32)
        tcA = r2_closed(Ya.values, np.arange(1, 241, dtype=float), 240)

        # B) 价格水平，240 窗口（按窗口起点归一，R2 对乘性缩放不变）
        P = ca_ff.iloc[a:b + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            Yb = P.values / P.values[0:1, :] - 1.0
        tcB = r2_closed(np.nan_to_num(Yb, nan=0.0), np.arange(1, 241, dtype=float), 240)
        tcB = np.where(np.isfinite(Yb).all(0), tcB, np.nan)

        # C) 价格水平，221 窗口（T-240 ~ T-20 含两端）
        a2, b2 = i - 240, i - 20
        P2 = ca_ff.iloc[a2:b2 + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            Yc = P2.values / P2.values[0:1, :] - 1.0
        cnt221 = valid.iloc[a2:b2 + 1].sum(0).values.astype(np.int32)
        tcC = r2_closed(np.nan_to_num(Yc, nan=0.0), np.arange(1, 222, dtype=float), 221)
        tcC = np.where(np.isfinite(Yc).all(0), tcC, np.nan)

        res.append(pd.DataFrame({
            "trade_date": d,
            "ts_code": np.asarray(Ya.columns.astype(str)),
            "TC_log240": tcA,
            "TC_lvl240": tcB,
            "TC_lvl221": tcC,
            "cnt240": cnt240,
            "cnt221": cnt221,
        }))
    log(f"分块 {ci//CHUNK+1}/{(len(codes)-1)//CHUNK+1}")

out = pd.concat(res, ignore_index=True)
out.to_parquet(TMP, index=False)
log(f"已保存 {len(out):,} 行")

# ---------- 相关性与 IC 对照 ----------
fac = pd.read_parquet(os.path.join(OUT, "factor_data.parquet"),
                      columns=["trade_date", "ts_code", "MOM"])
fac["trade_date"] = fac.trade_date.astype(str)
m = out.merge(fac, on=["trade_date", "ts_code"], how="inner")

sp = []
for d, g in m.groupby("trade_date"):
    g = g.dropna(subset=["TC_log240", "TC_lvl240"])
    if len(g) > 100:
        sp.append(g.TC_log240.rank().corr(g.TC_lvl240.rank()))
log(f"\n[TC 口径一致性] 截面 Spearman 均值 {np.mean(sp):.4f}  （{len(sp)} 个月）")
d1 = m.dropna(subset=["TC_log240", "TC_lvl240", "TC_lvl221"])
log(f"  对数240 vs 水平240  全样本相关 {d1.TC_log240.corr(d1.TC_lvl240):.4f}")
log(f"  水平240 vs 水平221  全样本相关 {d1.TC_lvl240.corr(d1.TC_lvl221):.4f}")
log(f"  对数240 vs 水平221  全样本相关 {d1.TC_log240.corr(d1.TC_lvl221):.4f}")
log(f"  均值  对数240 {d1.TC_log240.mean():.4f} | 水平240 {d1.TC_lvl240.mean():.4f}"
    f" | 水平221 {d1.TC_lvl221.mean():.4f}")

# 未来 6 个月收益
ret = pd.read_parquet(os.path.join(OUT, "ret_day.parquet"),
                      columns=["ts_code", "trade_date", "close_adj"])
ret["trade_date"] = ret.trade_date.astype(str)
px = ret.pivot(index="trade_date", columns="ts_code", values="close_adj")

dates = sorted(m.trade_date.unique())
me_map = {d[:6]: d for d in dates}


def shift_month(d, k):
    y, mo = int(d[:4]), int(d[4:6])
    mo2 = mo - 1 + k
    y += mo2 // 12
    mo2 = mo2 % 12 + 1
    return f"{y}{mo2:02d}"


def z(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and sd > 0 else s * np.nan


rows = []
for d, g in m.groupby("trade_date"):
    ym2 = shift_month(d, 6)
    if ym2 not in me_map:
        continue
    d2 = me_map[ym2]
    if d not in px.index or d2 not in px.index:
        continue
    fwd = px.loc[d2] / px.loc[d] - 1.0
    g = g.copy()
    g["fwd"] = g.ts_code.map(fwd)
    g = g[g.fwd.notna()]
    if len(g) < 100:
        continue
    g["MOM_z"] = z(g.MOM)
    r = {"trade_date": d, "n": len(g)}
    for v in ["TC_log240", "TC_lvl240", "TC_lvl221"]:
        g[v + "_z"] = z(g[v])
        g["TM2"] = -(g.MOM_z - g[v + "_z"]).abs()
        g["TM1"] = np.sign(g.MOM_z) * g[v + "_z"]
        for f in ["TM1", "TM2"]:
            s = g[[f, "fwd"]].dropna()
            r[f"{v}_{f}"] = s[f].rank().corr(s.fwd.rank()) if len(s) > 50 else np.nan
        s = g[[v, "fwd"]].dropna()
        r[v] = s[v].rank().corr(s.fwd.rank()) if len(s) > 50 else np.nan
    rows.append(r)

ic = pd.DataFrame(rows)
ic["ym"] = ic.trade_date.str[:6]
sub = ic[(ic.ym >= "201201") & (ic.ym <= "202410")]
log(f"\n===== IC 对照（2012-01 ~ 2024-10，{len(sub)} 个月）=====")
log(f"{'口径':<28}{'TC':>9}{'TM1':>9}{'TM2':>9}{'TM2_ICIR':>10}{'TM2胜率':>9}")
for v in ["TC_log240", "TC_lvl240", "TC_lvl221"]:
    a = sub[v].dropna()
    b = sub[v + "_TM1"].dropna()
    c = sub[v + "_TM2"].dropna()
    log(f"{v:<28}{a.mean():>9.4f}{b.mean():>9.4f}{c.mean():>9.4f}"
        f"{c.mean()/c.std():>10.3f}{(c>0).mean():>9.3f}")
log(f"\n研报基准：TM2 0.0401 / ICIR 0.81 / 胜率 74.32%")