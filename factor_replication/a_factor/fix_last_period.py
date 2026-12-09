# -*- coding: utf-8 -*-
"""多空组合的分期收益与绩效（处理末期为部分持有期）

问题：2024-06 建仓的最后一期若按完整 6 个月计算，收益会带到 2024-12，
超出研报回测区间 2024-10。两种处理都要给：
  ① 截断版（正文主结果）：末期只算到 2024-10-31，约 4 个月
  ② 完整版（敏感性）：末期按完整 6 个月，算到 2024-12
  ③ 全样本（附录）：2011-06 ~ 2025-12 建仓

因为末期长度不等，年化不能再用 (1+r)^2-1 的半年口径：
  ① 年化（几何）：区间总净值 ^ (1 / 实际年数) - 1，实际年数 = 末期结束日 - 首期建仓日，
                   末期部分持有期不单独年化，直接进入总净值。
  ② 夏普：只用 25 个完整半年期的收益序列算标准差，再乘 sqrt(2)；那个 4.11 个月的
          部分持有期不参与（既不能当半年用，也不能当月度用）。
  ③ 回撤：建仓日净值序列（26 个期点）上的最大回撤，是"期末观测点"口径，不是日频回撤。
                  论文中必须写成"期末观测点最大回撤"，不能与日频回撤并列。
  ④ 另给一个"研报口径"的算术年化 = 2 × 平均半年收益，用于对标研报表 5 的 7.25%。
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
LAST_FORM = "20240628"
LAST_END_TRUNC = "20241031"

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
LR = np.where(np.isfinite(np.log1p(R.to_numpy())), np.log1p(R.to_numpy()), 0.0)
CS = np.cumsum(LR, axis=0)
TR = np.cumsum(np.isfinite(P.to_numpy()), axis=0)

sb = pd.read_parquet(os.path.join(RAW, "stock_basic.parquet"),
                     columns=["ts_code", "delist_date"])
sb["delist_date"] = pd.to_numeric(sb.delist_date, errors="coerce")
dl_date = sb.set_index("ts_code").delist_date.reindex(R.columns)


def group_ret(d, d2):
    """给定建仓日与结束日，返回该期十分组收益与多空"""
    g0 = fac[fac.trade_date == d]
    i0, i1 = pos[d], pos[d2]
    ci = np.clip(codes.searchsorted(g0.ts_code.to_numpy()), 0, len(codes) - 1)
    okc = codes[ci] == g0.ts_code.to_numpy()
    fwd = np.full(len(g0), np.nan)
    ratio = np.full(len(g0), np.nan)
    cc = ci[okc]
    fwd[okc] = np.exp(CS[i1, cc] - CS[i0, cc]) - 1.0
    ratio[okc] = 1.0 - (TR[i1, cc] - TR[i0, cc]) / (i1 - i0)
    di = np.nan_to_num(dl_date.reindex(g0.ts_code).to_numpy(), nan=9e9)
    keep = np.isfinite(fwd) & (ratio <= MAX_SUSP) & ~((di > int(d)) & (di <= int(d2)))
    sub = g0.loc[keep].copy()
    sub["fwd"] = fwd[keep]
    out = {"formation": d, "end": d2, "n": len(sub)}
    for c in COLS:
        v = sub[c].to_numpy(dtype="float64")
        ok = np.isfinite(v)
        q = pd.qcut(pd.Series(v[ok]).rank(method="first"), NG, labels=False) + 1
        y = sub["fwd"].to_numpy()[ok]
        for gi in range(1, NG + 1):
            out[f"{c}_G{gi}"] = y[q == gi].mean()
        out[f"{c}_LS"] = out[f"{c}_G{NG}"] - out[f"{c}_G1"]
    return out


# ---------- 三套口径 ----------
gm = pd.read_csv(os.path.join(BASE, "group_monthly.csv"))
gm["trade_date"] = gm.trade_date.astype(str)
semis = [d for d in gm[gm.semi == True].trade_date]

sets = {}
for name, lo, hi, last_end in [
    ("trunc", "20111201", LAST_FORM, LAST_END_TRUNC),  # 正文主结果
    ("full26", "20111201", LAST_FORM, None),           # 敏感性：末期完整持有
    ("all", "20110101", "20251231", None),             # 附录
]:
    td = [d for d in semis if lo <= d <= hi]
    rows = []
    for d in td:
        if d == LAST_FORM and last_end is not None:
            rows.append(group_ret(d, last_end))
        else:
            r = gm[gm.trade_date == d].iloc[0]
            rec = {"formation": d, "end": None, "n": int(r["n"])}
            for c in COLS:
                for gi in range(1, NG + 1):
                    rec[f"{c}_G{gi}"] = r[f"{c}_G{gi}"]
                rec[f"{c}_LS"] = r[f"{c}_LS"]
            rows.append(rec)
    df = pd.DataFrame(rows)
    if last_end is not None:
        df.loc[df.formation == LAST_FORM, "end"] = last_end
    df["formation_dt"] = pd.to_datetime(df.formation, format="%Y%m%d")
    df["end_dt"] = df.end.astype(object)
    mask = df.end_dt.isna()
    df.loc[mask, "end_dt"] = (df.loc[mask, "formation_dt"] +
                              pd.DateOffset(months=6)).dt.strftime("%Y%m%d")
    df["months"] = ((pd.to_datetime(df.end_dt, format="%Y%m%d") -
                     df.formation_dt).dt.days / 30.4375)
    df["formation_dt"] = df.formation
    sets[name] = df
    print(f"{name}: {len(df)} 期，首期 {df.formation.iloc[0]} → {df.end_dt.iloc[0]}"
          f"，末期 {df.formation.iloc[-1]} → {df.end_dt.iloc[-1]}"
          f"（{df.months.iloc[-1]:.2f} 个月）")


def perf(df, c):
    s = df[f"{c}_LS"].to_numpy(dtype="float64")
    m = df["months"].to_numpy(dtype="float64")
    nv = np.concatenate([[1.0], np.cumprod(1 + s)])
    years = (pd.to_datetime(df.end_dt.iloc[-1], format="%Y%m%d") -
             pd.to_datetime(df.formation.iloc[0], format="%Y%m%d")).days / 365.25
    ann = nv[-1] ** (1 / years) - 1
    # 夏普只用完整半年期：σ_年 = σ_半年 × √2。部分持有期不参与，避免把
    # 4 个月收益当半年用、或把它当月度收益导致波动被压低。
    full = np.abs(m - 6.0) < 0.5
    sf = s[full]
    shp = sf.mean() / sf.std(ddof=1) * np.sqrt(2)
    mdd = (nv / np.maximum.accumulate(nv) - 1).min()
    # 研报口径：表 5 的"年化收益率"= 平均半年收益 × 2（算术），非几何
    ann_arith = s.mean() * 2
    return dict(nv_end=nv[-1], ann=ann, ann_arith=ann_arith, shp=shp, mdd=mdd,
                n=len(s), n_full=int(full.sum()), years=years)


print()
for name, label in [("trunc", "① 截断末期（正文主结果，2012-01~2024-10）"),
                    ("full26", "② 末期完整持有（敏感性，到 2024-12）"),
                    ("all", "③ 全样本（附录）")]:
    df = sets[name]
    print(f"===== {label}：{len(df)} 期（其中完整半年 {perf(df,'TM2')['n_full']} 期），"
          f"{perf(df,'TM2')['years']:.2f} 年 =====")
    for c in ["TM2", "TM2_neu", "TM1", "MOM", "TC"]:
        p = perf(df, c)
        print(f"  {c:<8s} 期末净值 {p['nv_end']:5.3f}  年化(几何) {p['ann']*100:7.2f}%  "
              f"年化(算术) {p['ann_arith']*100:7.2f}%  夏普 {p['shp']:5.2f}  "
              f"期点回撤 {p['mdd']*100:7.2f}%")
    print()

sets["trunc"].to_csv(os.path.join(BASE, "semi_periods.csv"), index=False,
                     encoding="utf-8-sig")

rows = []
for name in ["trunc", "full26", "all"]:
    for c in COLS:
        p = perf(sets[name], c)
        rows.append({"span": name, "factor": c, **p})
pd.DataFrame(rows).to_csv(os.path.join(BASE, "ls_perf.csv"), index=False,
                          encoding="utf-8-sig")
print("已写出 semi_periods.csv / ls_perf.csv")
print("\n末期建仓日与结束日：")
print(sets["trunc"][["formation", "end_dt", "months", "n"]].tail(3).to_string(index=False))

# ---------- 与研报表 5 对标：月度重叠口径（154 期） ----------
# 研报表 5 的"年化收益率"经反推为：平均半年收益 × 2（算术），"平均月收益率"= 半年收益 / 6。
# 它对标的是 154 个月度建仓的平均值，不是 26 个非重叠期的净值年化。
print("\n" + "=" * 78)
print("研报表 5 口径对标（154 期月度重叠，等权、零成本、多空 = 高因子组 - 低因子组）")
print("=" * 78)
gs = pd.read_csv(os.path.join(BASE, "group_summary.csv"))
rep = gs[gs.span == "rolling_rep"].set_index("factor")
ref = {"TM2": 7.25, "MOM": -1.33}
print(f"{'因子':<8}{'平均半年收益':>12}{'算术年化':>10}{'研报年化':>10}{'t':>8}{'研报t':>8}")
for c in ["TM2", "MOM", "TM1", "TM2_neu", "TC"]:
    r = rep.loc[c]
    print(f"{c:<8}{r.LS_mean*100:>11.2f}%{r.LS_mean*200:>9.2f}%"
          f"{(f'{ref[c]:.2f}%' if c in ref else '--'):>10}"
          f"{r.LS_t:>8.2f}{(f'{9.95:.2f}' if c == 'TM2' else ('-0.81' if c == 'MOM' else '--')):>8}")
print("\n各组：我们(G1→G10) vs 研报表5(组10→组1)，单位 %")
for c in ["TM2", "MOM"]:
    r = rep.loc[c]
    ours = [r[f"G{i}"] * 100 for i in range(1, 11)]
    print(f"  {c:<4} " + " ".join(f"{v:5.2f}" for v in ours))
print("\n注意：研报表 5 的夏普 2.83 与最大回撤 1.08%（多空列）是在月度建仓的连续净值上算的，")
print("      我们只有 26 个离散期点，两者不可比，论文中不得并列。")