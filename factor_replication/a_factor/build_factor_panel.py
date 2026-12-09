# -*- coding: utf-8 -*-
"""
因子面板构建：TC / MOM / TM1 / TM2 + Size / BP
按西南证券《价格形成路径与趋势清晰度因子》(2024-11-11) 定义实现

输出到 data\handoff\：
  factor_data.parquet   月度截面因子
  ret_day.parquet       日频复权收益
  trade_status.parquet  月末股票池状态
  benchmark.parquet     沪深300
  trade_cal.parquet     交易日历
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
os.makedirs(OUT, exist_ok=True)


def log(*a):
    print(*a, flush=True)


# ============ 1. 交易日历 ============
cal = pd.read_parquet(os.path.join(RAW, "trade_cal.parquet"))
cal = cal[(cal.exchange == "SSE") & (cal.is_open == 1)].copy()
cal["cal_date"] = cal.cal_date.astype(str)
days = sorted(d for d in cal.cal_date.unique() if "20100101" <= d <= "20261231")
days = pd.Index(days, name="trade_date")
pos = {d: i for i, d in enumerate(days)}
log(f"[1] 交易日 {len(days)} 个：{days[0]} ~ {days[-1]}")

# 月末交易日（剔除未走完的当月）
ds = pd.Series(days)
month_end = ds.groupby(ds.str[:6]).max().values.tolist()
month_end = [d for d in month_end if d <= "20261130"]
log(f"    月末截面 {len(month_end)} 个：{month_end[0]} ~ {month_end[-1]}")

# ============ 2. 全量代码表 ============
codes_all = set()
for y in range(2010, 2027):
    codes_all |= set(pd.read_parquet(os.path.join(RAW, "daily", f"{y}.parquet"),
                                     columns=["ts_code"]).ts_code.unique())
sb = pd.read_parquet(os.path.join(RAW, "stock_basic.parquet"))
codes_all |= set(sb.ts_code.unique())
codes_all = sorted(c for c in codes_all if not c.endswith(".BJ"))
CAT = pd.CategoricalDtype(categories=codes_all)
log(f"[2] 有效代码 {len(codes_all)} 只（已剔除 .BJ）")

# ============ 3. 组装长表 ============
frames = []
for y in range(2010, 2027):
    d = pd.read_parquet(os.path.join(RAW, "daily", f"{y}.parquet"))
    a = pd.read_parquet(os.path.join(RAW, "adj_factor", f"{y}.parquet"))
    # 先剔除 .BJ，再转类别型：categorical 的 NaN 键在 merge 时会互相匹配
    d = d[~d.ts_code.str.endswith(".BJ")]
    a = a[~a.ts_code.str.endswith(".BJ")]
    d["ts_code"] = d.ts_code.astype(CAT)
    a["ts_code"] = a.ts_code.astype(CAT)
    d["trade_date"] = d.trade_date.astype("int32")
    a["trade_date"] = a.trade_date.astype("int32")
    m = d.merge(a, on=["ts_code", "trade_date"], how="left")
    frames.append(m)
    log(f"    {y}: {len(m):,} 行")
df = pd.concat(frames, ignore_index=True)
del frames
df = df[df.ts_code.notna()].copy()
df["close"] = df.close.astype("float32")
df["adj_factor"] = df.adj_factor.astype("float32")
df["pct_chg"] = df.pct_chg.astype("float32")
df["close_adj"] = df.close * df.adj_factor
dayset = set(int(d) for d in days)
df = df[df.trade_date.isin(dayset)].copy()
df.sort_values(["ts_code", "trade_date"], inplace=True)
df.drop_duplicates(["ts_code", "trade_date"], inplace=True)
log(f"[3] 长表 {len(df):,} 行，{df.ts_code.nunique()} 只")

# ============ 4. 日频收益面板（给 B） ============
ret_day = df[["ts_code", "trade_date", "close_adj"]].copy()
ret_day["ret"] = (df.pct_chg.astype("float64") / 100.0).values
# 横截面 1%/99% 缩尾（按日）
lo = ret_day.groupby("trade_date")["ret"].quantile(0.01).rename("lo")
hi = ret_day.groupby("trade_date")["ret"].quantile(0.99).rename("hi")
ret_day = ret_day.merge(lo, left_on="trade_date", right_index=True, how="left")
ret_day = ret_day.merge(hi, left_on="trade_date", right_index=True, how="left")
ret_day["ret_w"] = ret_day.ret.clip(ret_day.lo, ret_day.hi)
ret_day.drop(columns=["lo", "hi"], inplace=True)
ret_day["trade_date"] = ret_day.trade_date.astype(str)
ret_day[["ts_code", "trade_date", "ret", "ret_w", "close_adj"]].to_parquet(
    os.path.join(OUT, "ret_day.parquet"), index=False)
log(f"[4] ret_day.parquet 已导出 {len(ret_day):,} 行")
del lo, hi

# ============ 5. 分块算 TC / MOM ============
codes = list(CAT.categories)
dint = [int(x) for x in days]
CHUNK = 1500
tvec = np.arange(1, 241, dtype=np.float64)
TMAT = tvec[:, None]
N_WIN = 240
MIN_OBS = 200

# 停牌标记：仅用于把"停牌日"从有效价格观测中剔除。
# 判定有效观测的主规则仍然是"当天有没有真实成交行情"，因为 suspend_d 早年覆盖不全
# （实测存在既无停牌记录、也无行情的日期），不能只依赖标签。
sus = pd.read_parquet(os.path.join(RAW, "suspend_d.parquet"),
                      columns=["ts_code", "trade_date", "suspend_type"])
sus = sus[sus.suspend_type == "S"].copy()
sus["trade_date"] = sus.trade_date.astype("int64")
sus["ts_code"] = sus.ts_code.astype(CAT)
sus = sus[sus.ts_code.notna()]

res = []
for ci in range(0, len(codes), CHUNK):
    sub_codes = codes[ci:ci + CHUNK]
    sub = df[df.ts_code.isin(sub_codes)]
    ca = sub.pivot(index="trade_date", columns="ts_code", values="close_adj").reindex(int(d) for d in days)
    rt = sub.pivot(index="trade_date", columns="ts_code", values="pct_chg").reindex(int(d) for d in days) / 100.0

    ca_ff = ca

    # 停牌日标记（按分块对齐到同一坐标系）
    sus_c = sus[sus.ts_code.isin(sub_codes)]
    SF = (sus_c.assign(v=1)
          .pivot(index="trade_date", columns="ts_code", values="v")
          .reindex(index=dint, columns=ca.columns)
          .fillna(0).astype(bool)).values

    for d in month_end:
        i = pos[d]
        if i < 259:
            continue
        a, b = i - 259, i - 20                   # 含端点共 240 个交易日
        P = ca_ff.iloc[a:b + 1].values            # 240 × N，无行情的日子为 NaN
        # 有效观测：当天有真实成交行情，且不是停牌日。
        # 不做任何前向填充——停牌期间的前收不是当天新形成的价格观测。
        V = np.isfinite(P) & (~SF[a:b + 1])
        n = V.sum(0).astype(np.float64)
        if not V.any():
            continue
        # 按窗口内首个有效价格归一，R2 对乘性缩放不变，同时避免大数值精度损失
        idx0 = np.argmax(V, axis=0)
        p0 = P[idx0, np.arange(P.shape[1])]
        with np.errstate(invalid="ignore", divide="ignore"):
            Y = P / p0[None, :] - 1.0
        Ym = np.where(V, Y, 0.0)
        # 时间变量取该观测在 240 日窗口内的原始位置（1..240），不因停牌压缩
        St = (V * TMAT).sum(0)
        Stt = (V * TMAT * TMAT).sum(0)
        Sy = Ym.sum(0)
        Syy = (Ym * Ym).sum(0)
        Sty = (Ym * TMAT).sum(0)
        Sxx = n * Stt - St ** 2
        Syy_c = n * Syy - Sy ** 2
        Sxy = n * Sty - St * Sy
        with np.errstate(invalid="ignore", divide="ignore"):
            r2 = np.where((n >= MIN_OBS) & (Sxx > 1e-12) & (Syy_c > 1e-12),
                          Sxy ** 2 / (Sxx * Syy_c), np.nan)

        mom = np.where(V, np.nan_to_num(rt.iloc[a:b + 1].values, nan=0.0), 0.0).sum(0)
        cnt = n.astype(np.int32)
        res.append(pd.DataFrame({
            "trade_date": d,
            "ts_code": np.asarray(ca_ff.columns.astype(str)),
            "TC": r2,
            "MOM": mom,
            "valid_n": cnt,
        }))
    log(f"[5] 分块 {ci//CHUNK+1}/{(len(codes)-1)//CHUNK+1} 完成（{len(sub_codes)} 只）")
    del sub, ca, rt, ca_ff, SF, sus_c

fac = pd.concat(res, ignore_index=True)
del res, df
fac = fac[fac.valid_n >= 200].copy()
fac["TC"] = fac.TC.clip(0, 1)
log(f"[6] 因子原始值 {len(fac):,} 行，{fac.trade_date.nunique()} 个月")

# ============ 6. 市值 / 行业 ============
db = pd.read_parquet(os.path.join(RAW, "daily_basic_month.parquet"),
                     columns=["ts_code", "trade_date", "total_mv"])
db["trade_date"] = db.trade_date.astype(str)
db = db[~db.ts_code.str.endswith(".BJ")]
db = db.drop_duplicates(["ts_code", "trade_date"])
fac = fac.merge(db, on=["ts_code", "trade_date"], how="left")
fac["total_mv"] = fac.total_mv.astype("float64")
fac.loc[fac.total_mv <= 0, "total_mv"] = np.nan
fac["size"] = -np.log(fac.total_mv * 1e4)
log(f"[7] 市值匹配率 {fac.total_mv.notna().mean()*100:.3f}%")

im = pd.read_parquet(os.path.join(RAW, "index_member_all.parquet"),
                     columns=["ts_code", "l1_name"])
im = im.drop_duplicates("ts_code")
ind = im.rename(columns={"l1_name": "industry"})
fac = fac.merge(ind, on="ts_code", how="left")
log(f"[8] 行业匹配率 {fac.industry.notna().mean()*100:.3f}%"
    f"（申万一级静态快照，{fac.industry.nunique()} 个行业）")

# ============ 7. BP（PIT，按实际可得日） ============
bs = pd.read_parquet(os.path.join(RAW, "balancesheet.parquet"),
                     columns=["ts_code", "ann_date", "f_ann_date", "end_date",
                              "total_hldr_eqy_exc_min_int", "update_flag"])
bs = bs[bs.total_hldr_eqy_exc_min_int.notna()].copy()
bs["ann_date"] = bs.ann_date.astype(str)
bs["f_ann_date"] = bs.f_ann_date.astype(str)
bs = bs[bs.ann_date >= "20090101"]
# 可用日期取 ann_date 与 f_ann_date 的较晚者。两者在 97.98% 的记录上相同；不一致时
# f_ann_date 几乎总是更晚（8,171 条对 4 条），中位相差 281 天、最长 4,224 天，
# 集中在年报（3.65%）与更正记录（3.40%）。取较晚者可保证月末不引用尚未公开的报表。
bs["avail"] = np.maximum(bs.ann_date.astype("int64"), bs.f_ann_date.astype("int64"))
# 同一报告期可能有多版（原始披露 + 后续更正），取可用日期最早的那一版。
bs = bs.sort_values(["ts_code", "end_date", "avail", "update_flag"])
bs = bs.groupby(["ts_code", "end_date"], as_index=False).first()
bs = bs.sort_values("avail")

bp_rows = []
for d in sorted(fac.trade_date.unique()):
    left = pd.DataFrame({"ts_code": sorted(fac.loc[fac.trade_date == d, "ts_code"].unique()),
                         "d": int(d)}).sort_values("d")
    m = pd.merge_asof(left, bs[["ts_code", "avail", "total_hldr_eqy_exc_min_int"]],
                      left_on="d", right_on="avail", by="ts_code", direction="backward")
    m["trade_date"] = d
    bp_rows.append(m[["ts_code", "trade_date", "avail", "total_hldr_eqy_exc_min_int"]])
bpm = pd.concat(bp_rows, ignore_index=True)
del bp_rows
fac = fac.merge(bpm, on=["ts_code", "trade_date"], how="left")
fac["bp"] = fac.total_hldr_eqy_exc_min_int / (fac.total_mv * 1e4)
log(f"[9] BP 匹配率 {fac.bp.notna().mean()*100:.3f}%")

# ============ 8. 股票池状态 ============
nc = pd.read_parquet(os.path.join(RAW, "namechange.parquet"),
                     columns=["ts_code", "name", "start_date", "end_date"])
nc["start_date"] = nc.start_date.astype(str)
nc["end_date"] = nc.end_date.fillna("99999999").astype(str)
nc["is_st"] = nc.name.fillna("").str.upper().str.contains("ST")
st_tab = nc[nc.is_st]
sb["list_date"] = sb.list_date.astype(str)
sb["delist_date"] = sb.delist_date.fillna("99999999").astype(str)
sus["trade_date"] = sus.trade_date.astype(str)   # 复用上面的停牌标记

status = []
for d in sorted(fac.trade_date.unique()):
    i = pos[d]
    a, b = i - 259, i - 20
    d_a, d_b = days[a], days[b]
    ss = sus[(sus.trade_date >= d_a) & (sus.trade_date <= d_b)]
    sus_cnt = ss.groupby("ts_code").size()
    st_set = set(st_tab[(st_tab.start_date <= d) & (st_tab.end_date > d)].ts_code)
    base = pd.DataFrame({"ts_code": sorted(fac.loc[fac.trade_date == d, "ts_code"].unique()),
                         "trade_date": d})
    base = base.merge(sb[["ts_code", "list_date", "delist_date"]], on="ts_code", how="left")
    base["listed_days"] = (pd.to_datetime(d, format="%Y%m%d")
                           - pd.to_datetime(base.list_date, format="%Y%m%d")).dt.days
    base["is_st"] = base.ts_code.isin(st_set)
    base["suspend_win"] = base.ts_code.map(sus_cnt).fillna(0).astype(int)
    base["is_delisted"] = base.delist_date.astype(str) <= d
    status.append(base)
stt = pd.concat(status, ignore_index=True)
del status
stt["listed_ok"] = stt.listed_days >= 183
stt["suspend_ok"] = stt.suspend_win <= 80
stt["tradable"] = stt.listed_ok & stt.suspend_ok & (~stt.is_st) & (~stt.is_delisted)
log(f"[10] 股票池状态 {len(stt):,} 行，可交易占比 {stt.tradable.mean()*100:.2f}%")

fac = fac.merge(stt[["ts_code", "trade_date", "listed_days", "is_st", "suspend_win",
                     "is_delisted", "tradable"]], on=["ts_code", "trade_date"], how="left")

# ============ 9. 标准化 / 合成 / 中性化 ============
def zscore(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and sd > 0 else s * np.nan


def wins(s, p=0.01):
    s = s.astype(float)
    if s.notna().sum() < 20:
        return s
    lo, hi = s.quantile(p), s.quantile(1 - p)
    return s.clip(lo, hi)


def neutralize(y, X):
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    out = np.full(len(y), np.nan)
    if ok.sum() < 30:
        return out
    beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    out[ok] = y[ok] - X[ok] @ beta
    return out


parts = []
for d, g in fac.groupby("trade_date", sort=True):
    g = g.copy()
    for c in ["TC", "MOM", "size", "bp"]:
        g[c] = g[c].astype("float64")
    # 去极值、标准化、中性化一律只在投资池内做（研报 1.4 节的股票池口径）
    sl = g.index[g.tradable.fillna(False).values]
    if len(sl) < 30:
        parts.append(g)
        continue
    # 截面去极值（1%/99%）：MOM 存在千倍级异常，不去极值会把 TM2 压扁
    for c in ["TC", "MOM", "size", "bp"]:
        g.loc[sl, c] = wins(g.loc[sl, c])
    for c in ["TC", "MOM"]:
        g.loc[sl, c + "_z"] = zscore(g.loc[sl, c].astype(float))
    g.loc[sl, "TM1"] = np.sign(g.loc[sl, "MOM_z"]) * g.loc[sl, "TC_z"]
    g.loc[sl, "TM2"] = -np.abs(g.loc[sl, "MOM_z"] - g.loc[sl, "TC_z"])
    for c in ["TM1", "TM2"]:
        g.loc[sl, c] = wins(g.loc[sl, c])
        g.loc[sl, c + "_z"] = zscore(g.loc[sl, c])

    inds = pd.get_dummies(g.loc[sl, "industry"].fillna("未知"), drop_first=True, dtype=float)
    # 市值缺失不填补：填补等于人为制造观测，会污染残差。缺失行直接不参与回归。
    sz = g.loc[sl, "size"].values
    X = np.column_stack([np.ones(len(sl)), sz, inds.values])
    for c in ["TC", "MOM", "TM1", "TM2"]:
        g.loc[sl, c + "_neu"] = neutralize(g.loc[sl, c].astype(float).values, X)
    parts.append(g)
fac = pd.concat(parts, ignore_index=True)
del parts
log("[11] 标准化与中性化完成")

# ============ 10. 导出 ============
cols = ["trade_date", "ts_code", "industry", "total_mv", "size", "bp",
        "TC", "TC_z", "TC_neu", "MOM", "MOM_z", "MOM_neu",
        "TM1", "TM1_z", "TM1_neu", "TM2", "TM2_z", "TM2_neu",
        "valid_n", "tradable"]
out = fac[cols].copy()
for c in out.columns:
    if out[c].dtype.kind == "f":
        out[c] = out[c].astype("float32")
out.to_parquet(os.path.join(OUT, "factor_data.parquet"), index=False)
log(f"[12] factor_data.parquet {len(out):,} 行 × {len(cols)} 列")

stt_out = stt[["trade_date", "ts_code", "listed_days", "is_st", "suspend_win",
               "is_delisted", "tradable"]].copy()
stt_out.to_parquet(os.path.join(OUT, "trade_status.parquet"), index=False)
log(f"[13] trade_status.parquet {len(stt_out):,} 行")

bm = pd.read_parquet(os.path.join(RAW, "index_daily_hs300.parquet"),
                     columns=["trade_date", "close"])
bm["trade_date"] = bm.trade_date.astype(str)
bm.sort_values("trade_date").to_parquet(os.path.join(OUT, "benchmark.parquet"), index=False)

calx = cal[["cal_date"]].rename(columns={"cal_date": "trade_date"})
calx = calx[(calx.trade_date >= "20100101") & (calx.trade_date <= "20261231")]
calx.sort_values("trade_date").to_parquet(os.path.join(OUT, "trade_cal.parquet"), index=False)
log(f"[14] benchmark.parquet {len(bm)} 行 / trade_cal.parquet {len(calx)} 行")

# ============ 11. 汇总 ============
log("\n==== 因子分布 ====")
log(out[["TC", "MOM", "TM1", "TM2", "size", "bp"]].describe().T[["count", "mean", "std", "min", "max"]].to_string())
log("\n==== 各年月末样本数 ====")
cnt = out.groupby(out.trade_date.str[:4]).size()
log(cnt.to_string())
print("\nDONE")