# -*- coding: utf-8 -*-
"""A 任务最终验收：把论文里的每一个数字回算一遍

只读脚本，不修改任何数据。检查对象是
  paper_draft_4.1.md / paper_draft_4.3.1.md 里出现的数字，
  是否能从 data/ 下的最终输出文件重新得到。
"""
import os
import re
import sys
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import paths  # 仓库统一路径配置
BASE = str(paths.DATA)
HAND = os.path.join(BASE, "handoff")
TOL = 0.006  # 两位小数的四舍五入容差

res = []


def chk(name, got, want, tol=TOL, unit=""):
    ok = (got is not None) and (abs(got - want) <= tol)
    res.append((name, want, got, ok, unit))
    return ok


def rng(s, lo, hi):
    s = s.astype(str)
    return s[(s >= lo) & (s <= hi)]


print("=" * 84)
print("A 任务最终验收")
print("=" * 84)

# ---------- 1. 交付文件 ----------
print("\n[1] 交付文件完整性")
need = ["factor_data.parquet", "ret_day.parquet", "trade_status.parquet",
        "benchmark.parquet", "trade_cal.parquet", "README_给B.md"]
for f in need:
    p = os.path.join(HAND, f)
    ok = os.path.exists(p)
    res.append((f"文件存在 {f}", 1, int(ok), ok, ""))
    print(f"  {'OK  ' if ok else 'MISS'} {f:<26}{os.path.getsize(p)/1048576:8.2f} MB"
          if ok else f"  MISS {f}")

# ---------- 2. 交付文件结构 ----------
print("\n[2] 交付文件结构与约定字段")
fac = pd.read_parquet(os.path.join(HAND, "factor_data.parquet"))
ret = pd.read_parquet(os.path.join(HAND, "ret_day.parquet"))
ts = pd.read_parquet(os.path.join(HAND, "trade_status.parquet"))
cal = pd.read_parquet(os.path.join(HAND, "trade_cal.parquet"))
bm = pd.read_parquet(os.path.join(HAND, "benchmark.parquet"))

chk("factor_data 行数", len(fac), 627470, 0)
chk("factor_data 列数", fac.shape[1], 20, 0)
chk("ret_day 行数", len(ret), 14312242, 0)
chk("trade_status 行数", len(ts), 627470, 0)
chk("trade_cal 行数", len(cal), 4110, 0)
chk("benchmark 行数", len(bm), 4110, 0)
need_cols = ["trade_date", "ts_code", "industry", "total_mv", "size", "bp",
             "TC", "TC_z", "TC_neu", "MOM", "MOM_z", "MOM_neu",
             "TM1", "TM1_z", "TM1_neu", "TM2", "TM2_z", "TM2_neu",
             "valid_n", "tradable"]
miss = [c for c in need_cols if c not in fac.columns]
res.append(("factor_data 字段齐全", 0, len(miss), len(miss) == 0, ""))
print(f"  缺字段: {miss if miss else '无'}")
need_ret = ["trade_date", "ts_code", "ret", "ret_w", "close_adj"]
miss2 = [c for c in need_ret if c not in ret.columns]
res.append(("ret_day 字段齐全", 0, len(miss2), len(miss2) == 0, ""))
print(f"  ret 缺字段: {miss2 if miss2 else '无'}")

fac["trade_date"] = fac.trade_date.astype(str)
print(f"  factor_data 区间 {fac.trade_date.min()} ~ {fac.trade_date.max()}"
      f"  月数 {fac.trade_date.nunique()}")
print(f"  可交易占比 {fac.tradable.fillna(False).mean()*100:.2f}%")
chk("可交易占比", fac.tradable.fillna(False).mean() * 100, 96.85, 0.05, "%")

# ret / ret_w 未缩尾 vs 缩尾
d = (ret["ret"].to_numpy(dtype="float64") != ret["ret_w"].to_numpy(dtype="float64"))
n_diff = int(np.nansum(d))
big = int(np.nansum(np.abs(ret["ret"].to_numpy(dtype="float64")) > 0.5))
bigw = int(np.nansum(np.abs(ret["ret_w"].to_numpy(dtype="float64")) > 0.5))
print(f"  ret != ret_w 行数 {n_diff:,}   |ret|>50% 在 ret 中 {big}，在 ret_w 中 {bigw}")

# ---------- 3. 样本筛选诊断 ----------
print("\n[3] 样本筛选诊断（取自 ic_check.log）")
log = open(os.path.join(BASE, "ic_check.log"), encoding="utf-8").read()
m_pool = int(re.search(r"池内股票-月 ([\d,]+)", log).group(1).replace(",", ""))
m_keep = int(re.search(r"主口径保留\s+([\d,]+)", log).group(1).replace(",", ""))
m_dl = int(re.search(r"持有期内退市\s+([\d,]+)", log).group(1).replace(",", ""))
m_sus = int(re.search(r"持有期停牌>1/3\s+([\d,]+)", log).group(1).replace(",", ""))
pct = float(re.search(r"主口径保留\s+[\d,]+\s+\(([\d.]+)%\)", log).group(1))
print(f"  池内 {m_pool:,}  退市剔除 {m_dl}  停牌剔除 {m_sus}  保留 {m_keep:,} ({pct}%)")
chk("池内股票-月", m_pool, 578057, 0)
chk("退市剔除", m_dl, 346, 0)
chk("停牌>1/3剔除", m_sus, 12538, 0)
chk("主口径保留", m_keep, 565173, 0)
chk("保留占比", pct, 97.77, 0.01, "%")

# ---------- 4. 表 4-1 ----------
print("\n[4] 表 4-1 信息系数")
s = pd.read_csv(os.path.join(BASE, "ic_summary.csv"))
main_rep = s[(s.ver == "main") & (s.span.str.contains("研报区间"))].set_index("factor")
ser = pd.read_csv(os.path.join(BASE, "ic_series.csv"))
ser["trade_date"] = ser.trade_date.astype(str)
sm = ser[(ser.ver == "main") & (ser.trade_date >= "20120101") & (ser.trade_date <= "20241031")]
chk("IC 期数", len(sm), 154, 0)
chk("月均截面股票数", sm.n.mean(), 2934, 0.6)

paper41 = {  # 论文表 4-1 原样
    "TM2":     (0.0443, 0.896, 81.8, 11.12, 7.58),
    "TM2_neu": (0.0295, 0.649, 79.2, 8.06, 4.52),
    "TM1":     (0.0205, 0.329, 68.2, 4.08, 2.43),
    "TM1_neu": (0.0160, 0.337, 64.9, 4.18, 2.24),
    "MOM":     (-0.0369, -0.281, 45.5, -3.48, -1.85),
    "MOM_neu": (-0.0293, -0.311, 42.2, -3.85, -1.96),
    "TC":      (-0.0086, -0.097, 48.1, -1.20, -0.63),
}
print(f"  {'因子':<9}{'IC':>9}{'ICIR':>9}{'胜率':>8}{'t':>8}{'tHAC':>8}   判定")
for k, v in paper41.items():
    r = main_rep.loc[k]
    got = (r.IC, r.ICIR, r.win * 100, r.t, r.t_HAC)
    oks = [chk(f"表4-1 {k} IC", got[0], v[0], 0.0001),
           chk(f"表4-1 {k} ICIR", got[1], v[1], 0.001),
           chk(f"表4-1 {k} 胜率", got[2], v[2], 0.05),
           chk(f"表4-1 {k} t", got[3], v[3], 0.005),
           chk(f"表4-1 {k} t_HAC", got[4], v[4], 0.005)]
    print(f"  {k:<9}{got[0]:>9.4f}{got[1]:>9.3f}{got[2]:>7.1f}%{got[3]:>8.2f}"
          f"{got[4]:>8.2f}   {'OK' if all(oks) else 'FAIL'}")

# ---------- 5. 累计 IC ----------
# 注意：ic_cum.csv 的累加起点是 2011-01（185 期），而图 4-2 与论文用的是
# 2012-01 起算的 154 期累加，两者不能混。这里按图 4-2 的实际口径重算。
print("\n[5] 图 4-2 累计 IC 期末值（2012-01 起算，154 期累加）")
cw = sm  # 已在上一步限定为 2012-01 ~ 2024-10
for k, want in [("TM2", 6.82), ("TM2_neu", 4.54), ("TM1", 3.15), ("MOM", -5.69)]:
    got = cw[k].fillna(0).cumsum().iloc[-1]
    chk(f"累计IC {k}", got, want, 0.006)
    print(f"  {k:<9}{got:>7.3f}  论文 {want:>6.2f}  "
          f"{'OK' if abs(got-want) <= 0.006 else 'FAIL'}")
c185 = pd.read_csv(os.path.join(BASE, "ic_cum.csv"))
c185["trade_date"] = c185.trade_date.astype(str)
r185 = c185[c185.trade_date == "20241031"].iloc[0]
print(f"  （参考）ic_cum.csv 同一天为 2011-01 起算：TM2 {r185.TM2:.3f}，"
      f"MOM {r185.MOM:.3f}，与上图口径不同，不可互换")

# ---------- 6. 表 4-2 十分组 ----------
print("\n[6] 表 4-2 十分组（154 期月度滚动）")
gs = pd.read_csv(os.path.join(BASE, "group_summary.csv"))
rep = gs[gs.span == "rolling_rep"].set_index("factor")
paper42 = {
    "TM2":     ([2.94, 4.65, 5.49, 6.19, 6.38, 6.38, 6.41, 6.63, 6.36, 6.63], 3.70, 8.76),
    "TM2_neu": ([3.19, 4.90, 5.91, 6.00, 6.36, 6.42, 6.33, 6.67, 6.25, 5.38], 2.19, 5.77),
    "TM1":     ([4.45, 5.02, 5.44, 5.66, 6.01, 6.06, 6.22, 5.95, 6.58, 6.68], 2.23, 3.52),
    "MOM":     ([3.60, 6.16, 6.94, 6.73, 6.87, 6.68, 6.50, 5.95, 5.15, 3.49], -0.11, -0.12),
    "TC":      ([6.18, 5.99, 5.95, 5.74, 5.98, 5.60, 5.64, 5.65, 5.57, 5.77], -0.42, -0.69),
}
for k, (gv, ls, tv) in paper42.items():
    r = rep.loc[k]
    got = [r[f"G{i}"] * 100 for i in range(1, 11)]
    dl = max(abs(a - b) for a, b in zip(got, gv))
    oks = [chk(f"表4-2 {k} 组收益", dl, 0, 0.006),
           chk(f"表4-2 {k} 多空", r.LS_mean * 100, ls, 0.006),
           chk(f"表4-2 {k} t", r.LS_t, tv, 0.005)]
    print(f"  {k:<9}最大组差 {dl:.4f}pp  多空 {r.LS_mean*100:6.2f} (论文 {ls:5.2f})"
          f"  t {r.LS_t:6.2f} (论文 {tv:5.2f})  {'OK' if all(oks) else 'FAIL'}")

# 4.1 里的派生数
tm2 = [rep.loc["TM2"][f"G{i}"] * 100 for i in range(1, 11)]
chk("G1→G2 跃升", tm2[1] - tm2[0], 1.72, 0.006)
chk("G4–G10 极差", max(tm2[3:]) - min(tm2[3:]), 0.44, 0.006)
chk("全体均值", np.mean(tm2), 5.81, 0.006)
chk("G4–G10 下限", min(tm2[3:]), 6.19, 0.006)
chk("G4–G10 上限", max(tm2[3:]), 6.63, 0.006)
chk("G1–G5 单期落差", tm2[4] - tm2[0], 3.44, 0.006)
print(f"  G1→G2 {tm2[1]-tm2[0]:.4f}pp  G4–G10 极差 {max(tm2[3:])-min(tm2[3:]):.4f}pp"
      f"  全体均值 {np.mean(tm2):.2f}%")

# ---------- 7. 表 4-3 ----------
print("\n[7] 表 4-3 与研报逐组对照")
repv = [6.33, 9.53, 11.92, 12.93, 13.58, 13.40, 13.35, 13.72, 13.37, 13.58]
ours2 = np.array(tm2) * 2
paper43 = [5.87, 9.31, 10.98, 12.39, 12.76, 12.76, 12.82, 13.26, 12.72, 13.27]
chk("表4-3 年化列", max(abs(ours2 - np.array(paper43))), 0, 0.006)
print(f"  年化列与论文最大差 {max(abs(ours2-np.array(paper43))):.4f}pp")
d = ours2 - np.array(repv)
chk("逐组差值均值", d.mean(), -0.56, 0.006)
chk("差值样本标准差", d.std(ddof=1), 0.22, 0.006)
chk("差值总体标准差", d.std(ddof=0), 0.21, 0.006)
chk("差值最大", d.max(), -0.22, 0.006)
chk("差值最小", d.min(), -0.94, 0.006)
chk("十组均值 本文", ours2.mean(), 11.61, 0.006)
chk("十组均值 研报", np.mean(repv), 12.17, 0.006)
chk("低端落差 本文", ours2[4] - ours2[0], 6.89, 0.006)
chk("低端落差 研报", repv[4] - repv[0], 7.25, 0.006)
chk("高端极差 本文", ours2[5:].max() - ours2[5:].min(), 0.54, 0.006)
chk("高端极差 研报", max(repv[5:]) - min(repv[5:]), 0.37, 0.006)
print(f"  差值均值 {d.mean():+.3f} 样本sd {d.std(ddof=1):.3f} 总体sd {d.std(ddof=0):.3f}"
      f" max {d.max():+.2f} min {d.min():+.2f}")
print(f"  低端 本文 {ours2[4]-ours2[0]:.2f} 研报 {repv[4]-repv[0]:.2f}"
      f" | 高端 本文 {ours2[5:].max()-ours2[5:].min():.2f}"
      f" 研报 {max(repv[5:])-min(repv[5:]):.2f}")

# ---------- 8. 多空绩效 ----------
print("\n[8] 图 4-3 与多空绩效")
perf = pd.read_csv(os.path.join(BASE, "ls_perf.csv"))
tr = perf[(perf.span == "trunc") & (perf.factor == "TM2")].iloc[0]
al = perf[(perf.span == "all") & (perf.factor == "TM2")].iloc[0]
fu = perf[(perf.span == "full26") & (perf.factor == "TM2")].iloc[0]
chk("26期期末净值", tr.nv_end, 2.26, 0.005)
chk("26期几何年化", tr.ann * 100, 6.57, 0.006)
chk("26期夏普", tr.shp, 0.91, 0.006)
chk("26期期点回撤", tr.mdd * 100, -14.75, 0.006)
chk("26期完整半年期数", tr.n_full, 25, 0)
chk("全样本几何年化", al.ann * 100, 5.82, 0.006)
chk("末期完整持有年化", fu.ann * 100, 7.10, 0.006)
chk("154期算术年化", rep.loc["TM2"].LS_mean * 200, 7.39, 0.006)
chk("与研报差", rep.loc["TM2"].LS_mean * 200 - 7.25, 0.14, 0.006)
print(f"  26期 {tr.nv_end:.3f} / {tr.ann*100:.2f}% / 夏普 {tr.shp:.2f} / "
      f"回撤 {tr.mdd*100:.2f}% / 完整期 {int(tr.n_full)}")
print(f"  全样本 {al.ann*100:.2f}%   末期完整 {fu.ann*100:.2f}%")
print(f"  154期算术年化 {rep.loc['TM2'].LS_mean*200:.2f}%  与研报 7.25% 差 "
      f"{rep.loc['TM2'].LS_mean*200-7.25:+.2f}pp")

# ---------- 9. 代码口径抽查 ----------
print("\n[9] 代码口径抽查")
src = {}
for f in ["ic_check.py", "group_check.py", "fix_last_period.py", "draw_figures.py"]:
    src[f] = open(os.path.join(BASE, f), encoding="utf-8").read()
checks = [
    ("ic_check 区间 201201", "201201" in src["ic_check.py"]),
    ("ic_check 区间 202410", "202410" in src["ic_check.py"]),
    ("ic_check HAC lag=5", "lag=5" in src["ic_check.py"]),
    ("ic_check ICIR 不年化", "ICIR 不年化" in src["ic_check.py"]),
    ("group_check 十分组", "NG = 10" in src["group_check.py"]),
    ("group_check 停牌 1/3", "MAX_SUSP" in src["group_check.py"]),
    ("group_check 退市剔除", "delist" in src["group_check.py"].lower()),
    ("fix_last_period 末期 20241031", "20241031" in src["fix_last_period.py"]),
    ("fix_last_period 夏普 sqrt(2)", "np.sqrt(2)" in src["fix_last_period.py"]),
    ("draw_figures 读 semi_periods", "semi_periods.csv" in src["draw_figures.py"]),
]
for n, ok in checks:
    res.append((n, 1, int(ok), ok, ""))
    print(f"  {'OK  ' if ok else 'FAIL'} {n}")

# ---------- 10. 汇总 ----------
print("\n" + "=" * 84)
bad = [r for r in res if not r[3]]
print(f"检查项 {len(res)}  通过 {len(res)-len(bad)}  失败 {len(bad)}")
if bad:
    print("\n失败项：")
    for n, w, g, ok, u in bad:
        print(f"  {n}: 期望 {w}  实际 {g}")
else:
    print("全部通过：论文数字可由最终输出文件完整重算")
print("=" * 84)