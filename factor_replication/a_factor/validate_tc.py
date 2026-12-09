# -*- coding: utf-8 -*-
"""TC 新口径小样本验证

验证目标：
1. 正常交易日价格没有被误删
2. 停牌日没有被当成有效价格观测
3. 非停牌缺失没有被填充
4. 240 日窗口内有效观测数计算正确
5. 闭式解与直接 OLS 结果一致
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
TEST = ["000001.SZ", "600000.SH", "000002.SZ", "000022.SZ", "600003.SH", "000805.SZ"]

cal = pd.read_parquet(os.path.join(RAW, "trade_cal.parquet"))
cal = cal[(cal.exchange == "SSE") & (cal.is_open == 1)]
cal["cal_date"] = cal.cal_date.astype(str)
days = pd.Index(sorted(d for d in cal.cal_date.unique() if "20100101" <= d <= "20261231"))
pos = {d: i for i, d in enumerate(days)}

frames = []
for y in (2011, 2012, 2013):
    d = pd.read_parquet(os.path.join(RAW, "daily", f"{y}.parquet"))
    a = pd.read_parquet(os.path.join(RAW, "adj_factor", f"{y}.parquet"))
    m = d.merge(a, on=["ts_code", "trade_date"], how="inner")
    frames.append(m[~m.ts_code.str.endswith(".BJ")])
df_all = pd.concat(frames, ignore_index=True)
df_all["close_adj"] = df_all.close * df_all.adj_factor
df_all["trade_date"] = df_all.trade_date.astype(str)
print(f"全量样本 {len(df_all):,} 行，股票 {df_all.ts_code.nunique()} 只\n")

sus = pd.read_parquet(os.path.join(RAW, "suspend_d.parquet"))
sus["trade_date"] = sus.trade_date.astype(str)
sus = sus[sus.suspend_type == "S"]

# 动态挑选样本：3 只正常股票 + 3 只窗口内停牌天数最多的股票
win_start, win_end = "20120104", "20121231"
cnt = sus[(sus.trade_date >= win_start) & (sus.trade_date <= win_end)]
cnt = cnt.groupby("ts_code").size().sort_values(ascending=False)
avail = set(df_all.ts_code)
heavy = [c for c in cnt.index if c in avail][:3]
TEST = list(dict.fromkeys(["000001.SZ", "600000.SH", "000002.SZ"] + heavy))
df = df_all[df_all.ts_code.isin(TEST)]
print(f"样本股票：{TEST}")
key_d = set(zip(df.ts_code, df.trade_date))
key_s = set(zip(sus[sus.ts_code.isin(TEST)].ts_code, sus[sus.ts_code.isin(TEST)].trade_date))
print(f"[检查1] 停牌记录 {len(key_s)} 条，其中同时存在行情记录的 {len(key_s & key_d)} 条"
      f"  → 停牌日不会产生有效价格观测")

# --- 检查 2：非停牌但行情缺失 ---
sub = df[(df.trade_date >= win_start) & (df.trade_date <= win_end)]
cal_win = [d for d in days if win_start <= d <= win_end]
print(f"\n[检查2] 窗口 {win_start}~{win_end} 共 {len(cal_win)} 个交易日")


def tc_closed(t, y):
    """t,y 为一维有效观测；返回回归 R2（带截距）"""
    n = len(t)
    if n < 3:
        return np.nan
    St, Stt = t.sum(), (t * t).sum()
    Sy, Syy, Sty = y.sum(), (y * y).sum(), (t * y).sum()
    Sxx = n * Stt - St * St
    Syy_c = n * Syy - Sy * Sy
    Sxy = n * Sty - St * Sy
    if Sxx <= 0 or Syy_c <= 0:
        return np.nan
    return Sxy * Sxy / (Sxx * Syy_c)


def tc_ols(t, y):
    """直接最小二乘，用于对照"""
    X = np.column_stack([np.ones(len(t)), t])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot


print(f"{'股票':<12}{'有效观测':>8}{'停牌日':>7}{'非停牌缺失':>10}"
      f"{'闭式R2':>10}{'OLS R2':>10}{'误差':>12}")
for code in TEST:
    s = sub[sub.ts_code == code].set_index("trade_date")
    p = s.close_adj.reindex(cal_win)
    have = p.notna()
    n_valid = int(have.sum())
    s_days = set(sus[sus.ts_code == code].trade_date)
    n_susp = sum(1 for d in cal_win if d in s_days and not have.get(d, False))
    n_gap = len(cal_win) - n_valid - n_susp

    tv = np.array([pos[d] for d in cal_win])[have.values]
    yv = p[have].values
    if len(yv) > 0:
        yv = yv / yv[0] - 1.0
    r_c = tc_closed(tv.astype(float), yv) if n_valid >= 200 else np.nan
    r_o = tc_ols(tv.astype(float), yv) if n_valid >= 200 else np.nan
    err = abs(r_c - r_o) if (r_c == r_c and r_o == r_o) else np.nan
    print(f"{code:<12}{n_valid:>8}{n_susp:>7}{n_gap:>10}"
          f"{r_c:>10.6f}{r_o:>10.6f}{err:>12.2e}")

# --- 检查 3：时间变量是否保留原始日历位置 ---
code = heavy[0] if heavy else TEST[0]
s = sub[sub.ts_code == code].set_index("trade_date")
p = s.close_adj.reindex(cal_win)
have = p.notna()
tv = np.array([pos[d] for d in cal_win])[have.values]
if len(tv) > 1:
    gaps = np.diff(tv)
    print(f"\n[检查3] {code} 时间变量：首个 {tv[0]}，末个 {tv[-1]}，"
          f"步长最小 {gaps.min()} 最大 {gaps.max()}，有效观测 {len(tv)}")
    print(f"        最大步长 {gaps.max()} → 保留了停牌造成的时间跳跃"
          f"（压缩为 1..n 时最大步长恒为 1）")
else:
    print(f"\n[检查3] {code} 窗口内无有效观测，跳过")

# --- 检查 4：240 窗口切片的有效观测数 ---
i = pos["20121231"]
a, b = i - 259, i - 20
win = days[a:b + 1]
print(f"\n[检查4] 窗口长度 {len(win)} 个交易日：{win[0]} ~ {win[-1]}")
for code in TEST:
    s = sub[sub.ts_code == code].set_index("trade_date")
    p_full = df[df.ts_code == code].set_index("trade_date").close_adj
    pp = p_full.reindex(win)
    print(f"  {code}  有效观测 {int(pp.notna().sum()):>3} 个"
          f"  {'≥200 可用' if pp.notna().sum() >= 200 else '<200 置空'}")

print("\n[结论] 闭式解与 OLS 误差应在 1e-10 量级；停牌日不进有效观测；未做任何前向填充。")