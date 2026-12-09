# -*- coding: utf-8 -*-
"""4.1 三张图（数据全部来自 group_monthly.csv / ic_series.csv / netvalue_semi.csv）

图1 TM2 十分组：保留 10 根柱子，用配色与标注突出「G1→G2 跃升」和「G4~G10 平台」
图2 累计 IC：154 个月，四条曲线
图3 多空净值：半年非重叠 30 期（不与月度滚动的分组收益混用）
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import paths  # 仓库统一路径配置
BASE = str(paths.DATA)
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10
plt.rcParams["axes.edgecolor"] = "#444444"
plt.rcParams["axes.linewidth"] = 0.8

C_Y0, C_Y1 = "201201", "202410"

g = pd.read_csv(os.path.join(BASE, "group_monthly.csv"))
g["trade_date"] = g.trade_date.astype(str)
grep = g[(g.trade_date.str[:6] >= C_Y0) & (g.trade_date.str[:6] <= C_Y1)]

# ---------------- 图 1：TM2 十分组 ----------------
m = np.array([grep[f"TM2_G{i}"].mean() * 100 for i in range(1, 11)])
ls = (grep["TM2_G10"] - grep["TM2_G1"]).mean() * 100
avg = grep["TM2_G1"].notna().sum()

c_g1, c_g2, c_g3, c_hi = "#8C3A47", "#C77B87", "#D9C1B4", "#D6DBE1"
cols = [c_g1, c_g2, c_g3] + [c_hi] * 7

fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=300)
x = np.arange(10)
bars = ax.bar(x, m, width=0.62, color=cols, edgecolor="#FFFFFF", linewidth=1.2, zorder=3)

ax.set_ylim(0, 8.8)
ax.set_yticks(np.arange(0, 8.1, 1))

# G4~G10 平台底纹
ax.add_patch(Rectangle((2.55, 0), 7.1, 8.8, facecolor="#F0F2F5",
                       edgecolor="none", zorder=0))
ax.axhline(m.mean(), color="#9AA0A6", ls=(0, (4, 3)), lw=1.0, zorder=2)

for i, v in enumerate(m):
    ax.text(i, v + 0.13, f"{v:.2f}", ha="center", va="bottom",
            fontsize=10.5 if i < 2 else 9.5,
            fontweight="bold" if i < 2 else "normal",
            color=c_g1 if i == 0 else (c_g2 if i == 1 else "#5A5F66"),
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85),
            zorder=6)

ax.set_xticks(x)
ax.set_xticklabels([f"G{i}" for i in range(1, 11)], fontsize=10)
ax.set_ylabel("未来六个月平均收益（%）", fontsize=10.5)
ax.grid(axis="y", color="#E5E7EB", lw=0.7, zorder=1)
ax.set_axisbelow(True)
# G3 与 G4 之间的边界提示：黑白打印也能看出平台从左往右数的起点
ax.axvline(2.5, color="#9AA0A6", ls=(0, (2, 2)), lw=0.9, zorder=2)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# G1→G2 跃升
ax.annotate("", xy=(0.92, m[1] + 0.80), xytext=(0.08, m[0] + 0.55),
            arrowprops=dict(arrowstyle="-|>", color=c_g1, lw=1.4,
                            connectionstyle="arc3,rad=-0.32"), zorder=5)
ax.text(0.5, 8.15, f"G1→G2\n+{m[1]-m[0]:.2f} 个百分点",
        ha="center", va="top", fontsize=9, color=c_g1, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", fc="#FBF3F4", ec=c_g1, lw=0.7))

# G4~G10 平台标注
hi = m[3:]
yb = hi.max() + 0.90
ax.annotate("", xy=(3, yb), xytext=(9, yb),
            arrowprops=dict(arrowstyle="-", color="#7A828B", lw=1.0))
for xx in (3, 9):
    ax.plot([xx, xx], [yb, yb - 0.12], color="#7A828B", lw=1.0)
ax.text(6, yb + 0.10,
        f"高因子组收益集中，组间差异较小（{hi.min():.2f}%–{hi.max():.2f}%，极差 {hi.max()-hi.min():.2f}pp）",
        ha="center", va="bottom", fontsize=8.6, color="#4A5158")

ax.set_title(f"图 4-1  TM2 十分组未来六个月平均收益（2012-01 ~ 2024-10，{avg} 期）",
             fontsize=11.5, pad=26)
ax.text(0.5, 1.012, f"多空（G10−G1）= {ls:.2f} 个百分点；组内等权，零成本",
        transform=ax.transAxes, fontsize=9, color="#3C4146",
        ha="center", va="bottom")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "图4-1_TM2十分组收益.png"), bbox_inches="tight")
plt.close(fig)

# ---------------- 图 2：累计 IC ----------------
ic = pd.read_csv(os.path.join(BASE, "ic_series.csv"))
ic = ic[ic.ver == "main"].copy()
ic["trade_date"] = ic.trade_date.astype(str)
ic = ic[(ic.trade_date.str[:6] >= C_Y0) & (ic.trade_date.str[:6] <= C_Y1)].sort_values("trade_date")
xdt = pd.to_datetime(ic.trade_date, format="%Y%m%d")

style = {"TM2":      dict(c="#C0392B", lw=2.2, ls="-",  lab="TM2"),
         "TM2_neu":  dict(c="#E67E22", lw=1.6, ls="--", lab="TM2_neu（中性化）"),
         "TM1":      dict(c="#2E86C1", lw=1.6, ls="-",  lab="TM1"),
         "MOM":      dict(c="#7F8C8D", lw=1.6, ls="-.", lab="MOM（传统动量）")}

fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=300)
ax.axhline(0, color="#9AA0A6", lw=0.9)
for c, st in style.items():
    s = ic[c].fillna(0).cumsum()
    ax.plot(xdt, s, **{k: v for k, v in st.items() if k != "lab"}, label=st["lab"], zorder=3)
    ax.annotate(f"{s.iloc[-1]:.2f}", xy=(xdt.iloc[-1], s.iloc[-1]),
                xytext=(6, 0), textcoords="offset points",
                fontsize=9, color=st["c"], va="center", fontweight="bold")

ax.set_ylabel("累计 IC（ΣIC）", fontsize=10.5)
ax.grid(color="#E5E7EB", lw=0.7)
ax.set_axisbelow(True)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=9.5)
ax.margins(x=0.06)
ax.set_title(f"图 4-2  因子累计 IC（2012-01 ~ 2024-10，{len(ic)} 个月）", fontsize=11.5, pad=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "图4-2_累计IC曲线.png"), bbox_inches="tight")
plt.close(fig)

# ---------------- 图 3：多空组合净值（半年非重叠） ----------------
# 主图严格对齐研报回测区间 2012-01 ~ 2024-10：
# 首期 2011-12 建仓（形成 2012 年初持仓），末期 2024-06 建仓的那一期只算到
# 2024-10-31（4.11 个月，部分持有期）。数据来自 fix_last_period.py 的 semi_periods.csv。
# 全样本 30 期另出附图。
nv = pd.read_csv(os.path.join(BASE, "netvalue_semi.csv"))
nv["trade_date"] = nv.trade_date.astype(str)
sp = pd.read_csv(os.path.join(BASE, "semi_periods.csv"))
sp["formation"] = sp.formation.astype(str)
sp["end_dt"] = sp.end_dt.astype(str)

def shift_month(d, k):
    y, mo = int(d[:4]), int(d[4:6])
    m2 = mo - 1 + k
    y += m2 // 12
    m2 = m2 % 12 + 1
    return f"{y}{m2:02d}"

cal_df = pd.read_parquet(os.path.join(BASE, "handoff", "trade_cal.parquet"))
cal_col = "cal_date" if "cal_date" in cal_df.columns else cal_df.columns[0]
allme = {str(d)[:6]: str(d) for d in sorted(cal_df[cal_col].astype(str).unique())}


def draw(xd, series, fname, title, sub):
    xv = np.asarray(pd.to_datetime(pd.Series(xd)))
    fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=300)
    ax.axhline(1.0, color="#9AA0A6", lw=0.9)
    for c, st in style.items():
        y = np.asarray(series[c])
        ax.plot(xv, y, label=st["lab"], zorder=3,
                color=st["c"], lw=st["lw"], ls=st["ls"])
        ax.annotate(f"{y[-1]:.2f}", xy=(xv[-1], y[-1]), xytext=(6, 0),
                    textcoords="offset points", fontsize=9, color=st["c"],
                    va="center", fontweight="bold")
    ax.set_ylabel("净值（期初 = 1）", fontsize=10.5)
    ax.grid(color="#E5E7EB", lw=0.7)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    ax.margins(x=0.06)
    ax.set_title(title, fontsize=11.5, pad=26)
    ax.text(0.5, 1.012, sub, transform=ax.transAxes, fontsize=9.2,
            color="#C0392B", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), bbox_inches="tight")
    plt.close(fig)


# 主图：截断末期
perf_df = pd.read_csv(os.path.join(BASE, "ls_perf.csv"))
p_tm2 = perf_df[(perf_df.span == "trunc") & (perf_df.factor == "TM2")].iloc[0]
xd = pd.to_datetime(sp.end_dt, format="%Y%m%d")
xd = pd.concat([pd.Series([pd.to_datetime(sp.formation.iloc[0], format="%Y%m%d")]), xd],
               ignore_index=True)
series = {}
for c in style:
    v = np.concatenate([[1.0], np.cumprod(1 + sp[f"{c}_LS"].to_numpy(dtype="float64"))])
    series[c] = v
draw(xd, series, "图4-3_多空组合净值.png",
     f"图 4-3  多空组合净值（半年非重叠，{len(sp)} 期，2012-01 ~ 2024-10）",
     f"TM2 多空：几何年化 {p_tm2.ann*100:.2f}%    夏普 {p_tm2.shp:.2f}（仅 25 个完整半年期）    "
     f"期末观测点最大回撤 {p_tm2.mdd*100:.2f}%")

# 附图：全样本 30 期
td = nv.trade_date.tolist()
end = [allme[shift_month(d, 6)] for d in td]
xd2 = pd.to_datetime([allme[shift_month(td[0], -6)]] + end, format="%Y%m%d")
p_all = perf_df[(perf_df.span == "all") & (perf_df.factor == "TM2")].iloc[0]
series2 = {c: np.concatenate([[1.0], nv[f"{c}_LS"].to_numpy(dtype="float64")])
           for c in style if f"{c}_LS" in nv}
draw(xd2, series2, "附图4-3_多空组合净值_全样本.png",
     f"附图 4-3  多空组合净值（全样本 {len(td)} 期，2011-06 ~ 2026-06）",
     f"TM2 多空：几何年化 {p_all.ann*100:.2f}%    夏普 {p_all.shp:.2f}    "
     f"期末观测点最大回撤 {p_all.mdd*100:.2f}%")

print("图 4-3：主口径 26 期（末期截断至 2024-10-31）")
print("附图 4-3：全样本 30 期")
print("已生成：")
for f in sorted(os.listdir(FIG)):
    print("  ", f, f"{os.path.getsize(os.path.join(FIG,f))/1024:.0f} KB")