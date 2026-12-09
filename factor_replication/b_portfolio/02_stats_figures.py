# -*- coding: utf-8 -*-
"""02_stats_figures.py —— 股票池核验、选股明细与持仓重合、两张净值图

依赖：01_b_models.py 已跑完（需要 rebalance_log_* 与 nav_weekly_*）
输出：results/pool_stats.csv、pool_by_year.csv、pool_exclusions.csv、
     holdings_all.csv、overlap.csv、holdings_20240628_{BM,RM,TM2}.csv
     figures/图1_净值对比.png、图2_超额净值.png
"""
import os, sys
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RES_DIR, FIG_DIR, F_FACTOR, F_STATUS, check_data

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_weekly(fn):
    return pd.read_csv(RES_DIR / fn, parse_dates=["date"])


def zs(s):
    """截面 z 分数（总体标准差）"""
    return (s - s.mean()) / s.std(ddof=0)


def main():
    check_data()
    fac = pd.read_parquet(F_FACTOR)
    st = pd.read_parquet(F_STATUS)
    for d in (fac, st):
        d["trade_date"] = d["trade_date"].astype(int)

    # ---------- 1. 股票池核验 ----------
    stat = {
        "总股票-月观测": len(fac),
        "月末截面数": fac.trade_date.nunique(),
        "月均股票数": round(len(fac) / fac.trade_date.nunique(), 0),
        "进入股票池（tradable）": int(fac.tradable.sum()),
        "池内占比": round(fac.tradable.mean() * 100, 2),
        "历史ST标记数": int(st.is_st.sum()),
        "上市不足183天数": int((st.listed_days < 183).sum()),
        "退市状态数": int(st.is_delisted.sum()),
        "回望期停牌>80天数": int((st.suspend_win > 80).sum()),
        "行业缺失数": int(fac.industry.isna().sum()),
        "市值缺失数": int(fac.total_mv.isna().sum()),
        "BP缺失数": int(fac.bp.isna().sum()),
        "BP为负数": int((fac.bp < 0).sum()),
        "valid_n 中位数": int(fac.valid_n.median()),
    }
    pd.Series(stat).to_csv(RES_DIR / "pool_stats.csv", encoding="utf-8-sig", header=False)
    print(pd.Series(stat).to_string())

    yr = (fac.assign(y=fac.trade_date // 10000).groupby("y")
          .agg(股票数=("ts_code", "nunique"), 池内=("tradable", "sum"), 观测=("tradable", "size")))
    yr.to_csv(RES_DIR / "pool_by_year.csv", encoding="utf-8-sig")

    pd.DataFrame({
        "原因": ["上市不足183天", "历史ST", "已退市", "回望期停牌>80天"],
        "命中数": [(st.listed_days < 183).sum(), st.is_st.sum(),
                  st.is_delisted.sum(), (st.suspend_win > 80).sum()]
    }).to_csv(RES_DIR / "pool_exclusions.csv", index=False, encoding="utf-8-sig")

    # 池内/池外分解：各项互斥后必须正好加总回全表，回答“少掉的 216 行去哪了”
    in_pool = int(fac.tradable.sum())
    out_pool = int((~fac.tradable).sum())
    out_st = int(((~fac.tradable) & st.is_st).sum())          # 池外且历史 ST
    out_nost = out_pool - out_st                              # 池外且非 ST
    rec = pd.DataFrame({
        "项目": ["全表股票-月", "进入股票池", "池外·历史ST", "池外·非ST（退市且无行情/估值数据）", "合计核对"],
        "行数": [len(fac), in_pool, out_st, out_nost, in_pool + out_st + out_nost],
        "占全表(%)": [100.0, round(in_pool / len(fac) * 100, 2), round(out_st / len(fac) * 100, 2),
                     round(out_nost / len(fac) * 100, 2), round((in_pool + out_st + out_nost) / len(fac) * 100, 2)],
    })
    rec.to_csv(RES_DIR / "pool_reconcile.csv", index=False, encoding="utf-8-sig")
    print("\n=== 池内分解（应闭合）===")
    print(rec.to_string(index=False))
    assert in_pool + out_st + out_nost == len(fac), "池内分解未闭合"

    # 负 BP：全表有、池内是否有
    bp_neg_all = int((fac.bp < 0).sum())
    bp_neg_pool = int((fac.loc[fac.tradable, "bp"] < 0).sum())
    print("负 BP：全表 %d 条（%.2f%%），池内 %d 条" % (bp_neg_all, bp_neg_all / len(fac) * 100, bp_neg_pool))

    # ---------- 2. 选股明细与重合度 ----------
    picks_all = []
    for tag, name in [("BM", "Size+BP基准模型"), ("RM", "Size+BP+TM2研究模型"), ("TM2", "纯TM2前30")]:
        lg = pd.read_csv(RES_DIR / f"rebalance_log_{tag}.csv")
        for _, r in lg.iterrows():
            for c in str(r["picks"]).split(","):
                picks_all.append({"组合": name, "rebalance_date": int(r["rebalance_date"]), "ts_code": c})
    pk = pd.DataFrame(picks_all)
    pk.to_csv(RES_DIR / "holdings_all.csv", index=False, encoding="utf-8-sig")

    ov = []
    for d0 in sorted(pk.rebalance_date.unique()):
        a = set(pk[(pk.组合 == "Size+BP基准模型") & (pk.rebalance_date == d0)].ts_code)
        b = set(pk[(pk.组合 == "Size+BP+TM2研究模型") & (pk.rebalance_date == d0)].ts_code)
        t = set(pk[(pk.组合 == "纯TM2前30") & (pk.rebalance_date == d0)].ts_code)
        ov.append({"rebalance_date": d0, "BM与RM重合": len(a & b), "RM与TM2重合": len(b & t)})
    ovd = pd.DataFrame(ov)
    ovd.to_csv(RES_DIR / "overlap.csv", index=False, encoding="utf-8-sig")
    print("\nBM/RM 平均重合 %.1f 只；RM/TM2 平均重合 %.1f 只"
          % (ovd.iloc[:, 1].mean(), ovd.iloc[:, 2].mean()))

    # 末期（2024-06-28）三组合名单
    last = 20240628
    x = fac[(fac.trade_date == last) & fac.tradable].dropna(subset=["size", "bp"]).copy()
    x["score"] = zs(x["size"]) + zs(x["bp"])
    bm_l = x.sort_values("score", ascending=False).head(30)[["ts_code", "industry", "total_mv", "bp", "score"]]

    x2 = fac[(fac.trade_date == last) & fac.tradable].dropna(subset=["size", "bp", "TM2_neu"]).copy()
    x2["score"] = zs(x2["size"]) + zs(x2["bp"]) + zs(x2["TM2_neu"])
    rm_l = x2.sort_values("score", ascending=False).head(30)[
        ["ts_code", "industry", "total_mv", "bp", "TM2_neu", "score"]]

    tm_l = (fac[(fac.trade_date == last) & fac.tradable].dropna(subset=["TM2_neu"])
            .sort_values("TM2_neu", ascending=False).head(30)[["ts_code", "industry", "total_mv", "TM2_neu"]])

    bm_l.to_csv(RES_DIR / "holdings_20240628_BM.csv", index=False, encoding="utf-8-sig")
    rm_l.to_csv(RES_DIR / "holdings_20240628_RM.csv", index=False, encoding="utf-8-sig")
    tm_l.to_csv(RES_DIR / "holdings_20240628_TM2.csv", index=False, encoding="utf-8-sig")
    print("\n2024-06-28 池 %d 只；三组合行业前 3 与平均市值（亿）："
          % len(fac[(fac.trade_date == last) & fac.tradable]))
    for nm, df in [("BM", bm_l), ("RM", rm_l), ("TM2", tm_l)]:
        print("  %-4s %s  平均市值 %.1f" % (nm, df.industry.value_counts().head(3).to_dict(),
                                          df.total_mv.mean() / 10000))

    # ---------- 3. 图 1：净值对比 ----------
    fig, axes = plt.subplots(2, 1, figsize=(9, 9), gridspec_kw={"height_ratios": [3, 2]})
    a = axes[0]
    for fn, lab, c, lw in [("nav_weekly_TM2.csv", "趋势清晰动量（纯TM2前30）", "#1f4e79", 2.2),
                           ("nav_weekly_STRONG.csv", "强趋势动量", "#c00000", 1.4),
                           ("nav_weekly_MOM.csv", "传统动量", "#7f7f7f", 1.2),
                           ("hs300_weekly.csv", "沪深300（本文基准）", "#bfbfbf", 1.4)]:
        w = load_weekly(fn)
        a.plot(w["date"], w["nav"], label=lab, color=c, linewidth=lw)
    a.set_title("研报表12 复刻：30 只股票组合累计净值（2012-01 ~ 2024-10，半年调仓）", fontsize=11)
    a.legend(loc="upper left", fontsize=9, frameon=False)
    a.grid(alpha=0.3)
    a.set_ylabel("净值（期初=1）")

    b = axes[1]
    for fn, lab, c, lw in [("nav_weekly_BM.csv", "Size+BP 基准模型", "#2e75b6", 1.6),
                           ("nav_weekly_RM.csv", "Size+BP+TM2 研究模型", "#c55a11", 2.0)]:
        w = load_weekly(fn)
        b.plot(w["date"], w["nav"], label=lab, color=c, linewidth=lw)
    w = load_weekly("hs300_weekly.csv")
    b.plot(w["date"], w["nav"], label="沪深300（本文基准）", color="#a6a6a6", linewidth=1.2)
    b.set_title("课程多因子模型：周度累计净值（2012-01 ~ 2024-10）", fontsize=11)
    b.legend(loc="upper left", fontsize=9, frameon=False)
    b.grid(alpha=0.3)
    b.set_ylabel("净值（期初=1）")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "图1_净值对比.png", dpi=200)
    plt.close()

    # ---------- 图 2：超额净值 ----------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    hs = load_weekly("hs300_weekly.csv").set_index("date")["nav"]
    for fn, lab, c in [("nav_weekly_BM.csv", "Size+BP 超额", "#2e75b6"),
                       ("nav_weekly_RM.csv", "Size+BP+TM2 超额", "#c55a11")]:
        w = load_weekly(fn).set_index("date")["nav"]
        al = pd.concat([w, hs], axis=1).dropna()
        ex = al.iloc[:, 0] / al.iloc[:, 1]
        ax.plot(ex.index, ex / ex.iloc[0], label=lab, color=c, linewidth=1.8)
    ax.axhline(1, color="k", linewidth=0.8, linestyle="--")
    ax.set_title("相对沪深300 的累计超额净值", fontsize=11)
    ax.legend(fontsize=9, frameon=False)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "图2_超额净值.png", dpi=200)
    plt.close()
    print("\nfigures done")


if __name__ == "__main__":
    main()
