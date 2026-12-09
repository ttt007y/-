# -*- coding: utf-8 -*-
"""01_b_models.py —— 主程序：两个多因子模型 + 三个复刻组合 + 成本对照 + 末端敏感性

输出（results/）：
    size_bp_data.csv            各月末 Size/BP/市值/行业/池内标记
    benchmark_model.csv         Size+BP 基准模型日频净值
    research_model.csv          Size+BP+TM2 研究模型日频净值
    pure_tm2_portfolio.csv      纯 TM2 前 30 只日频净值
    strong_trend_portfolio.csv  强趋势动量
    mom_portfolio.csv           传统动量
    hs300_weekly.csv            沪深300 周度净值
    backtest_metrics.csv        五个组合绩效（零成本，主结果）
    backtest_metrics_cost.csv   计费口径
    nav_weekly_*.csv / rebalance_log_*.csv   净值与调仓台账
    sensitivity_tm2.csv         末端截断敏感性

运行：python 01_b_models.py
"""
import os, sys
import pandas as pd, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (DATA_DIR, RES_DIR, F_FACTOR, F_RET, F_BENCH,
                    REB_START, REB_END, CUTOFF, COST_BPS, check_data)
from btlib import backtest, weekly, metrics

MODELS = [("BM", "Size+BP基准模型"), ("RM", "Size+BP+TM2研究模型"),
          ("TM2", "纯TM2前30"), ("STRONG", "强趋势动量"), ("MOM", "传统动量")]


def main():
    check_data()
    print("数据目录：%s" % DATA_DIR)

    fac = pd.read_parquet(F_FACTOR)
    ret = pd.read_parquet(F_RET)
    bm = pd.read_parquet(F_BENCH)
    for d in (fac, ret, bm):
        d["trade_date"] = d["trade_date"].astype(int)

    # 交付件 1：Size/BP 截面数据
    fac[["trade_date", "ts_code", "industry", "total_mv", "size", "bp", "tradable"]].to_csv(
        RES_DIR / "size_bp_data.csv", index=False, encoding="utf-8-sig")

    # 调仓日：每年 6 月末、12 月末的最后一个交易日
    snap = sorted(fac.trade_date.unique())
    reb = [d for d in snap if (d // 100) % 100 in (6, 12) and REB_START <= d <= REB_END]
    print("调仓日 %d 个：%d ~ %d" % (len(reb), reb[0], reb[-1]))

    # 基准：沪深300，周度
    b0 = bm[(bm.trade_date >= 20120101) & (bm.trade_date <= CUTOFF)].set_index("trade_date")["close"]
    bw = weekly(b0 / b0.iloc[0])
    bw["ret"] = bw["nav"].pct_change()
    bw.to_csv(RES_DIR / "hs300_weekly.csv", index=False, encoding="utf-8-sig")

    res = {}
    for code, name in MODELS:
        for bps in (0.0, COST_BPS):
            tag = code if bps == 0 else code + "_cost"
            nav, log = backtest(fac, ret, reb, code, cost_bps=bps, cutoff=CUTOFF)
            navs = weekly(nav)
            navs.to_csv(RES_DIR / f"nav_weekly_{tag}.csv", index=False, encoding="utf-8-sig")
            log.to_csv(RES_DIR / f"rebalance_log_{tag}.csv", index=False, encoding="utf-8-sig")
            nav.rename("nav").rename_axis("trade_date").to_csv(
                RES_DIR / f"nav_daily_{tag}.csv", encoding="utf-8-sig")
            m = metrics(nav, log, bench_weekly=bw)
            m["组合"] = name
            res[tag] = (m, nav, log)
            print("  %-16s 累计 %7.2f%%  几何年化 %6.2f%%  换手 %5.2f%%"
                  % (tag, m["累计收益率"] * 100, m["几何年化"] * 100, m["平均单边换手"] * 100))

    main_tbl = pd.DataFrame([res[c][0] for c, _ in MODELS])
    main_tbl.to_csv(RES_DIR / "backtest_metrics.csv", index=False, encoding="utf-8-sig")
    cost_tbl = pd.DataFrame([res[c + "_cost"][0] for c, _ in MODELS])
    cost_tbl.to_csv(RES_DIR / "backtest_metrics_cost.csv", index=False, encoding="utf-8-sig")

    last_year = (pd.to_datetime(str(bw["date"].iloc[-1])) - pd.to_datetime(str(bw["date"].iloc[0]))).days / 365.25
    hs = {"组合": "沪深300", "累计收益率": bw["nav"].iloc[-1] - 1,
          "几何年化": bw["nav"].iloc[-1] ** (1 / last_year) - 1,
          "年化波动(周)": bw["ret"].dropna().std(ddof=1) * np.sqrt(52),
          "最大回撤(周)": (bw["nav"] / bw["nav"].cummax() - 1).min(),
          "周胜率": (bw["ret"].dropna() > 0).mean()}
    hs["夏普(几何)"] = hs["几何年化"] / hs["年化波动(周)"]
    pd.DataFrame([hs]).to_csv(RES_DIR / "hs300_metrics.csv", index=False, encoding="utf-8-sig")

    # 交付件：组合日频净值
    for tag, fn in [("BM", "benchmark_model.csv"), ("RM", "research_model.csv"),
                    ("TM2", "pure_tm2_portfolio.csv"), ("STRONG", "strong_trend_portfolio.csv"),
                    ("MOM", "mom_portfolio.csv")]:
        res[tag][1].rename("nav").rename_axis("trade_date").to_csv(RES_DIR / fn, encoding="utf-8-sig")

    # 末端截断敏感性：同一组合、只改终点
    sens = []
    for cut, lab in [(20240628, "截断至2024-06（25个完整期）"), (20241031, "截断至2024-10（主口径）"),
                     (20241231, "完整持有至2024-12"), (20261130, "全样本至2026-11")]:
        nav, log = backtest(fac, ret, reb, "TM2", cost_bps=0.0, cutoff=cut)
        m = metrics(nav, log)
        sens.append({"口径": lab, "期数": m["期数"], "年数": m["年数"], "累计收益率": m["累计收益率"],
                     "几何年化": m["几何年化"], "算术年化": m["算术年化"]})
    pd.DataFrame(sens).to_csv(RES_DIR / "sensitivity_tm2.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    print("\n=== 零成本（主结果）===")
    print(main_tbl[["组合", "累计收益率", "几何年化", "算术年化", "夏普(几何)",
                    "最大回撤(周)", "平均单边换手", "年化超额"]].round(4).to_string(index=False))
    print("\n=== 计费口径（单边换手 × 2‰）===")
    print(cost_tbl[["组合", "累计收益率", "几何年化", "算术年化"]].round(4).to_string(index=False))
    print("\n=== 沪深300 ===")
    print(pd.DataFrame([hs]).round(4).to_string(index=False))
    print("\n=== 纯 TM2 末端敏感性 ===")
    print(pd.DataFrame(sens).round(4).to_string(index=False))
    print("\nDONE")


if __name__ == "__main__":
    main()
