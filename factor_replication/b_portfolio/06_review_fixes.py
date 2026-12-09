# -*- coding: utf-8 -*-
"""06_review_fixes.py —— 回应复核意见的两项补充计算

1) 成交时点敏感性：信号取调仓日（月末）收盘，成交改为“下一交易日收盘”（T+1），
   其余口径完全不变，衡量“当天收盘选股+当天收盘成交”这一假设的影响。
2) 标准夏普比率：Sharpe = mean(周收益)*52 / (std(周收益)*sqrt(52))，与原有的
   “几何年化/年化波动”比值（改称收益波动比）并列汇报。

输出：results/review_t1.csv、results/review_sharpe.csv
运行：python 06_review_fixes.py
"""
import os, sys
import pandas as pd, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (DATA_DIR, RES_DIR, F_FACTOR, F_RET, F_BENCH,
                    REB_START, REB_END, CUTOFF, check_data)
from btlib import backtest, weekly, metrics

MODELS = [("BM", "Size+BP基准模型"), ("RM", "Size+BP+TM2研究模型"),
          ("TM2", "纯TM2前30"), ("STRONG", "强趋势动量"), ("MOM", "传统动量")]


def main():
    check_data()
    fac = pd.read_parquet(F_FACTOR)
    ret = pd.read_parquet(F_RET)
    bm = pd.read_parquet(F_BENCH)
    for d in (fac, ret, bm):
        d["trade_date"] = d["trade_date"].astype(int)

    snap = sorted(fac.trade_date.unique())
    reb = [d for d in snap if (d // 100) % 100 in (6, 12) and REB_START <= d <= REB_END]

    b0 = bm[(bm.trade_date >= 20120101) & (bm.trade_date <= CUTOFF)].set_index("trade_date")["close"]
    bw = weekly(b0 / b0.iloc[0])
    bw["ret"] = bw["nav"].pct_change()

    # ---------- 1. T+1 成交 ----------
    t1 = []
    for code, name in MODELS:
        nav0, log0 = backtest(fac, ret, reb, code, cost_bps=0.0, cutoff=CUTOFF, exec_lag=0)
        nav1, log1 = backtest(fac, ret, reb, code, cost_bps=0.0, cutoff=CUTOFF, exec_lag=1)
        m0, m1 = metrics(nav0, log0), metrics(nav1, log1)
        t1.append({"组合": name,
                   "T日成交累计": m0["累计收益率"], "T+1成交累计": m1["累计收益率"], "累计差": m1["累计收益率"] - m0["累计收益率"],
                   "T日成交几何年化": m0["几何年化"], "T+1成交几何年化": m1["几何年化"], "年化差": m1["几何年化"] - m0["几何年化"],
                   "T日成交算术年化": m0["算术年化"], "T+1成交算术年化": m1["算术年化"],
                   "T日换手": m0["平均单边换手"], "T+1换手": m1["平均单边换手"]})
    t1df = pd.DataFrame(t1)
    t1df.to_csv(RES_DIR / "review_t1.csv", index=False, encoding="utf-8-sig")

    # ---------- 2. 标准夏普 ----------
    rows = []
    for tag, label, fn in [("BM", "Size+BP基准模型", "nav_weekly_BM.csv"),
                           ("RM", "Size+BP+TM2研究模型", "nav_weekly_RM.csv"),
                           ("TM2", "纯TM2前30", "nav_weekly_TM2.csv"),
                           ("STRONG", "强趋势动量", "nav_weekly_STRONG.csv"),
                           ("MOM", "传统动量", "nav_weekly_MOM.csv")]:
        w = pd.read_csv(RES_DIR / fn)
        r = w["ret"].dropna()
        vol = r.std(ddof=1) * np.sqrt(52)
        rows.append({"组合": label,
                     "周均收益": r.mean(), "周收益标准差": r.std(ddof=1),
                     "年化波动": vol,
                     "夏普(标准)": r.mean() * 52 / vol,
                     "收益波动比": (w["nav"].iloc[-1] ** (1 / ((pd.to_datetime(w["date"].iloc[-1]) - pd.to_datetime(w["date"].iloc[0])).days / 365.25)) - 1) / vol})
    r = bw["ret"].dropna()
    vol = r.std(ddof=1) * np.sqrt(52)
    ys = (pd.to_datetime(bw["date"].iloc[-1]) - pd.to_datetime(bw["date"].iloc[0])).days / 365.25
    rows.append({"组合": "沪深300", "周均收益": r.mean(), "周收益标准差": r.std(ddof=1), "年化波动": vol,
                 "夏普(标准)": r.mean() * 52 / vol,
                 "收益波动比": (bw["nav"].iloc[-1] ** (1 / ys) - 1) / vol})
    sh = pd.DataFrame(rows)
    sh.to_csv(RES_DIR / "review_sharpe.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 240)
    print("=== T+1 成交敏感性 ===")
    print(t1df.round(4).to_string(index=False))
    print("\n=== 标准夏普 ===")
    print(sh.round(4).to_string(index=False))
    print("\nDONE")


if __name__ == "__main__":
    main()
