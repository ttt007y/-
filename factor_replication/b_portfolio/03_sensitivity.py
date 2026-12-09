# -*- coding: utf-8 -*-
"""03_sensitivity.py —— 因子版本敏感性（论文 4.3.2 的诊断表）

同一套池/调仓/记账，只换因子版本：
    纯 TM2（中性化，主口径） vs 纯 TM2（原始）
    强趋势（TC 标准化）      vs 强趋势（TC 中性化）
输出：results/sensitivity_variants.csv
"""
import os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RES_DIR, F_FACTOR, F_RET, REB_START, REB_END, CUTOFF, check_data
from btlib import backtest, metrics

VARIANTS = [("TM2", "纯TM2（中性化）"), ("TM2RAW", "纯TM2（原始）"),
            ("STRONG", "强趋势动量（TC_z）"), ("STRONG_NEU", "强趋势动量（TC中性化）")]


def main():
    check_data()
    fac = pd.read_parquet(F_FACTOR)
    ret = pd.read_parquet(F_RET)
    fac["trade_date"] = fac.trade_date.astype(int)
    ret["trade_date"] = ret.trade_date.astype(int)

    reb = [d for d in sorted(fac.trade_date.unique())
           if (d // 100) % 100 in (6, 12) and REB_START <= d <= REB_END]

    rows = []
    for model, lab in VARIANTS:
        nav, log = backtest(fac, ret, reb, model, cutoff=CUTOFF)
        m = metrics(nav, log)
        m["组合"] = lab
        rows.append(m)

    df = pd.DataFrame(rows)[["组合", "累计收益率", "几何年化", "算术年化", "累计收益(算术)",
                             "夏普(几何)", "最大回撤(周)", "半年胜率", "平均单边换手"]]
    df.to_csv(RES_DIR / "sensitivity_variants.csv", index=False, encoding="utf-8-sig")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
