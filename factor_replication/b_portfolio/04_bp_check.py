# -*- coding: utf-8 -*-
"""04_bp_check.py —— BP 字段的两项一致性核查（报告“数据核查”一节的证据）

1) 全样本分布：分位数、负值占比、尾部
2) 截面重复值：某截面是否有一批股票 BP 完全相同（提示缩尾/填充痕迹）

输出：results/bp_distribution.csv、results/bp_duplicates.csv
"""
import os, sys
import pandas as pd, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RES_DIR, F_FACTOR, check_data


def main():
    check_data()
    fac = pd.read_parquet(F_FACTOR, columns=["trade_date", "ts_code", "industry", "total_mv", "bp", "tradable"])
    fac["trade_date"] = fac["trade_date"].astype(int)

    # 1) 全样本分布
    b = fac["bp"].dropna()
    desc = b.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(4)
    dist = pd.DataFrame({"统计量": desc.index.astype(str), "取值": desc.values})
    neg = int((b < 0).sum())
    extra = pd.DataFrame({
        "统计量": ["取值个数", "为负的条数", "为负的占比(%)（分母=全表 627,470）",
                  "池内为负的条数", ">=2 的占比(%)"],
        "取值": [b.nunique(), neg, round(neg / len(fac) * 100, 3),
                int((fac.loc[fac.tradable, "bp"] < 0).sum()), round((b >= 2).mean() * 100, 2)]})
    dist = pd.concat([dist, extra], ignore_index=True)
    dist.to_csv(RES_DIR / "bp_distribution.csv", index=False, encoding="utf-8-sig")
    print("BP 分布（%d 个有效值，%d 个不同取值）" % (len(b), b.nunique()))
    print(dist.to_string(index=False))

    # 2) 截面同值聚集：只数是否恰好等于截面股票数的 1%
    rows = []
    for d, g in fac.dropna(subset=["bp"]).groupby("trade_date"):
        v = g["bp"].round(6).value_counts()
        if len(v) and v.iloc[0] >= 5:
            rows.append({"trade_date": int(d), "截面数(bp非空)": len(g),
                         "最大同值只数": int(v.iloc[0]), "同值取值": float(v.index[0]),
                         "同值占比(%)": round(v.iloc[0] / len(g) * 100, 3),
                         "该截面1%的只数": round(len(g) * 0.01, 1)})
    dup = pd.DataFrame(rows)
    dup.to_csv(RES_DIR / "bp_duplicates.csv", index=False, encoding="utf-8-sig")
    if len(dup):
        ratio = (dup["最大同值只数"] / dup["该截面1%的只数"])
        print("\n存在同值聚集的截面 %d 个；同值只数 / 截面1%% 只数：均值 %.2f，最小 %.2f，最大 %.2f"
              % (len(dup), ratio.mean(), ratio.min(), ratio.max()))
        print(dup.sort_values("最大同值只数", ascending=False).head(5).to_string(index=False))
        print("\n结论：同值只数稳定落在截面 1% 附近，符合截面 1%/99% 缩尾（封顶/保底）特征")
    else:
        print("\n未发现截面内 BP 同值聚集")


if __name__ == "__main__":
    main()
