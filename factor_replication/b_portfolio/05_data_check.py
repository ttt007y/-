# -*- coding: utf-8 -*-
"""05_data_check.py —— 输入数据结构初查（换数据/换机器时先跑这个）

打印行列数、字段类型、日期区间，确认前期口径没被悄悄改过。
"""
import os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (F_FACTOR, F_RET, F_STATUS, F_BENCH, F_CAL, check_data)


def show(name, df):
    print("\n=== %s ===" % name)
    print("shape: %s   columns: %s" % (df.shape, list(df.columns)))
    if "trade_date" in df.columns:
        print("trade_date: %s ~ %s，共 %d 个不同日期"
              % (int(df.trade_date.min()), int(df.trade_date.max()), df.trade_date.nunique()))
    print(df.head(3).to_string())


def main():
    check_data()
    fac = pd.read_parquet(F_FACTOR)
    ret = pd.read_parquet(F_RET)
    st = pd.read_parquet(F_STATUS)
    bm = pd.read_parquet(F_BENCH)
    cal = pd.read_parquet(F_CAL)

    show("factor_data", fac)
    show("ret_day", ret)
    show("trade_status", st)
    show("benchmark", bm)
    show("trade_cal", cal)

    # 三张表按主键能否一一对应（口径没变的话行数应完全相等）
    print("\n=== 主键核对 ===")
    print("factor_data 行数 %d，trade_status 行数 %d，是否相等：%s"
          % (len(fac), len(st), len(fac) == len(st)))
    for d in (fac, st):
        d["trade_date"] = d["trade_date"].astype(int)
    m = fac[["trade_date", "ts_code"]].merge(
        st[["trade_date", "ts_code", "tradable"]], on=["trade_date", "ts_code"],
        how="outer", indicator=True, suffixes=("", "_st"))
    print("merge 后 _merge 分布：", m._merge.value_counts().to_dict())
    print("池内占比 %.2f%%" % (fac.tradable.mean() * 100))


if __name__ == "__main__":
    main()
