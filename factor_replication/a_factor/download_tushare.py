# -*- coding: utf-8 -*-
"""
因子复刻项目 - Tushare 数据下载脚本（可断点续跑）

输出目录: ./raw
  daily/YYYY.parquet          日行情（全A，按交易日拉取，天然含后来退市的股票）
  adj_factor/YYYY.parquet     复权因子（TC 必须用复权价，否则除权日假跳空）
  daily_basic_month.parquet   月末截面市值与PB（Size/BP 用）
  balancesheet.parquet        资产负债表（归母股东权益，含公告日）
  stock_basic.parquet         股票基础信息（L/D/P 三种状态都要）
  namechange.parquet          历史名称变更（识别历史 ST）
  index_member_all.parquet    申万一级行业（含 in_date/out_date，做时点匹配）
  index_daily_hs300.parquet   沪深300 日行情
  suspend_d.parquet           停牌记录
  trade_cal.parquet           交易日历

用法: python download_tushare.py
已存在的文件会跳过，中断后重跑即可续传。
"""
import os, sys, time, json, traceback
from datetime import datetime
import pandas as pd
import tushare as ts

TOKEN = os.environ.get("TS_TOKEN", "")
if not TOKEN:
    raise SystemExit("请先设置环境变量 TS_TOKEN 为自己的 tushare token")
# token 不入库：在 PowerShell 里 $env:TS_TOKEN="你的token" 后运行本脚本
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
LOG = os.path.join(BASE, "_download_log.txt")

START_DATE = "20100101"
END_DATE = datetime.now().strftime("%Y%m%d")

pro = ts.pro_api(TOKEN)


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def call(fn, **kw):
    """带重试的接口调用；识别 tushare 限流返回。"""
    last = None
    for attempt in range(8):
        try:
            df = fn(**kw)
            if df is None:
                return pd.DataFrame()
            # 限流时部分接口返回 code/msg 两列而不是异常
            if "msg" in df.columns and "code" in df.columns:
                last = str(df.iloc[0].to_dict())
                time.sleep(8 * (attempt + 1))
                continue
            return df
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"重试失败 {kw}: {last}")


def save(df, name):
    p = os.path.join(BASE, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    df.to_parquet(p, index=False)
    log(f"  saved {name}  rows={len(df)}")


def exists(name):
    return os.path.exists(os.path.join(BASE, name))


def main():
    os.makedirs(BASE, exist_ok=True)
    log("=" * 70)
    log(f"开始下载  {START_DATE} ~ {END_DATE}")

    # ---------- 1. 交易日历 ----------
    if not exists("trade_cal.parquet"):
        cal = call(pro.trade_cal, exchange="SSE", start_date=START_DATE, end_date=END_DATE)
        save(cal, "trade_cal.parquet")
    else:
        cal = pd.read_parquet(os.path.join(BASE, "trade_cal.parquet"))
    days = sorted(cal.loc[cal["is_open"] == 1, "cal_date"].tolist())
    log(f"交易日数 = {len(days)}")

    # ---------- 2. 股票基础信息（L / D / P 全要，防幸存者偏差） ----------
    if not exists("stock_basic.parquet"):
        parts = []
        for st in ["L", "D", "P"]:
            df = call(pro.stock_basic, list_status=st,
                      fields="ts_code,symbol,name,area,industry,market,list_date,delist_date,is_hs")
            df["list_status"] = st
            parts.append(df)
            log(f"  stock_basic {st}: {len(df)}")
        save(pd.concat(parts, ignore_index=True), "stock_basic.parquet")
    basic = pd.read_parquet(os.path.join(BASE, "stock_basic.parquet"))

    # ---------- 3. 日行情 + 复权因子（按交易日，逐年落盘） ----------
    years = sorted({d[:4] for d in days})
    for kind, api, fields in [
        ("daily", pro.daily, "ts_code,trade_date,close,pct_chg"),
        ("adj_factor", pro.adj_factor, "ts_code,trade_date,adj_factor"),
    ]:
        for y in years:
            name = f"{kind}/{y}.parquet"
            if exists(name):
                continue
            yd = [d for d in days if d[:4] == y]
            buf = []
            for i, d in enumerate(yd, 1):
                df = call(api, trade_date=d, fields=fields)
                if len(df):
                    buf.append(df)
                if i % 50 == 0:
                    log(f"  {kind} {y}: {i}/{len(yd)}")
            if buf:
                save(pd.concat(buf, ignore_index=True), name)

    # ---------- 4. 月末截面市值（Size / BP 用，只取月末交易日） ----------
    if not exists("daily_basic_month.parquet"):
        by_month = {}
        for d in days:
            by_month[d[:6]] = d          # 每天覆盖，最后留下的就是当月最后一个交易日
        month_days = sorted(by_month.values())
        log(f"月末交易日 = {len(month_days)}")
        buf = []
        for i, d in enumerate(month_days, 1):
            df = call(pro.daily_basic, trade_date=d,
                      fields="ts_code,trade_date,total_mv,circ_mv,pb,pe_ttm,turnover_rate")
            if len(df):
                buf.append(df)
            if i % 30 == 0:
                log(f"  daily_basic: {i}/{len(month_days)}")
        save(pd.concat(buf, ignore_index=True), "daily_basic_month.parquet")

    # ---------- 5. 资产负债表（归母股东权益，保留公告日） ----------
    if not exists("balancesheet.parquet"):
        bs = basic.copy()
        bs = bs[~bs["ts_code"].str.match(r"^(900|200)")]      # 剔除 B 股
        bs = bs[bs["list_date"].fillna("19000101") <= END_DATE]
        bs = bs[bs["delist_date"].isna() | (bs["delist_date"] >= START_DATE)]
        codes = sorted(bs["ts_code"].unique())
        log(f"需拉财报的股票数 = {len(codes)}")
        out, buf = [], []
        for i, c in enumerate(codes, 1):
            df = call(pro.balancesheet, ts_code=c, start_date=START_DATE, end_date=END_DATE,
                      fields="ts_code,ann_date,f_ann_date,end_date,report_type,"
                             "total_hldr_eqy_exc_min_int,total_assets,update_flag")
            if len(df):
                buf.append(df)
            if i % 300 == 0:
                out.append(pd.concat(buf, ignore_index=True))
                buf = []
                log(f"  balancesheet: {i}/{len(codes)}")
        if buf:
            out.append(pd.concat(buf, ignore_index=True))
        if out:
            save(pd.concat(out, ignore_index=True), "balancesheet.parquet")

    # ---------- 6. 历史名称变更（识别历史 ST） ----------
    if not exists("namechange.parquet"):
        parts = []
        for y in range(1990, int(END_DATE[:4]) + 1):
            df = call(pro.namechange, start_date=f"{y}0101", end_date=f"{y}1231",
                      fields="ts_code,name,start_date,end_date,ann_date,change_reason")
            if len(df):
                parts.append(df)
        save(pd.concat(parts, ignore_index=True).drop_duplicates(), "namechange.parquet")

    # ---------- 7. 申万一级行业（含生效/失效日期，做时点匹配） ----------
    if not exists("index_member_all.parquet"):
        df = call(pro.index_member_all,
                  fields="l1_code,l1_name,l2_code,l2_name,ts_code,name,in_date,out_date,is_new")
        log(f"  index_member_all rows={len(df)}")
        if len(df) >= 5900:      # 命中接口上限，改为按一级行业分片
            codes = sorted(df["l1_code"].dropna().unique())
            parts = []
            for c in codes:
                p = call(pro.index_member_all, l1_code=c,
                         fields="l1_code,l1_name,l2_code,l2_name,ts_code,name,in_date,out_date,is_new")
                parts.append(p)
            df = pd.concat(parts, ignore_index=True).drop_duplicates()
        save(df, "index_member_all.parquet")

    # ---------- 8. 沪深300 ----------
    if not exists("index_daily_hs300.parquet"):
        parts = []
        for y in years:
            df = call(pro.index_daily, ts_code="399300.SZ", start_date=f"{y}0101", end_date=f"{y}1231",
                      fields="ts_code,trade_date,close,pct_chg")
            if len(df):
                parts.append(df)
        save(pd.concat(parts, ignore_index=True), "index_daily_hs300.parquet")

    # ---------- 9. 停牌记录 ----------
    if not exists("suspend_d.parquet"):
        parts = []
        for y in years:
            for h in (("0101", "0630"), ("0701", "1231")):
                df = call(pro.suspend_d, start_date=f"{y}{h[0]}", end_date=f"{y}{h[1]}")
                if len(df):
                    parts.append(df)
        save(pd.concat(parts, ignore_index=True).drop_duplicates(), "suspend_d.parquet")

    log("全部完成")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("ERROR:\n" + traceback.format_exc())
        sys.exit(1)