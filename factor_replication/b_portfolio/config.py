# -*- coding: utf-8 -*-
"""config.py —— 路径配置（唯一需要改的地方）

默认约定：
    仓库根/data/handoff/  下放 A 交付的 5 个 parquet
    本目录/results、本目录/figures  为输出目录

也可以不改文件，直接用环境变量覆盖：
    set DATA_DIR=D:\\handoff\\handoff
    set OUT_DIR=D:\\out
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT.parent / "data" / "handoff"))
OUT_DIR = Path(os.environ.get("OUT_DIR", ROOT))
RES_DIR = OUT_DIR / "results"
FIG_DIR = OUT_DIR / "figures"

# A 交付的输入文件
F_FACTOR = DATA_DIR / "factor_data.parquet"
F_RET = DATA_DIR / "ret_day.parquet"
F_STATUS = DATA_DIR / "trade_status.parquet"
F_BENCH = DATA_DIR / "benchmark.parquet"
F_CAL = DATA_DIR / "trade_cal.parquet"

# 统一口径（与方案一致，不要随意改）
REB_START = 20111230   # 首个调仓日（2011 年 12 月末）
REB_END = 20240630     # 最后一个调仓日（2024 年 6 月末）
CUTOFF = 20241031      # 回测终点截断（研报对标区间）
N_HOLD = 30            # 每期持仓只数
COST_BPS = 20.0        # 单边换手 × 2‰

for p in (RES_DIR, FIG_DIR):
    p.mkdir(parents=True, exist_ok=True)


def check_data():
    """运行前先确认输入文件都在，避免跑到一半才报错"""
    missing = [f.name for f in (F_FACTOR, F_RET, F_STATUS, F_BENCH, F_CAL) if not f.exists()]
    if missing:
        raise SystemExit(
            "缺少输入文件：%s\n请把 A 交付的 handoff 文件放到 %s，或设置环境变量 DATA_DIR 指向该目录。"
            % ("、".join(missing), DATA_DIR)
        )
