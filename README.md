# -[README.md](https://github.com/user-attachments/files/36087623/README.md)
# 价格形成路径与趋势清晰度因子的 A 股复现

《案例实务》期末大作业（2 人组）。复刻对象：西南证券《因子选股系列之五：价格形成路径与趋势清晰度因子》（郑琳琳、盛宝丹，2024-11-11）。

复现分两层：**A 端**从 tushare 原始行情重建因子面板，做信息系数与十分组检验，并与研报逐项对照；**B 端**在因子面板上做多因子选股与组合回测，检验合成因子相对 Size+BP 基准的增强效果。

结论先说：TM2（趋势清晰动量）的方向、显著性与十分组形态基本得到复现，月度滚动口径的多空算术年化与研报相差 0.14 个百分点；中性化之后的相对强度、以及传统动量与 TC 单独使用时的表现，与研报存在实质差异，正文如实报告。**没有为了贴合研报数字调过任何参数。**

---

## 目录结构

```
factor_replication/
├── run_all.py              一键跑完 A 端与 B 端
├── paths.py                仓库统一路径配置（A 端用）
├── requirements.txt
├── a_factor/               A 端：数据 → 因子面板 → IC / 十分组 → 图表 → 验收
├── b_portfolio/            B 端：多因子模型 → 组合回测 → 研报对标
│   ├── config.py           B 端路径配置（默认读 ../data/handoff）
│   ├── btlib.py            回测引擎（份额记账、换手、成本、周度净值、绩效指标）
│   ├── 01_b_models.py … 06_review_fixes.py
│   ├── run_all.py          B 端一键流程 + 结果自检
│   └── README.md           B 端口径细节
└── data/
    ├── handoff/            ← 放 5 个 parquet（不入库）
    ├── raw/                ← tushare 原始数据（不入库，仅保留 stock_basic）
    ├── *.csv               A 端结果：ic_summary、ic_series、group_summary、
    │                       group_monthly、semi_periods、ls_perf、netvalue_semi
    └── figures/            A 端图 4-1、图 4-2、图 4-3 与附图
```

## 环境

Python 3.10+（实测 3.13 / Windows），无 scipy：

```
pip install -r requirements.txt
```

## 数据准备

三档，按需要选：

1. **只看结果**：仓库已提交 A 端全部结果 CSV 与三张图，以及 B 端的绩效表、净值序列、持仓台账、调仓记录与两张图（`b_portfolio/results/`、`b_portfolio/figures/`）。只有 41 MB 的中间表 `size_bp_data.csv` 未入库，跑一次 `01_b_models.py` 即可重建。
2. **想重跑 A 端检验或 B 端回测**：把 5 个 parquet 放进 `data/handoff/`：

   ```
   factor_data.parquet  ret_day.parquet  trade_status.parquet  benchmark.parquet  trade_cal.parquet
   ```

   数据放在别处也行，设置 `FACTOR_DATA`（A 端）或 `DATA_DIR`（B 端）指向即可。
3. **想从原始数据重建因子面板**：在 `data/raw/` 下准备好 tushare 原始数据，然后

   ```
   $env:TS_TOKEN = "自己的 tushare token"    # 下载脚本从环境变量读 token，不入库
   python a_factor/download_tushare.py       # 下载（约 1,400 万行日行情）
   python a_factor/build_factor_panel.py     # 重建 factor_data / ret_day / trade_status
   ```

### 数据为什么不入库

`ret_day.parquet` 单个文件 156 MB，超过 GitHub 单文件 100 MB 的硬限制；五个 parquet 合计 190 MB，`data/raw/` 的 tushare 原始数据另有 159 MB（43 个文件），两者都随仓库上传会让 clone 变得很慢，因此只提交代码与结果。

仓库里唯一保留的数据文件是 `data/raw/stock_basic.parquet`（0.2 MB），它让 A 端的 IC、分组、末期修正与 113 项验收可以在只放 handoff 的情况下直接重跑。

需要数据时从下面任一处获取（两者内容相同，均为 v3 版，BP 已按 `max(ann_date, f_ann_date)` 重建）：

- 网盘（夸克）：https://pan.quark.cn/s/ca18cb54d377　提取码：aFYg　　文件 `趋势清晰度因子复现_数据包.zip`（307 MB），解压后是 `handoff/`（5 个 parquet + 说明）与 `raw/`（tushare 原始数据 43 个文件）
- 或按上面第 3 条用 `download_tushare.py` 自行重新下载并重建，结果与仓库内结果一致。

## 运行

```
python run_all.py            # A 端 5 步 + B 端 6 步
python run_all.py --a-only   # 只跑 A 端：IC → 分组 → 期末修正 → 画图 → 113 项验收
python run_all.py --b-only   # 只跑 B 端
```

B 端也可以单独跑，顺序不能乱（01 的产物是后续步骤的输入）：

```
cd b_portfolio
python run_all.py            # 末尾把五个组合与报告表逐个比对，全对打印 ALL CHECKS PASSED
```

## 脚本与论文章节对照

**A 端（`a_factor/`）**

| 脚本 | 论文位置 | 产出 |
| --- | --- | --- |
| `download_tushare.py` | 3.1.1 数据来源 | `data/raw/` 原始行情、复权因子、财务与状态数据 |
| `build_factor_panel.py` | 3.1.2–3.2.6 因子构建 | `factor_data.parquet`（627,470 × 20）、`ret_day`、`trade_status` |
| `validate_tc.py`、`tc_compare.py` | 3.2.2 与 2.4 的 TC 口径 | 价格水平 R² 与对数价格 R² 的一致性校验（相关 0.9966） |
| `ic_check.py` | 4.1.1、表 4-1 | `ic_summary.csv`、`ic_series.csv`（含 Newey-West t） |
| `group_check.py` | 4.1.3、表 4-2、图 4-1、图 4-2 | `group_summary.csv`、`group_monthly.csv`、`ic_cum.csv` |
| `fix_last_period.py` | 4.1.3 末段、图 4-3 | `semi_periods.csv`、`ls_perf.csv`、`netvalue_semi.csv` |
| `draw_figures.py` | 图 4-1 至图 4-3 | `data/figures/*.png` |
| `verify_final.py` | 附录式自检 | 113 项 PASS/FAIL，全部通过 |

**B 端（`b_portfolio/`）**

| 脚本 | 论文位置 | 产出 |
| --- | --- | --- |
| `05_data_check.py` | 3.3 数据载入与口径对齐 | 行数、字段、日期区间、主键能否一一对应 |
| `02_stats_figures.py`（前半） | 3.3 股票池核验 | `pool_stats.csv`、`pool_by_year.csv`、`pool_reconcile.csv` |
| `04_bp_check.py` | 3.3 BP 校验 | `bp_distribution.csv`、`bp_duplicates.csv` |
| `01_b_models.py` | 3.4、4.2 组合回测 | 两个模型 + 三个复刻组合的净值、`backtest_metrics*.csv`、调仓台账 |
| `02_stats_figures.py`（后半） | 4.2 持仓与净值图 | `holdings_all.csv`、`overlap.csv`、图 1、图 2 |
| `03_sensitivity.py` | 4.3.2 因子版本诊断 | `sensitivity_variants.csv` |
| `06_review_fixes.py` | 4.3.2 成交时点与夏普口径 | `review_t1.csv`、`review_sharpe.csv` |

## 关键口径

**A 端（因子层）**

1. TC 为窗口内复权价对时间位置线性回归的 R²，窗口取月末前 240 个交易日、剔除最近 20 日，含端点共 240 个位置；主口径用价格水平，对数价格版本仅作校验。
2. 有效观测 = 当日有真实成交行情且不在停牌标记表中；时间变量取窗口内原始位置 1–240，停牌不压缩；有效观测少于 200 的股票—月不进面板。
3. 处理顺序：池内 1%/99% 去极值 → TC/MOM 标准化并合成 → 合成因子再去极值、标准化 → 市值 + 申万一级行业中性化。
4. 中性化回归的自变量只有缩尾后的 Size 与行业虚拟变量，**BP 不进入中性化**，它只作为后续选股模型的基础变量。
5. BP 的可得日期取 `max(ann_date, f_ann_date)`，同一报告期保留可得最早的一版；若用 `ann_date`，等于提前约 281 天引用尚未披露的报表。
6. 未来收益为形成日之后 6 个月内原始日收益率的累乘，主口径剔除持有期内退市与持有期无成交占比超过三分之一的样本。

**B 端（组合层）**

1. 一切排序、分组、选股都在 `fac[fac.tradable]` 上做，`_z`／`_neu` 只在池内计算。
2. 调仓日为每年 6 月末、12 月末的最后一个交易日；30 只等权；持有期内不再平衡。
3. 换手 `turn = 0.5 × Σ|w_new − w_old|`，成本 `= turn × 2‰`；主结果零成本，另跑计费版。
4. 回测截断至 2024-10-31，最后一期只有 4.11 个月，只计可观察收益，不外推半年。
5. 价格一律用后复权收盘价；`ret_day` 里没有记录即当天没成交，按最后可得价冻结市值，不做 `fillna(0)`。
6. 主结果用中性化版 `TM2_neu`，原始版只作诊断对照。

## 主要结果

**信息系数（2012-01—2024-10，154 个月）**

| 因子 | IC | ICIR | 胜率 | t | t(HAC) |
| --- | --- | --- | --- | --- | --- |
| TM2 | 0.0443 | 0.896 | 81.8% | 11.12 | 7.58 |
| TM2_neu | 0.0295 | 0.649 | 79.2% | 8.06 | 4.52 |
| TM1 | 0.0205 | 0.329 | 68.2% | 4.08 | 2.43 |
| MOM | −0.0369 | −0.281 | 45.5% | −3.48 | −1.85 |
| TC | −0.0086 | −0.097 | 48.1% | −1.20 | −0.63 |

TM2 十分组多空（G10−G1）平均半年收益 3.70%，算术年化 7.39%，t = 8.76；研报对应 7.25%、t = 9.95。

**组合回测（零成本、截断至 2024-10-31）**

| 组合 | 累计收益率 | 几何年化 | 平均单边换手 |
| --- | --- | --- | --- |
| Size+BP 基准模型 | 379.36% | 12.98% | 50.36% |
| Size+BP+TM2 研究模型 | 897.01% | 19.62% | 71.79% |
| 纯 TM2 前 30 只 | 198.91% | 8.90% | 94.49% |
| 强趋势动量 | 331.35% | 12.06% | — |
| 传统动量 | 17.82% | 1.29% | — |

## 已知限制

1. 行业分类为申万一级静态快照，无法还原样本期内的行业调整，行业中性化精度受此限制。
2. 停牌记录早年覆盖不全，故有效观测以「当日是否有真实成交行情」为主判据，停牌标记仅作辅助。
3. 本文用 tushare 数据与后复权价，研报用 Wind 与未声明复权方式的收盘价；两者在样本覆盖与分类精度上本就不同，未做数值对齐。
4. 基准指数只取到沪深 300，研报用万得全A，两者不能并列比较。
5. 研报的夏普与最大回撤基于连续净值路径，与本文的离散期点指标不同口径，正文未作数值比较。

## 分工

A：数据构建、因子面板、3.1、3.2、4.1、4.3.1、参考文献。
B：3.3、3.4、4.2、4.3.2、第五章、回测代码与结果文件。
