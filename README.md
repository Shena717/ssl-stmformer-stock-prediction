# 项目目录结构

本项目以 24 只中国 A 股（6 个行业板块）为研究对象，代码按功能与实验阶段模块化组织。以下为仓库根目录起的完整目录结构：

```
stock/
├── README.md                     # 项目说明、环境配置与复现步骤
├── requirements.txt              # 依赖清单（已固定版本）
├── main.py                       # 统一训练 / 测试入口
├── configs/                      # 10 份 YAML 实验配置
│   ├── stock.yaml                # 5 股早期配置
│   ├── stock_ssl.yaml
│   ├── stock24.yaml              # 24 股基线
│   ├── stock24_ssl.yaml
│   ├── stock24_best.yaml         # 阶段三扫描最优（监督）
│   ├── stock24_best_ssl.yaml     # 阶段三扫描最优（SSL）
│   ├── stock24_cons.yaml         # 预测一致性 SSL
│   ├── stock24_ms.yaml           # 多尺度 stride 下采样
│   ├── stock24_ms_avg.yaml       # 多尺度 avg 下采样
│   └── stock24_best_ind.yaml     # 行业图谱先验
├── data/                         # 数据准备与股票池
│   ├── prepare_stock_data.py     # 行情抓取、清洗、邻接图构建
│   ├── stock_pool.py             # 24 只股票 / 6 板块定义
│   ├── sector_analysis.py        # 板块联动统计
│   └── rebuild_raw.py            # raw.npy 离线重建
├── ssl_stmformer/                # 模型核心包
│   ├── __init__.py
│   ├── model.py                  # SSL-STMFormer 主体
│   ├── encoder.py                # 空间 / 时间多头注意力
│   ├── embedding.py              # 时间位置编码
│   ├── masks.py                  # short / long / hop / DTW 多掩码
│   ├── multiscale.py             # 1×/2×/4× 下采样与跨尺度融合
│   ├── ssl.py                    # 聚类、预测一致性与时间鉴别损失
│   ├── data.py                   # 数据集切分与 DataLoader
│   ├── augment.py                # 自监督双视图增强
│   ├── trainer.py                # 训练 / 验证循环
│   └── utils.py                  # MAE / RMSE / MAPE 等指标
├── experiments/                  # 各阶段实验脚本（13 个）
│   ├── run_sweep.py              # 前置：四参数超参扫描
│   ├── sector_cv.py              # 阶段三：板块留一验证
│   ├── compare_sup_ssl.py        # 阶段三：监督 vs SSL 对比
│   ├── multi_seed.py             # 阶段三：多种子稳健性检验
│   ├── diag_ls.py                # 阶段三：l_t 坍缩诊断
│   ├── compare_cons.py           # 阶段三：预测一致性改进
│   ├── compare_ms.py             # 阶段四：多尺度消融
│   ├── diag_crash.py             # 阶段四：崩溃诊断
│   ├── finish_e40s20.py          # 阶段四：40ep 20 seed 补齐
│   ├── market_regime.py          # 阶段四：市场状态分层
│   ├── ablate_long.py            # 阶段五：去 long 因果消融
│   ├── ablate_sector.py          # 阶段五：行业先验贡献度
│   └── sector_cv_compare.py      # 阶段五：严谨板块留一复跑
├── analysis/                     # 统计检验与结果分析（6 个）
│   ├── analyze_gate4.py          # 门控四聚合对比
│   ├── analyze_regime.py         # 市场状态配对分析
│   ├── analyze_ablate_long.py    # 去 long 因果统计
│   ├── analyze_ablate_sector.py  # 行业先验贡献统计
│   ├── analyze_sector_cv_cmp.py  # 留一复跑配对分析
│   └── finish_e80fix.py          # 80 epoch 修复统计
└── results/                      # 19 个实验原始 CSV（论文图表数据源）
    ├── ablate_long.csv
    ├── ablate_sector.csv
    ├── compare_cons.csv
    ├── compare_ms.csv
    ├── compare_ms_e40.csv
    ├── compare_ms_e40s10.csv
    ├── compare_ms_e40s20.csv
    ├── compare_ms_e40s20inc.csv
    ├── compare_ms_e80fix.csv
    ├── compare_ms_gate4.csv
    ├── compare_sup_ssl.csv
    ├── experiments.csv
    ├── market_regime.csv
    ├── multi_seed.csv
    ├── sector_cv.csv
    ├── sector_cv_cmp_e80_base.csv
    ├── sector_cv_cmp_e80_ind.csv
    ├── sector_cv_cmp_smoke_base.csv
    └── sector_cv_cmp_smoke_ind.csv
```

## 目录说明

| 目录 | 内容 |
|---|---|
| `configs/` | 10 份 YAML 实验配置，覆盖监督、SSL、多尺度与行业先验等设置 |
| `data/` | 数据抓取、股票池定义、板块联动统计与 raw.npy 重建脚本 |
| `ssl_stmformer/` | 模型核心包，包含注意力编码器、多掩码、多尺度融合与自监督损失 |
| `experiments/` | 13 个实验脚本，按阶段三至阶段五组织 |
| `analysis/` | 6 个统计检验脚本，负责配对检验、离群识别与结果分析 |
| `results/` | 19 个实验原始 CSV，为论文图表与表格的唯一数据源 |

数据目录、模型权重与日志不随代码发布，可通过 `data/prepare_stock_data.py` 联网重建。
