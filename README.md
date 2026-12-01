# SSL-STMFormer：面向多股多板块联动的股票预测研究

本仓库是科研训练项目「SSL-STMFormer 股票预测」的完整实验代码。项目以 **24 只中国 A 股（6 个行业板块，每板块 4 只）** 为研究对象，在 STMFormer 时空注意力架构上引入自监督学习（SSL）、多掩码注意力（short 近邻 + long 长程纠缠）、多尺度时间建模与行业图谱先验，系统检验了「多股多板块联动」假设。

核心结论（详见论文正文）：

- 监督模型在 20 seed 下的 MAE 为 **7.702 ± 0.938**，自监督版本为 **8.407 ± 1.068**，SSL 未带来稳健增益；
- 多尺度建模在 10 seed 下仅有边缘改善（p≈0.06），20 seed 的「性能崩溃」经诊断确认为训练预算不足而非模型缺陷，80 epoch 修复后结论仍为中性；
- 去掉 long 长程掩码后 MAE 平均上升 **0.42**，5 组中 4 组变差，为长程联动提供了弱因果证据；
- 行业图谱先验带来小幅改善但不显著；严谨板块留一复跑为 3/6 板块改善、3/6 恶化，无稳健跨板块泛化增益。

> 项目定位是**方法验证与诚实报告**，而非追求榜单精度。所有图表和表格数值均由 `results/` 下的原始 CSV 现场计算生成，不含手工填入的统计量。

---

## 1. 目录结构

```
stock_prediction/
├── README.md                     # 本文件
├── requirements.txt              # 依赖清单（已固定版本）
├── main.py                       # 统一训练 / 测试入口
├── configs/                      # 10 份 YAML 实验配置
│   ├── stock.yaml / stock_ssl.yaml                 # 5 股早期配置
│   ├── stock24.yaml / stock24_ssl.yaml             # 24 股基线配置
│   ├── stock24_best.yaml / stock24_best_ssl.yaml   # 阶段三扫描最优配置
│   ├── stock24_cons.yaml                           # 预测一致性 SSL 配置
│   ├── stock24_ms.yaml / stock24_ms_avg.yaml       # 多尺度配置
│   └── stock24_best_ind.yaml                       # 行业图谱先验配置
├── data/
│   ├── prepare_stock_data.py     # 行情抓取、清洗、技术指标、邻接图构建
│   ├── stock_pool.py             # 24 只股票 / 6 板块定义
│   ├── sector_analysis.py        # 板块联动统计
│   ├── rebuild_raw.py            # 从滑动窗口 NPZ 重建 raw.npy（离线备用）
│   └── stock_data24/             # 生成的数据集（建议不上传，见第 7 节）
├── ssl_stmformer/                # 模型核心包
│   ├── model.py                  # SSL-STMFormer 主体，整合各开关
│   ├── encoder.py                # 空间 / 时间多头注意力编码器
│   ├── embedding.py              # 时间位置编码
│   ├── masks.py                  # short / long / hop / DTW 多掩码
│   ├── multiscale.py             # 1×/2×/4× 下采样与跨尺度融合
│   ├── ssl.py                    # 聚类、预测一致性与时间鉴别损失
│   ├── data.py / augment.py      # 数据加载 / 自监督双视图增强
│   └── trainer.py / utils.py     # 训练循环 / 指标计算
├── *.py                          # 各阶段实验与统计分析脚本（根目录平铺）
├── results/                      # 19 个实验原始 CSV（可上传）
└── output/                       # 报告与图表产物（建议不上传，见第 7 节）
```

---

## 2. 环境配置

已在 **Python 3.13.9 + PyTorch 2.13.0 (CPU)** 环境验证通过。

```bash
# 1. 创建并激活虚拟环境
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 单独安装 CPU 版 PyTorch（PyPI 默认源是带 CUDA 的大包，无 GPU 不必安装）
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
```

说明：

- 长程 DTW 掩码使用纯 NumPy 实现，无需 `fastdtw`；
- `main.py` 内置 `KMP_DUPLICATE_LIB_OK`，遇到 OpenMP 冲突无需手动设置环境变量；
- `akshare` 仅在重新抓取数据时需要，仅复现训练时可跳过。

---

## 3. 数据准备

数据集为 24 只 A 股 **2020-01-01 至 2024-01-01** 的日线数据（脚本 `end_date` 为 `2024-01-01`，即数据截至 2023 年底），覆盖医药医疗、地产周期、新能源、白酒消费、科技电子、银行金融六个板块。

输入张量形状为 `(样本数, 20, 24, 7)`，即过去 20 个交易日、24 只股票、7 个特征：Close、Volume、RSI、MACD、BB_Position、ATR、Returns；标签为未来 5 日收益。数据集按 0.7 / 0.15 / 0.15 切分为训练 / 验证 / 测试集。

联网重新生成数据：

```bash
python data/prepare_stock_data.py
```

脚本使用 `stock_zh_a_hist_tx`（腾讯源）抓取行情，输出至 `data/stock_data24/`，包含：

| 文件 | 内容 |
|---|---|
| `train.npz` / `val.npz` / `test.npz` | 划分后的滑动窗口样本与标签 |
| `adj_mx.npz` | 收益率相关性邻接矩阵 |
| `metadata.json` | 股票代码、板块标签、特征列名 |
| `raw.npy` | 对齐后的原始序列，供 DTW 长程掩码使用 |

若无法联网且已持有 `train.npz`，可用 `python data/rebuild_raw.py` 从滑动窗口反推 `raw.npy`。股票池与邻接矩阵构建分别见 `data/stock_pool.py` 和 `data/prepare_stock_data.py`。

---

## 4. 快速开始

所有命令均从**仓库根目录**运行（配置中的相对路径以 `configs/` 为基准解析）。

训练监督基线（阶段三最优配置）：

```bash
python main.py --config configs/stock24_best.yaml --exp-name sup
```

训练自监督版本：

```bash
python main.py --config configs/stock24_best_ssl.yaml --exp-name ssl
```

测试已训练模型：

```bash
python main.py --config configs/stock24_best.yaml --mode test --ckpt <checkpoint路径>
```

临时覆盖任意嵌套配置（可多次指定）：

```bash
python main.py --config configs/stock24_best.yaml --set model.embed_dim=32 --set train.epochs=40
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--config` | YAML 配置路径，默认 `configs/stock.yaml` |
| `--epochs` / `--batch-size` / `--lr` / `--device` | 覆盖训练超参 |
| `--seed` | 随机种子，默认 42 |
| `--mode` | `train` 或 `test` |
| `--ckpt` | 测试模式指定的 checkpoint |
| `--set KEY=VALUE` | 覆盖任意嵌套标量配置 |
| `--exp-name` | 实验名，影响结果记录与输出目录 |
| `--no-record` | 不写入实验记录 |

主要配置用途：

| 配置 | 用途 |
|---|---|
| `stock24_best.yaml` | 监督基线（MAE≈7.31） |
| `stock24_best_ssl.yaml` | 自监督基线 |
| `stock24_cons.yaml` | 加入预测一致性损失 |
| `stock24_ms.yaml` / `stock24_ms_avg.yaml` | 多尺度 stride / avg 下采样 |
| `stock24_best_ind.yaml` | 行业图谱先验（注意 `dataset.name: stock24_ind`，避免缓存命中旧基线） |

---

## 5. 实验复现

各阶段实验脚本位于仓库根目录，按论文阶段分组：

| 阶段 | 脚本 | 作用 |
|---|---|---|
| 前置 | `run_sweep.py` | 四参数超参扫描 |
| 阶段三 | `sector_cv.py` | 板块留一验证 |
| 阶段三 | `compare_sup_ssl.py`、`multi_seed.py` | 监督 / SSL 对比与多种子检验 |
| 阶段三 | `diag_ls.py`、`compare_cons.py` | `l_t` 坍缩诊断与预测一致性改进 |
| 阶段四 | `compare_ms.py`、`diag_crash.py`、`finish_e40s20.py`、`finish_e80fix.py` | 多尺度消融、崩溃诊断与 80 epoch 修复 |
| 阶段四 | `analyze_gate4.py`、`market_regime.py`、`analyze_regime.py` | 门控解谜与市场状态分层 |
| 阶段五 | `ablate_long.py`、`analyze_ablate_long.py` | 去 long 长程掩码因果消融 |
| 阶段五 | `ablate_sector.py`、`analyze_ablate_sector.py` | 行业图谱先验贡献度评估 |
| 阶段五 | `sector_cv_compare.py`、`analyze_sector_cv_cmp.py` | 行业先验条件下的严谨板块留一复跑 |

复现方式：先按第 4 节训练出对应模型，再运行相应实验脚本，结果自动追加到 `results/` 下的 CSV。统计检验脚本（配对 t 检验、符号检验、MAD 离群识别与中位数口径）均为纯 Python 实现，不依赖 SciPy。

---

## 6. 结果文件

`results/` 目录下的 19 个 CSV 是论文图表的数据源，均不含个人路径信息，可随代码发布：

`ablate_long.csv`、`ablate_sector.csv`、`compare_cons.csv`、`compare_ms.csv`、`compare_ms_e40.csv`、`compare_ms_e40s10.csv`、`compare_ms_e40s20.csv`、`compare_ms_e40s20inc.csv`、`compare_ms_e80fix.csv`、`compare_ms_gate4.csv`、`compare_sup_ssl.csv`、`experiments.csv`、`market_regime.csv`、`multi_seed.csv`、`sector_cv.csv`、`sector_cv_cmp_e80_base.csv`、`sector_cv_cmp_e80_ind.csv`、`sector_cv_cmp_smoke_base.csv`、`sector_cv_cmp_smoke_ind.csv`。

论文图表由 `output/.../working/make_report_data.py` 读取上述 CSV 现场计算并生成，表格与图形数值同源、可复现。

---

## 7. 上传 GitHub 前的必改项

1. **6 个分析脚本含硬编码绝对路径**（`D:\keyanshixvn\...\results`），上传前请改为相对路径，例如：
   ```python
   from pathlib import Path
   ROOT = Path(__file__).resolve().parents[1] / "results"
   ```
   涉及文件：`analyze_gate4.py`、`analyze_regime.py`、`analyze_ablate_long.py`、`analyze_ablate_sector.py`、`analyze_sector_cv_cmp.py`、`finish_e80fix.py`。

2. **建议不要上传**：`data/stock_data24/`（约 28 MB，可用脚本重建）、`configs/checkpoints/`、`configs/cache/`、`output/`（含个人路径）、`*_run.log`、3 个含绝对路径的 `summary.txt`，以及 `.backup_*` / `.trash_*` / `.idea/` / `__pycache__/` / `*.bak` / `*.pyc`。

3. 建议添加 `.gitignore`：

```gitignore
__pycache__/
*.py[cod]
*.bak
.idea/
.backup_*/
.trash_*/
configs/checkpoints/
configs/cache/
data/stock_data*/
*_run.log
output/
venv/
```

---

## 8. 许可证与引用

代码采用 MIT 许可证发布（如需更改请在仓库根目录添加 `LICENSE` 文件）。若在项目中使用本代码，请引用对应论文；论文附录 A 给出了代码、数据与可复现性说明。

## 9. 常见问题

- **`--set` 报错**：必须是 `KEY=VALUE` 形式，且 key 为配置中的点号路径，如 `model.embed_dim=32`。
- **DTW 掩码报错找不到 raw**：运行 `python data/rebuild_raw.py`，或重新执行 `prepare_stock_data.py`。
- **akshare 限流**：脚本默认使用腾讯源；若仍失败，可稍后重试或改用缓存数据。
- **Windows 下路径问题**：配置中的相对路径均以 `configs/` 为基准，从仓库根目录运行即可。
