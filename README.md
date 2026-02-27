# FinSenti-LLM

> 基于本地大模型的金融新闻情感分析与股票收益关系研究

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black.svg)](https://ollama.ai)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

利用本地部署的 LLM（Ollama + llama3.1:8b）对 **29,140 条** 美股金融新闻进行情感评分，结合 **16 种统计分析方法** 和 **7 个机器学习模型**，系统研究新闻情感与股票日收益率的关系。内置 FDR 多重检验校正、Placebo 安慰剂检验、Bootstrap 稳健性检验等学术级验证手段。

---

## 核心发现

基于 NVDA / AAPL / WFC / XOM 四只跨行业股票、4 年数据的实证分析：

| 发现 | 结论 |
|------|------|
| 情感-收益相关性 | 整体 r = 0.028 (p = 0.073)，边际显著 |
| 最优滞后效应 | T+2 最强 (r = 0.031, p = 0.047) |
| 面板回归 | FE 模型 β = 0.0019 (t = 3.56, p < 0.001) |
| 多重检验校正 | 原始 5/37 显著 → FDR 校正后 2/37 |
| Granger 因果 | **反向因果（收益→情感）更显著**，存在内生性 |
| 最佳 ML 模型 | SVM 51.75% vs 基线 50.83%，提升有限 |

**结论**：新闻情感与股票收益存在微弱正相关，但市场高效性较强，情感信号的增量预测价值有限。

### 关键图表

<p align="center">
  <img src="output/figures/01_correlation_scatter.png" width="420"/>
  <img src="output/figures/05_lag_effects.png" width="420"/>
</p>
<p align="center">
  <em>左：情感-收益散点图 &nbsp;|&nbsp; 右：滞后效应分析</em>
</p>

<p align="center">
  <img src="output/figures/14_granger_causality.png" width="420"/>
  <img src="output/figures/22_placebo_distribution.png" width="420"/>
</p>
<p align="center">
  <em>左：Granger 因果检验 &nbsp;|&nbsp; 右：Placebo 安慰剂检验</em>
</p>

<p align="center">
  <img src="output/figures/07_model_comparison.png" width="420"/>
  <img src="output/figures/19_shap_analysis.png" width="420"/>
</p>
<p align="center">
  <em>左：多模型预测对比 &nbsp;|&nbsp; 右：SHAP 特征贡献</em>
</p>

实验共生成 27 张分析图表，完整列表见 [`output/figures/`](output/figures/)。

---

## 项目特色

- **全本地 LLM**：Ollama + llama3.1:8b，无 API 费用，支持 GPU 加速
  - 双版本：v1 快速（8 线程，~4h）/ v2 高精度（~15.5h，准确率 +15-20%）
- **16 种统计分析**：从基础相关性到面板回归、分位数回归、事件研究法
- **学术级验证**：FDR 多重检验校正、Placebo 检验（1000 次置换）、Bootstrap（1000 次重抽样）、Granger 双向因果
- **7 个 ML 模型**：LR / RF / GB / XGBoost / LightGBM / SVM + 3 个基线，含 SHAP 解释和消融实验
- **完整数据管道**：数据采集 → 情感分析 → 特征工程（44 个特征）→ 统计分析 → ML 预测 → 可视化

---

## 快速开始

### 环境要求

- Python >= 3.11、[Poetry](https://python-poetry.org/)、[Ollama](https://ollama.ai)

### 安装

```bash
git clone https://github.com/Candy-A-Mine/FinSenti-LLM.git
cd FinSenti-LLM
poetry install

# 启动 Ollama 并下载模型
ollama serve
ollama pull llama3.1:8b
```

### 运行模式

```bash
# 完整流程（数据采集 → 情感分析 → 统计 → ML → 可视化）
poetry run python main.py --mode full

# 跳过数据采集（已有原始数据时）
poetry run python main.py --mode skip-collect

# 仅统计分析 + 可视化（推荐日常使用，~5 分钟）
poetry run python main.py --mode analysis

# 仅机器学习预测
poetry run python main.py --mode predict

# 指定股票
poetry run python main.py --mode analysis --stocks NVDA,AAPL
```

> **注意**：原始数据集来自 [FNSPID](https://github.com/Zdong104/FNSPID_Financial_News_Dataset)（~162 MB），未包含在仓库中。首次运行 `--mode full` 或 `--mode download` 会自动从 HuggingFace 下载。

---

## 研究样本

| 股票 | 公司 | 行业 | 新闻数 | 平均情感 |
|------|------|------|--------|----------|
| NVDA | NVIDIA | 半导体 | 9,025 | +0.208 |
| AAPL | Apple | 科技 | 9,338 | +0.097 |
| WFC | Wells Fargo | 金融 | 4,075 | +0.096 |
| XOM | Exxon Mobil | 能源 | 6,702 | +0.092 |

- 时间跨度：约 4 年（每只股票 1,005 个交易日）
- 情感评分范围：[-1, 1]（7 个等级，从极度利空到极度利好）

---

## 分析方法一览

### 统计分析（16 种）

| 类别 | 方法 |
|------|------|
| 基础 | Pearson/Spearman 相关、事件研究法（CAR）、滞后效应（T+1~T+5） |
| 因果 | Granger 双向因果检验 |
| 高级回归 | 面板回归（FE + Fama-MacBeth）、分位数回归（Q10/Q50/Q90） |
| 稳健性 | Bootstrap（1000 次）、替代变量检验、子样本分析（牛熊市） |
| 验证 | FDR 多重检验校正、Placebo 安慰剂检验（1000 次置换） |
| 扩展 | 情感聚类（K-means）、异质性分析、新闻量效应、情感变化效应、长期效应 |

### 机器学习（7 + 3 基线）

| 模型 | 测试准确率 | 备注 |
|------|-----------|------|
| SVM (RBF) | 51.75% | 最佳模型 |
| Random Forest | 51.50% | |
| Gradient Boosting | 51.25% | |
| XGBoost | 51.00% | |
| Logistic Regression | 50.92% | 基准 |
| Random（随机预测） | 50.83% | 基线 |

> ML 预测能力有限，侧面验证了市场效率假说。

---

## 系统架构

```
FinSenti-LLM/
├── main.py                          # 主程序入口（流程编排）
├── src/
│   ├── config.py                    # 全局配置
│   ├── data/                        # 数据采集（HuggingFace 下载器）
│   ├── feature/                     # 特征工程（13 技术因子 + 10 情感衍生）
│   ├── sentiment/                   # LLM 情感分析（v1 快速 / v2 高精度）
│   ├── analysis/                    # 统计分析（16 个分析器）
│   ├── ml/                          # 机器学习（7 模型 + SHAP + 消融）
│   ├── visualization/               # 可视化（27 张图表）
│   ├── validation/                  # 学术验证（FDR / Placebo / 诊断）
│   └── utils/                       # 抽象基类
├── output/
│   └── figures/                     # 分析图表（27 张 PNG）
└── dataset/                         # 数据目录（.gitignore 排除）
```

---

## 技术栈

| 类别 | 技术 |
|------|------|
| LLM | Ollama + llama3.1:8b |
| 数据 | Pandas, HuggingFace Datasets |
| 统计 | statsmodels, linearmodels, SciPy |
| ML | scikit-learn, XGBoost, LightGBM, SHAP |
| 可视化 | Matplotlib, Seaborn |
| 包管理 | Poetry |

---

## 引用

```bibtex
@software{finsenti_llm,
  title = {FinSenti-LLM: Local LLM-Based Financial News Sentiment Analysis},
  author = {SuZX},
  year = {2025},
  url = {https://github.com/Candy-A-Mine/FinSenti-LLM}
}
```

**数据来源**：[FNSPID Financial News Dataset](https://github.com/Zdong104/FNSPID_Financial_News_Dataset)

---

## License

MIT License — 详见 [LICENSE](LICENSE) 文件
