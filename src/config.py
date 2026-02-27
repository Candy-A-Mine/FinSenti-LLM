"""
配置模块 (Configuration Module)

该模块定义了系统的全局配置参数，包括：
- 股票池配置
- 文件路径配置
- 模型参数配置
- 可视化配置

作者: SuZX
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List


# =============================================================================
# 路径配置
# =============================================================================

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# 数据目录
DATA_DIR = PROJECT_ROOT / "dataset"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# 输出目录
OUTPUT_DIR = PROJECT_ROOT / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORTS_DIR = OUTPUT_DIR / "reports"

# 兼容旧变量名
DATASET_DIR = DATA_DIR


# =============================================================================
# 股票池配置
# =============================================================================

@dataclass
class StockInfo:
    """
    股票信息数据类

    用于存储单只股票的基本信息，包括代码、名称、所属行业等。

    Attributes:
        code (str): 股票代码，如 "600519"
        name (str): 股票名称，如 "贵州茅台"
        industry (str): 所属行业，如 "白酒"
        keywords (List[str]): 用于新闻匹配的关键词列表

    Example:
        >>> stock = StockInfo("600519", "贵州茅台", "白酒", ["茅台", "贵州茅台"])
        >>> print(stock.name)
        贵州茅台
    """
    code: str
    name: str
    industry: str
    keywords: List[str] = field(default_factory=list)


# 股票池定义 - 美股 (4只不同行业股票)
STOCK_POOL: Dict[str, StockInfo] = {
    "NVDA": StockInfo(
        code="NVDA",
        name="NVIDIA Corporation",
        industry="Semiconductors",
        keywords=["NVIDIA", "Nvidia", "nvda", "GPU", "AI chip"]
    ),
    "AAPL": StockInfo(
        code="AAPL",
        name="Apple Inc.",
        industry="Technology",
        keywords=["Apple", "iPhone", "iPad", "Mac", "AAPL"]
    ),
    "WFC": StockInfo(
        code="WFC",
        name="Wells Fargo & Company",
        industry="Financial Services",
        keywords=["Wells Fargo", "WFC", "bank", "banking", "Wells"]
    ),
    "XOM": StockInfo(
        code="XOM",
        name="Exxon Mobil Corporation",
        industry="Energy",
        keywords=["Exxon", "ExxonMobil", "XOM", "oil", "energy"]
    ),
}

# 默认分析的股票列表
DEFAULT_STOCKS = ["NVDA", "AAPL", "WFC", "XOM"]

# 美股数据目录
US_STOCK_DATA_DIR = RAW_DATA_DIR / "us_stock"


# =============================================================================
# 数据采集配置
# =============================================================================

@dataclass
class FetchConfig:
    """
    数据采集配置类

    定义数据采集相关的参数设置。

    Attributes:
        days (int): 采集的历史天数，默认90天
        news_per_stock (int): 每只股票采集的新闻数量
        retry_times (int): 网络请求重试次数
        retry_delay (float): 重试间隔时间（秒）
    """
    days: int = 90
    news_per_stock: int = 10
    retry_times: int = 3
    retry_delay: float = 2.0


# =============================================================================
# 技术因子配置
# =============================================================================

@dataclass
class FactorConfig:
    """
    技术因子配置类

    定义技术指标计算的参数设置。

    Attributes:
        ma_windows (List[int]): 移动平均窗口期列表
        rsi_period (int): RSI计算周期
        macd_fast (int): MACD快线周期
        macd_slow (int): MACD慢线周期
        macd_signal (int): MACD信号线周期
        bb_period (int): 布林带计算周期
        bb_std (float): 布林带标准差倍数
        volatility_window (int): 波动率计算窗口
    """
    ma_windows: List[int] = field(default_factory=lambda: [5, 10, 20])
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    volatility_window: int = 20


# =============================================================================
# 情感分析配置
# =============================================================================

@dataclass
class SentimentConfig:
    """
    情感分析配置类

    定义LLM情感分析的参数设置。

    Attributes:
        model_name (str): Ollama模型名称
        api_url (str): Ollama API地址
        timeout (int): 请求超时时间（秒）
        temperature (float): 生成温度参数
    """
    model_name: str = "llama3.1:8b"
    api_url: str = "http://localhost:11434/api/generate"
    timeout: int = 60
    temperature: float = 0.1


# =============================================================================
# 机器学习配置
# =============================================================================

@dataclass
class MLConfig:
    """
    机器学习配置类

    定义机器学习模型的参数设置。

    Attributes:
        test_size (float): 测试集比例
        random_state (int): 随机种子
        cv_folds (int): 交叉验证折数
        rf_n_estimators (int): 随机森林树数量
        rf_max_depth (int): 随机森林最大深度
        gb_n_estimators (int): 梯度提升树数量
        gb_max_depth (int): 梯度提升最大深度
    """
    test_size: float = 0.3
    random_state: int = 42
    cv_folds: int = 5
    rf_n_estimators: int = 100
    rf_max_depth: int = 5
    gb_n_estimators: int = 100
    gb_max_depth: int = 3


# =============================================================================
# 可视化配置
# =============================================================================

@dataclass
class VisualizationConfig:
    """
    可视化配置类

    定义图表绑制的参数设置。
    配置已与 journal_style 模块统一，使用 serif 字体匹配 LaTeX 正文。

    Attributes:
        font_family (str): 字体系列 (serif for LaTeX compatibility)
        dpi (int): 图像分辨率 (300 for publication)
        figsize (tuple): 默认图表尺寸
        color_positive (str): 正面情感颜色
        color_negative (str): 负面情感颜色
        color_neutral (str): 中性情感颜色
        language (str): 图表语言 ('en' 英文 for journals)
        journal_mode (bool): 期刊模式（高DPI、英文、专业配色）
    """
    font_family: str = "serif"  # 使用 serif 字体匹配 LaTeX
    dpi: int = 300  # 期刊标准: 300 DPI
    figsize: tuple = (7.0, 5.25)  # 双栏宽度，标准纵横比
    color_positive: str = "#009988"   # Teal (colorblind-friendly)
    color_negative: str = "#CC3311"   # Red (colorblind-friendly)
    color_neutral: str = "#BBBBBB"    # Grey
    language: str = "en"  # 期刊默认英文
    journal_mode: bool = True  # 期刊模式

    # 期刊级字体设置 (由 rcParams 控制，此处保留兼容性)
    title_fontsize: int = 11
    label_fontsize: int = 10
    tick_fontsize: int = 9
    legend_fontsize: int = 8


# =============================================================================
# 验证分析配置
# =============================================================================

@dataclass
class ValidationConfig:
    """
    验证分析配置类

    定义学术验证分析的参数设置。

    Attributes:
        enable_multiple_testing: 是否启用多重检验校正
        enable_time_series_split: 是否使用时间序列分割（必须True）
        enable_reverse_granger: 是否执行反向Granger检验
        enable_trading_strategy: 是否执行交易策略回测
        enable_vif_check: 是否执行VIF多重共线性检验
        enable_regression_diagnostics: 是否执行回归诊断
        enable_table1: 是否生成描述性统计表
        multiple_testing_method: 多重检验校正方法
        vif_threshold: VIF阈值
        trading_threshold_high: 做多阈值
        trading_threshold_low: 做空阈值
    """
    # 必须启用的验证
    enable_multiple_testing: bool = True        # 多重检验校正（必须）
    enable_time_series_split: bool = True       # 时间序列分割（必须）
    enable_table1: bool = True                 # 描述性统计表（必须）

    # 强烈建议启用的验证
    enable_reverse_granger: bool = True         # 反向Granger检验
    enable_trading_strategy: bool = True        # 交易策略回测
    enable_vif_check: bool = True              # VIF检验

    # 可选验证
    enable_regression_diagnostics: bool = True  # 回归诊断
    enable_event_window_plot: bool = True      # 事件窗口图

    # 参数设置
    multiple_testing_method: str = 'fdr_bh'    # FDR校正（推荐）
    vif_threshold: float = 10.0                # VIF阈值
    trading_threshold_high: float = 0.15       # 做多阈值 (与新中性区间对齐)
    trading_threshold_low: float = -0.15       # 做空阈值 (与新中性区间对齐)


# =============================================================================
# 全局配置实例
# =============================================================================

# 创建默认配置实例
FETCH_CONFIG = FetchConfig()
FACTOR_CONFIG = FactorConfig()
SENTIMENT_CONFIG = SentimentConfig()
ML_CONFIG = MLConfig()
VIS_CONFIG = VisualizationConfig()
VALIDATION_CONFIG = ValidationConfig()
