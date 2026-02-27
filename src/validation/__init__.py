"""
验证分析模块 (Validation Module)

该模块提供学术论文所需的各种验证分析方法。

主要类:
- MultipleTestingCorrector: 多重检验校正
- TradingStrategyBacktest: 交易策略回测
- RegressionDiagnostics: 回归诊断
- PlaceboTest: Placebo检验（安慰剂检验）
- InteractionAnalyzer: 交互效应分析

主要函数:
- generate_table1: 生成描述性统计表
- calculate_vif: VIF多重共线性检验

作者: SuZX
"""

from .multiple_testing import MultipleTestingCorrector
from .economic_significance import TradingStrategyBacktest
from .diagnostics import RegressionDiagnostics
from .table_generator import generate_table1, calculate_vif, check_feature_collinearity
from .placebo import PlaceboTest, InteractionAnalyzer

__all__ = [
    "MultipleTestingCorrector",
    "TradingStrategyBacktest",
    "RegressionDiagnostics",
    "PlaceboTest",
    "InteractionAnalyzer",
    "generate_table1",
    "calculate_vif",
    "check_feature_collinearity"
]
