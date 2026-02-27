#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
金融文本情感分析研究系统 - 主程序 (多股票版)

本系统用于研究新闻情感与股票收益的关系，包括：
1. 数据加载：加载多只股票行情和新闻数据 (FNSPID数据集)
2. 情感分析：使用LLM分析新闻情感
3. 特征工程：计算技术因子和情感因子
4. 统计分析：相关性、事件研究、滞后效应、面板回归
5. 机器学习：收益预测和消融实验
6. 可视化：生成图表和报告

数据来源: FNSPID (https://github.com/Zdong104/FNSPID_Financial_News_Dataset)

作者: SuZX

使用方法:
    poetry run python main.py --mode full     # 运行完整流程
    poetry run python main.py --mode analysis # 仅运行分析
    poetry run python main.py --mode predict  # 仅运行预测
    poetry run python main.py --stocks NVDA,AAPL,WFC,XOM  # 指定股票
"""

import os
import sys
import argparse
from datetime import datetime
from typing import Dict, Any, Optional, List

import pandas as pd
import numpy as np

# =============================================================================
# 导入项目模块
# =============================================================================

# 配置模块
from src.config import (
    STOCK_POOL, FETCH_CONFIG, FACTOR_CONFIG,
    SENTIMENT_CONFIG, ML_CONFIG, VIS_CONFIG, VALIDATION_CONFIG,
    DATA_DIR, OUTPUT_DIR, DEFAULT_STOCKS
)

# 数据加载模块
from src.data import USStockLoader, USNewsLoader, DataCollectorFactory
from src.data.us_stock_loader import FNSPIDDownloader

# 特征工程模块
from src.feature import FactorCalculator

# 情感分析模块
from src.sentiment import SentimentAnalyzer
from src.sentiment.analyzer_v2 import SentimentAnalyzerV2

# 统计分析模块
from src.analysis import (
    CorrelationAnalyzer,
    EventStudyAnalyzer,
    LagEffectAnalyzer,
    GrangerCausalityAnalyzer,
    RollingWindowAnalyzer,
    QuantileRegressionAnalyzer,
    BootstrapAnalyzer,
    CaseStudyAnalyzer,
    SentimentClusterAnalyzer,
    HeterogeneityAnalyzer,
    NewsVolumeEffectAnalyzer,
    SentimentDeltaAnalyzer,
    LongTermEffectAnalyzer
)
from src.analysis.advanced import PanelRegressionAnalyzer, SubsampleAnalyzer
from src.analysis.news_volume import plot_news_volume_effect

# 机器学习模块
from src.ml import ReturnPredictor, AblationStudy, BaselinePredictor

# 可视化模块
from src.visualization import FinanceVisualizer, ReportGenerator

# 验证模块
from src.validation.diagnostics import RegressionDiagnostics
from src.validation.economic_significance import TradingStrategyBacktest
from src.validation.robustness import RobustnessAnalyzer
from src.validation.table_generator import (
    generate_table1,
    generate_correlation_table,
    generate_regression_table,
    generate_robustness_table,
    generate_heterogeneity_table,
    generate_extended_robustness_table
)

# 工具模块
from src.utils.base import setup_logger


class FinancialAnalysisPipeline:
    """
    金融分析流水线 (多股票版)

    整合所有分析模块，提供端到端的分析能力。
    支持多股票批量分析和面板数据回归。

    Attributes:
        logger: 日志记录器
        stocks: 分析的股票列表
        stock_data: 股票数据 (所有股票合并)
        news_data: 新闻数据 (所有股票合并)
        merged_data: 合并后的数据
        analysis_results: 分析结果字典

    Example:
        >>> pipeline = FinancialAnalysisPipeline(stocks=["NVDA", "AAPL"])
        >>> pipeline.run_full_pipeline()
    """

    def __init__(self, stocks: List[str] = None, analyzer_version: str = "v1"):
        """
        初始化分析流水线

        Args:
            stocks: 要分析的股票列表，默认使用DEFAULT_STOCKS
            analyzer_version: 情感分析器版本，"v1"(原版,快速) 或 "v2"(高精度,慢)
        """
        self.logger = setup_logger("Pipeline")
        self.stocks = stocks or ["NVDA"]  # 默认只分析NVDA
        self.analyzer_version = analyzer_version

        # 数据容器
        self.stock_data: Optional[pd.DataFrame] = None
        self.news_data: Optional[pd.DataFrame] = None
        self.merged_data: Optional[pd.DataFrame] = None

        # 单股票数据缓存 (用于逐个处理)
        self.stock_data_dict: Dict[str, pd.DataFrame] = {}
        self.news_data_dict: Dict[str, pd.DataFrame] = {}
        self.sentiment_data_dict: Dict[str, pd.DataFrame] = {}

        # 结果容器
        self.analysis_results: Dict[str, Any] = {}

        # 初始化期刊级绘图样式
        self._init_journal_style()

        # 初始化组件
        self.visualizer = FinanceVisualizer()
        self.report_generator = ReportGenerator()

        self.logger.info(f"初始化流水线，目标股票: {self.stocks}")

    def _init_journal_style(self) -> None:
        """初始化期刊级绘图样式 (使用 journal_style 模块)"""
        from src.utils.journal_style import apply_journal_style
        apply_journal_style(style='default', verbose=False)

    def _print_banner(self) -> None:
        """打印启动横幅"""
        stocks_str = ", ".join(self.stocks)
        banner = f"""
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║         金融文本情感分析研究系统 v3.0 (多股票版)                 ║
║         Financial Text Sentiment Analysis System                 ║
║                                                                  ║
║         目标股票: {stocks_str:<44}║
║         数据来源: FNSPID Dataset                                 ║
║                                                                  ║
║         作者: SuZX                                             ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
        """
        print(banner)

    # =========================================================================
    # 数据加载阶段
    # =========================================================================

    def download_data(self, start_date: str = "2020-01-01", end_date: str = "2023-12-31") -> None:
        """
        下载缺失的股票数据

        Args:
            start_date: 开始日期
            end_date: 结束日期
        """
        downloader = FNSPIDDownloader()
        downloader.download_stock_data(self.stocks, start_date, end_date)

    def collect_data(self, start_date: str = "2020-01-01", end_date: str = "2023-12-31") -> None:
        """
        加载所有目标股票的数据

        Args:
            start_date: 开始日期
            end_date: 结束日期
        """
        self.logger.info("=" * 60)
        self.logger.info(f"阶段1: 数据加载 ({len(self.stocks)} 只股票)")
        self.logger.info("=" * 60)

        all_stock_data = []
        all_news_data = []

        for symbol in self.stocks:
            self.logger.info(f"加载 {symbol} 数据...")

            try:
                # 加载股票数据
                stock_loader = USStockLoader(symbol)
                stock_df = stock_loader.collect(start_date=start_date, end_date=end_date)
                self.stock_data_dict[symbol] = stock_df
                all_stock_data.append(stock_df)
                self.logger.info(f"  股票数据: {len(stock_df)} 条")

                # 加载新闻数据
                news_loader = USNewsLoader(symbol)
                news_df = news_loader.collect(start_date=start_date, end_date=end_date)
                self.news_data_dict[symbol] = news_df
                all_news_data.append(news_df)
                self.logger.info(f"  新闻数据: {len(news_df)} 条")

            except FileNotFoundError as e:
                self.logger.warning(f"  {symbol} 数据文件不存在: {e}")
                continue

        # 合并所有股票数据
        if all_stock_data:
            self.stock_data = pd.concat(all_stock_data, ignore_index=True)
        if all_news_data:
            self.news_data = pd.concat(all_news_data, ignore_index=True)

        self.logger.info(f"总计股票数据: {len(self.stock_data) if self.stock_data is not None else 0} 条")
        self.logger.info(f"总计新闻数据: {len(self.news_data) if self.news_data is not None else 0} 条")

    def load_data(self, start_date: str = "2020-01-01", end_date: str = "2023-12-31") -> None:
        """加载数据的别名方法"""
        self.collect_data(start_date, end_date)

    # =========================================================================
    # 特征工程阶段
    # =========================================================================

    def calculate_features(self) -> None:
        """
        计算技术因子

        使用FactorCalculator计算各类技术指标。
        """
        self.logger.info("=" * 60)
        self.logger.info("阶段2: 特征工程")
        self.logger.info("=" * 60)

        if self.stock_data is None:
            self.logger.error("股票数据未加载")
            return

        calculator = FactorCalculator()
        self.stock_data = calculator.process(self.stock_data)
        calculator.save(DATA_DIR / "processed" / "stock_factors.csv")

        self.logger.info(f"计算完成，特征数: {len(calculator.get_factor_names())}")

    # =========================================================================
    # 情感分析阶段
    # =========================================================================

    def analyze_sentiment(self) -> None:
        """
        分析新闻情感

        使用SentimentAnalyzer分析新闻文本的情感倾向。
        按股票分组分析，每只股票使用针对性的prompt。
        根据 analyzer_version 选择 v1(原版) 或 v2(高精度) 版本。
        """
        self.logger.info("=" * 60)
        self.logger.info("阶段3: 情感分析")
        self.logger.info(f"分析器版本: {self.analyzer_version}")
        self.logger.info("=" * 60)

        if self.news_data is None:
            self.logger.error("新闻数据未加载")
            return

        # 按股票分组进行情感分析
        all_analyzed = []
        for symbol in self.stocks:
            stock_news = self.news_data[self.news_data["code"] == symbol].copy()

            if len(stock_news) == 0:
                self.logger.warning(f"{symbol}: 无新闻数据")
                continue

            self.logger.info(f"{symbol}: 分析 {len(stock_news)} 条新闻...")

            if self.analyzer_version == "v2":
                # 获取股票信息，传入正确的股票和行业信息
                stock_info = STOCK_POOL.get(symbol)
                analyzer = SentimentAnalyzerV2(
                    symbol=symbol,
                    company_name=stock_info.name if stock_info else symbol,
                    industry=stock_info.industry if stock_info else "Technology"
                )
            else:
                analyzer = SentimentAnalyzer(stock_code=symbol)

            analyzed = analyzer.process(stock_news)
            all_analyzed.append(analyzed)

        # 合并所有分析结果
        if all_analyzed:
            self.news_data = pd.concat(all_analyzed, ignore_index=True)
            # 保存到文件
            self.news_data.to_csv(DATA_DIR / "processed" / "news_sentiment.csv", index=False)
            self.logger.info(f"情感分析完成，共 {len(self.news_data)} 条")

    def load_sentiment(self) -> None:
        """加载已有情感分析结果"""
        sentiment_path = DATA_DIR / "processed" / "news_sentiment.csv"

        if sentiment_path.exists():
            self.news_data = pd.read_csv(sentiment_path)
            # 使用 format='mixed' 处理混合日期格式
            self.news_data["date"] = pd.to_datetime(self.news_data["date"], format='mixed')
            self.logger.info(f"加载情感数据: {len(self.news_data)} 条")

    # =========================================================================
    # 数据合并阶段
    # =========================================================================

    def merge_data(self) -> None:
        """
        合并股票数据和新闻数据

        按日期和股票代码合并，生成分析用数据集。
        增加情感衍生特征：极端度、动量、趋势等。
        """
        self.logger.info("=" * 60)
        self.logger.info("阶段4: 数据合并")
        self.logger.info("=" * 60)

        if self.stock_data is None or self.news_data is None:
            self.logger.error("数据未加载")
            return

        # 聚合新闻情感（每日每股票）- 增加更多聚合指标
        daily_sentiment = self.news_data.groupby(
            ["code", "date"]
        ).agg({
            "sentiment_score": ["mean", "std", "min", "max", "count"],
            "title": "count"
        })
        daily_sentiment.columns = [
            "sentiment_mean", "sentiment_std", "sentiment_min",
            "sentiment_max", "sentiment_count", "news_count"
        ]
        daily_sentiment = daily_sentiment.reset_index()

        # 计算正面/负面新闻比例
        positive_news = self.news_data[self.news_data["sentiment_score"] > 0.1].groupby(
            ["code", "date"]
        ).size().reset_index(name="positive_count")

        negative_news = self.news_data[self.news_data["sentiment_score"] < -0.1].groupby(
            ["code", "date"]
        ).size().reset_index(name="negative_count")

        # 合并正负面计数
        daily_sentiment = daily_sentiment.merge(positive_news, on=["code", "date"], how="left")
        daily_sentiment = daily_sentiment.merge(negative_news, on=["code", "date"], how="left")
        daily_sentiment["positive_count"] = daily_sentiment["positive_count"].fillna(0)
        daily_sentiment["negative_count"] = daily_sentiment["negative_count"].fillna(0)

        # 合并主数据
        self.merged_data = pd.merge(
            self.stock_data,
            daily_sentiment,
            on=["code", "date"],
            how="left"
        )

        # ========== 改进：添加 has_news 标志，区分"无新闻"和"中性情感" ==========
        self.merged_data["has_news"] = self.merged_data["news_count"].notna()

        # 填充缺失值：使用更合理的策略
        # 1. 新闻计数类：无新闻时填充0
        self.merged_data["news_count"] = self.merged_data["news_count"].fillna(0)
        self.merged_data["positive_count"] = self.merged_data["positive_count"].fillna(0)
        self.merged_data["negative_count"] = self.merged_data["negative_count"].fillna(0)

        # 2. 情感指标：无新闻时使用前向填充（forward fill），避免引入0值偏差
        #    如果仍有缺失（如序列开头），再用0填充
        self.merged_data["sentiment_mean"] = self.merged_data.groupby("code")["sentiment_mean"].ffill().fillna(0)
        self.merged_data["sentiment_std"] = self.merged_data.groupby("code")["sentiment_std"].ffill().fillna(0)
        self.merged_data["sentiment_min"] = self.merged_data.groupby("code")["sentiment_min"].ffill().fillna(0)
        self.merged_data["sentiment_max"] = self.merged_data.groupby("code")["sentiment_max"].ffill().fillna(0)

        self.logger.info(f"无新闻日期数: {(~self.merged_data['has_news']).sum()} / {len(self.merged_data)} ({(~self.merged_data['has_news']).sum()/len(self.merged_data)*100:.1f}%)")

        # 兼容旧代码：sentiment_score = sentiment_mean
        self.merged_data["sentiment_score"] = self.merged_data["sentiment_mean"]

        # ========== 新增情感衍生特征 ==========

        # 1. 情感极端度（绝对值）
        self.merged_data["sentiment_extreme"] = self.merged_data["sentiment_mean"].abs()

        # 2. 情感范围（当日最大-最小）
        self.merged_data["sentiment_range"] = (
            self.merged_data["sentiment_max"] - self.merged_data["sentiment_min"]
        )

        # 3. 正面新闻比例（改进：无新闻时使用NaN，后续前向填充）
        self.merged_data["positive_ratio"] = np.where(
            self.merged_data["news_count"] > 0,
            self.merged_data["positive_count"] / self.merged_data["news_count"],
            np.nan  # 无新闻时为NaN，避免引入0.5偏差
        )

        # 4. 负面新闻比例（改进：无新闻时使用NaN）
        self.merged_data["negative_ratio"] = np.where(
            self.merged_data["news_count"] > 0,
            self.merged_data["negative_count"] / self.merged_data["news_count"],
            np.nan
        )

        # 对比例特征使用前向填充
        self.merged_data["positive_ratio"] = self.merged_data.groupby("code")["positive_ratio"].ffill().fillna(0.5)
        self.merged_data["negative_ratio"] = self.merged_data.groupby("code")["negative_ratio"].ffill().fillna(0.5)

        # 5. 净情感比例（正面-负面）
        self.merged_data["net_sentiment_ratio"] = (
            self.merged_data["positive_ratio"] - self.merged_data["negative_ratio"]
        )

        # 排序后计算时序特征
        self.merged_data = self.merged_data.sort_values(["code", "date"])

        # 6. 情感动量（今日-昨日）
        self.merged_data["sentiment_momentum"] = self.merged_data.groupby("code")[
            "sentiment_mean"
        ].diff()
        self.merged_data["sentiment_momentum"] = self.merged_data["sentiment_momentum"].fillna(0)

        # 7. 情感趋势（3日移动平均）
        self.merged_data["sentiment_ma3"] = self.merged_data.groupby("code")[
            "sentiment_mean"
        ].transform(lambda x: x.rolling(window=3, min_periods=1).mean())

        # 8. 情感趋势（5日移动平均）
        self.merged_data["sentiment_ma5"] = self.merged_data.groupby("code")[
            "sentiment_mean"
        ].transform(lambda x: x.rolling(window=5, min_periods=1).mean())

        # 9. 情感波动（5日滚动标准差）
        self.merged_data["sentiment_volatility"] = self.merged_data.groupby("code")[
            "sentiment_mean"
        ].transform(lambda x: x.rolling(window=5, min_periods=1).std())
        self.merged_data["sentiment_volatility"] = self.merged_data["sentiment_volatility"].fillna(0)

        # 10. 新闻量变化率
        self.merged_data["news_count_change"] = self.merged_data.groupby("code")[
            "news_count"
        ].pct_change()
        self.merged_data["news_count_change"] = self.merged_data["news_count_change"].fillna(0)
        self.merged_data["news_count_change"] = self.merged_data["news_count_change"].replace(
            [np.inf, -np.inf], 0
        )

        # 计算T+1收益
        self.merged_data["return_t1"] = self.merged_data.groupby("code")["return"].shift(-1)

        # 创建目标变量（涨跌方向）
        self.merged_data["target"] = (self.merged_data["return_t1"] > 0).astype(int)

        # 保存
        self.merged_data.to_csv(DATA_DIR / "processed" / "merged_data.csv", index=False)

        self.logger.info(f"合并完成: {len(self.merged_data)} 条记录")
        self.logger.info(f"情感特征数: 10 个衍生特征")

    def load_merged_data(self) -> None:
        """加载已合并的数据"""
        merged_path = DATA_DIR / "processed" / "merged_data.csv"

        if merged_path.exists():
            self.merged_data = pd.read_csv(merged_path)
            self.merged_data["date"] = pd.to_datetime(self.merged_data["date"])
            self.logger.info(f"加载合并数据: {len(self.merged_data)} 条")

    def filter_high_vif_features(self, feature_cols: List[str], threshold: float = 10.0) -> List[str]:
        """
        过滤高VIF特征（改进：自动移除多重共线性严重的特征）

        Args:
            feature_cols: 待检查的特征列表
            threshold: VIF阈值，默认10.0

        Returns:
            过滤后的特征列表
        """
        from statsmodels.stats.outliers_influence import variance_inflation_factor

        # 准备数据（移除缺失值）
        data = self.merged_data[feature_cols].dropna()

        if len(data) < 100:
            self.logger.warning("样本不足，跳过VIF筛选")
            return feature_cols

        # 计算VIF
        vif_data = pd.DataFrame()
        vif_data["feature"] = feature_cols
        vif_data["VIF"] = [
            variance_inflation_factor(data.values, i)
            for i in range(len(feature_cols))
        ]

        # 识别高VIF特征
        high_vif = vif_data[vif_data["VIF"] > threshold].sort_values("VIF", ascending=False)

        if len(high_vif) > 0:
            self.logger.warning(f"发现 {len(high_vif)} 个高VIF特征 (VIF > {threshold}):")
            for _, row in high_vif.iterrows():
                self.logger.warning(f"  - {row['feature']}: VIF={row['VIF']:.2f}")

            # 迭代移除VIF最高的特征，直到所有VIF < threshold
            remaining_features = feature_cols.copy()
            max_iterations = len(feature_cols)
            iteration = 0

            while iteration < max_iterations:
                data_iter = self.merged_data[remaining_features].dropna()
                vif_iter = pd.DataFrame()
                vif_iter["feature"] = remaining_features
                vif_iter["VIF"] = [
                    variance_inflation_factor(data_iter.values, i)
                    for i in range(len(remaining_features))
                ]

                # 找到最大VIF
                max_vif_row = vif_iter.loc[vif_iter["VIF"].idxmax()]

                if max_vif_row["VIF"] > threshold:
                    removed_feature = max_vif_row["feature"]
                    self.logger.info(f"移除高VIF特征: {removed_feature} (VIF={max_vif_row['VIF']:.2f})")
                    remaining_features.remove(removed_feature)
                    iteration += 1
                else:
                    break

            self.logger.info(f"VIF筛选完成: {len(feature_cols)} → {len(remaining_features)} 个特征")
            return remaining_features
        else:
            self.logger.info(f"✓ 所有特征VIF < {threshold}，无需筛选")
            return feature_cols

    # =========================================================================
    # 统计分析阶段
    # =========================================================================

    def run_statistical_analysis(self) -> None:
        """
        运行统计分析

        包括相关性分析、事件研究、滞后效应分析。
        """
        self.logger.info("=" * 60)
        self.logger.info("阶段5: 统计分析")
        self.logger.info("=" * 60)

        if self.merged_data is None:
            self.logger.error("合并数据未加载")
            return

        # 相关性分析
        correlation_analyzer = CorrelationAnalyzer()
        self.analysis_results["correlation"] = correlation_analyzer.analyze(self.merged_data)

        # 事件研究（降低阈值以捕获更多事件）
        event_analyzer = EventStudyAnalyzer(
            positive_threshold=0.25,  # 原为0.5
            negative_threshold=-0.25  # 原为-0.5
        )
        self.analysis_results["event"] = event_analyzer.analyze(self.merged_data)

        # 滞后效应
        lag_analyzer = LagEffectAnalyzer()
        self.analysis_results["lag"] = lag_analyzer.analyze(self.merged_data)

    def run_advanced_analysis(self) -> None:
        """
        运行高级统计分析

        包括Granger因果、滚动窗口、分位数回归、Bootstrap检验、
        面板回归、子样本分析等。
        """
        self.logger.info("=" * 60)
        self.logger.info("阶段5.5: 高级统计分析")
        self.logger.info("=" * 60)

        if self.merged_data is None:
            self.logger.error("合并数据未加载")
            return

        # 1. Granger因果检验
        granger_analyzer = GrangerCausalityAnalyzer(max_lag=3)
        self.analysis_results["granger"] = granger_analyzer.analyze(self.merged_data)

        # 2. 滚动窗口分析
        rolling_analyzer = RollingWindowAnalyzer(window_size=15)
        self.analysis_results["rolling"] = rolling_analyzer.analyze(self.merged_data)

        # 3. 分位数回归
        quantile_analyzer = QuantileRegressionAnalyzer()
        self.analysis_results["quantile"] = quantile_analyzer.analyze(self.merged_data)

        # 4. Bootstrap检验
        bootstrap_analyzer = BootstrapAnalyzer(n_bootstrap=1000)
        self.analysis_results["bootstrap"] = bootstrap_analyzer.analyze(self.merged_data)

        # 5. 个股案例分析（第一只股票）
        first_stock = self.stocks[0] if self.stocks else "NVDA"
        case_analyzer = CaseStudyAnalyzer(target_code=first_stock)
        self.analysis_results["case_study"] = case_analyzer.analyze(self.merged_data)

        # 6. 情感聚类分析
        cluster_analyzer = SentimentClusterAnalyzer(n_clusters=5)
        self.analysis_results["cluster"] = cluster_analyzer.analyze(self.merged_data)

        # 7. 面板回归分析 (多股票时运行)
        if len(self.stocks) > 1:
            self.logger.info("=" * 60)
            self.logger.info("阶段5.6: 面板数据回归")
            self.logger.info("=" * 60)
            panel_analyzer = PanelRegressionAnalyzer()
            self.analysis_results["panel"] = panel_analyzer.analyze(self.merged_data)

        # 8. 子样本稳健性分析
        self.logger.info("=" * 60)
        self.logger.info("阶段5.7: 子样本稳健性分析")
        self.logger.info("=" * 60)
        subsample_analyzer = SubsampleAnalyzer()
        self.analysis_results["subsample"] = subsample_analyzer.analyze(self.merged_data)

        # 9. 交易策略回测（经济显著性分析）
        self.logger.info("=" * 60)
        self.logger.info("阶段5.8: 交易策略回测（经济显著性）")
        self.logger.info("=" * 60)
        backtester = TradingStrategyBacktest(
            threshold_high=VALIDATION_CONFIG.trading_threshold_high,
            threshold_low=VALIDATION_CONFIG.trading_threshold_low
        )
        self.analysis_results["trading_strategy"] = backtester.run(
            self.merged_data,
            sentiment_col='sentiment_score',
            return_col='return_t1',
            by_stock=True
        )

        # 10. 异质性分析（行业、市场状态、情感强度）
        self.logger.info("=" * 60)
        self.logger.info("阶段5.9: 异质性分析")
        self.logger.info("=" * 60)
        heterogeneity_analyzer = HeterogeneityAnalyzer()
        self.analysis_results["heterogeneity"] = heterogeneity_analyzer.analyze(self.merged_data)

        # 11. 稳健性检验扩展（替代变量）
        self.logger.info("=" * 60)
        self.logger.info("阶段5.10: 稳健性检验扩展")
        self.logger.info("=" * 60)
        robustness_analyzer = RobustnessAnalyzer()
        self.analysis_results["robustness_extended"] = robustness_analyzer.analyze(self.merged_data)

        # 12. 新闻数量效应分析 ⭐新增⭐
        self.logger.info("=" * 60)
        self.logger.info("阶段5.11: 新闻数量效应分析")
        self.logger.info("=" * 60)
        news_volume_analyzer = NewsVolumeEffectAnalyzer()
        self.analysis_results["news_volume"] = news_volume_analyzer.analyze(self.merged_data)

        # 13. 情感变化(Delta)效应分析 ⭐新增⭐
        self.logger.info("=" * 60)
        self.logger.info("阶段5.12: 情感变化效应分析")
        self.logger.info("=" * 60)
        sentiment_delta_analyzer = SentimentDeltaAnalyzer()
        self.analysis_results["sentiment_delta"] = sentiment_delta_analyzer.analyze(self.merged_data)

        # 14. 长期效应分析 ⭐新增⭐
        self.logger.info("=" * 60)
        self.logger.info("阶段5.13: 长期效应分析 (T+1至T+10)")
        self.logger.info("=" * 60)
        long_term_analyzer = LongTermEffectAnalyzer(horizons=[1, 2, 3, 5, 10])
        self.analysis_results["long_term"] = long_term_analyzer.analyze(self.merged_data)

        # 15. Placebo检验 ⭐新增⭐
        self.logger.info("=" * 60)
        self.logger.info("阶段5.14: Placebo检验 (安慰剂检验)")
        self.logger.info("=" * 60)
        from src.validation.placebo import PlaceboTest
        placebo_test = PlaceboTest(n_permutations=1000)
        self.analysis_results["placebo"] = placebo_test.analyze(self.merged_data)

        # 16. 多重检验校正（FDR） ⭐改进⭐
        self.logger.info("=" * 60)
        self.logger.info("阶段5.15: 多重检验校正 (FDR)")
        self.logger.info("=" * 60)
        from src.validation.multiple_testing import MultipleTestingCorrector

        corrector = MultipleTestingCorrector(alpha=0.05)

        # 自动收集所有分析结果中的p值
        for key, result in self.analysis_results.items():
            if isinstance(result, dict):
                corrector.collect_from_dict(result, prefix=key)

        # 执行FDR校正
        if corrector.pvalue_records:
            corrected_df = corrector.correct(method='fdr_bh')
            self.analysis_results["multiple_testing_correction"] = {
                "method": "fdr_bh",
                "n_tests": len(corrector.pvalue_records),
                "n_significant_original": (corrected_df['significant_original']).sum(),
                "n_significant_adjusted": (corrected_df['significant_adjusted']).sum(),
                "correction_df": corrected_df
            }
            self.logger.info(f"多重检验校正完成: {len(corrector.pvalue_records)} 个检验")
            self.logger.info(f"原始显著: {(corrected_df['significant_original']).sum()}, 校正后显著: {(corrected_df['significant_adjusted']).sum()}")
        else:
            self.logger.warning("未找到可校正的p值")


    # =========================================================================
    # 机器学习阶段
    # =========================================================================

    def run_ml_prediction(self) -> None:
        """
        运行机器学习预测

        训练多个模型并评估预测性能。
        使用扩展的技术指标和情感特征。
        """
        self.logger.info("=" * 60)
        self.logger.info("阶段6: 机器学习预测")
        self.logger.info("=" * 60)

        if self.merged_data is None:
            self.logger.error("合并数据未加载")
            return

        # 技术特征（扩展）
        tech_features = [
            "return", "volatility",
            "RSI", "MACD", "MACD_hist",
            "BB_width", "volume_change",
        ]

        # 情感特征（扩展）
        sentiment_features = [
            "sentiment_score", "news_count",
            "sentiment_extreme", "sentiment_range",
            "positive_ratio", "negative_ratio", "net_sentiment_ratio",
            "sentiment_momentum", "sentiment_ma3", "sentiment_ma5",
            "sentiment_volatility", "news_count_change",
        ]

        all_features = tech_features + sentiment_features

        # 过滤有效数据
        valid_features = [f for f in all_features if f in self.merged_data.columns]
        self.logger.info(f"可用特征: {len(valid_features)} 个")
        self.logger.info(f"  技术特征: {[f for f in tech_features if f in valid_features]}")
        self.logger.info(f"  情感特征: {[f for f in sentiment_features if f in valid_features]}")

        # ========== 改进：VIF特征筛选 ==========
        self.logger.info("\n" + "=" * 60)
        self.logger.info("特征多重共线性检验 (VIF)")
        self.logger.info("=" * 60)
        valid_features = self.filter_high_vif_features(valid_features, threshold=10.0)

        valid_data = self.merged_data[valid_features + ["target"]].dropna()

        if len(valid_data) < 50:
            self.logger.warning("样本不足，跳过机器学习")
            return

        # ========== 改进：样本不平衡检查 ==========
        target_dist = valid_data['target'].value_counts(normalize=True).sort_index()
        self.logger.info(f"目标变量分布:")
        self.logger.info(f"  下跌 (0): {target_dist.get(0, 0)*100:.1f}%")
        self.logger.info(f"  上涨 (1): {target_dist.get(1, 0)*100:.1f}%")

        # 判断是否严重不平衡
        min_class_ratio = target_dist.min()
        if min_class_ratio < 0.3:
            self.logger.warning(f"⚠️ 样本不平衡：最小类别占比仅 {min_class_ratio*100:.1f}%")
            self.logger.warning("建议：在模型中使用 class_weight='balanced' 或 SMOTE")
        else:
            self.logger.info(f"✓ 样本平衡性良好：最小类别占比 {min_class_ratio*100:.1f}%")

        # 训练预测模型
        predictor = ReturnPredictor()
        self.analysis_results["ml"] = predictor.train_and_evaluate(
            valid_data, valid_features
        )

        # ========== 改进：基线模型对比 ==========
        self.logger.info("\n" + "=" * 60)
        self.logger.info("基线模型评估")
        self.logger.info("=" * 60)

        if "X_train" in self.analysis_results["ml"] and "X_test" in self.analysis_results["ml"]:
            baseline_predictor = BaselinePredictor()
            baseline_results = baseline_predictor.evaluate_baselines(
                X_train=self.analysis_results["ml"]["X_train"],
                y_train=self.analysis_results["ml"]["y_train"],
                X_test=self.analysis_results["ml"]["X_test"],
                y_test=self.analysis_results["ml"]["y_test"],
                data_test=valid_data if 'return' in valid_data.columns else None
            )
            self.analysis_results["ml"]["baselines"] = baseline_results

            # 对比最佳模型 vs 最佳基线
            best_ml_acc = self.analysis_results["ml"]["best_model"]["accuracy"]
            best_baseline_acc = max([b["accuracy"] for b in baseline_results.values()])
            improvement = (best_ml_acc - best_baseline_acc) * 100

            self.logger.info(f"\n最佳ML模型准确率: {best_ml_acc:.4f}")
            self.logger.info(f"最佳基线准确率: {best_baseline_acc:.4f}")
            self.logger.info(f"相对基线提升: {improvement:+.2f}%")

        # SHAP解释（使用随机森林模型）
        self.logger.info("\n" + "=" * 60)
        self.logger.info("SHAP模型解释")
        self.logger.info("=" * 60)
        has_X_test = "X_test" in self.analysis_results["ml"]
        has_feature_names = "feature_names" in self.analysis_results["ml"]
        self.logger.info(f"X_test存在: {has_X_test}")
        self.logger.info(f"feature_names存在: {has_feature_names}")
        if has_X_test and has_feature_names:
            self.logger.info("\n运行SHAP模型解释...")
            try:
                shap_result = predictor.explain_with_shap(
                    model_name="RF",
                    X_test=self.analysis_results["ml"]["X_test"],
                    feature_names=self.analysis_results["ml"]["feature_names"]
                )
                if shap_result is not None:
                    self.analysis_results["ml"]["shap"] = shap_result
                    self.logger.info("✓ SHAP分析完成")
                else:
                    self.logger.warning("SHAP分析返回None，图19将显示提示信息")
            except Exception as e:
                self.logger.error(f"SHAP分析执行失败: {e}")
                import traceback
                self.logger.error(traceback.format_exc())
                self.analysis_results["ml"]["shap"] = None
        else:
            self.logger.warning("缺少X_test或feature_names，跳过SHAP分析")

        # 消融实验（使用扩展特征）
        ablation = AblationStudy()
        tech_valid = [f for f in tech_features if f in self.merged_data.columns]
        sent_valid = [f for f in sentiment_features if f in self.merged_data.columns]

        self.analysis_results["ablation"] = ablation.run(
            self.merged_data,
            tech_valid,
            sent_valid
        )

        # 样本外滚动窗口预测 ⭐新增⭐
        self.logger.info("\n" + "=" * 60)
        self.logger.info("样本外滚动窗口预测")
        self.logger.info("=" * 60)

        # 准备数据（包含date列用于时间分割）
        oos_data = self.merged_data[['date', 'code'] + valid_features + ['target']].dropna()

        if len(oos_data) >= 252:  # 至少需要1年数据
            self.logger.info(f"执行滚动窗口样本外预测 (窗口=252天, 步长=21天)...")
            oos_results = predictor.rolling_window_forecast(
                data=oos_data,
                feature_cols=valid_features,
                window_size=252,
                step_size=21
            )
            self.analysis_results["ml"]["out_of_sample"] = oos_results
        else:
            self.logger.warning(f"样本量不足 (n={len(oos_data)}), 跳过样本外预测 (需要≥252)")

    # =========================================================================
    # 可视化阶段
    # =========================================================================

    def generate_visualizations(self) -> None:
        """
        生成可视化图表

        根据分析结果生成各类图表。
        """
        self.logger.info("=" * 60)
        self.logger.info("阶段7: 生成可视化")
        self.logger.info("=" * 60)

        if self.merged_data is not None:
            # 1. 相关性散点图
            self.visualizer.plot_scatter(
                self.merged_data,
                x_col="sentiment_score",
                y_col="return_t1",
                title="Sentiment Score vs T+1 Return Correlation",
                xlabel="Sentiment Score",
                ylabel="T+1 Return"
            )
            self.visualizer.save("01_correlation_scatter.png")

            # 2. 股价与情感双轴图（按股票）
            for code in self.merged_data["code"].unique():
                stock_data = self.merged_data[self.merged_data["code"] == code].copy()
                name = stock_data["name"].iloc[0]
                self.visualizer.plot_dual_axis(
                    stock_data,
                    y1_col="close",
                    y2_col="sentiment_score",
                    title=f"{name} Price vs Sentiment",
                    y1_label="Close Price",
                    y2_label="Sentiment Score"
                )
                self.visualizer.save(f"02_price_sentiment_{code}.png")

            # 3. 情感分布直方图
            self._plot_sentiment_distribution()

            # 4. 按股票相关性柱状图
            if "correlation" in self.analysis_results:
                by_stock = self.analysis_results["correlation"].get("by_stock")
                if by_stock is not None:
                    self.visualizer.plot_bar_comparison(
                        by_stock,
                        x_col="name",
                        y_col="correlation",
                        title="Sentiment-Return Correlation by Stock",
                        xlabel="Stock",
                        ylabel="Correlation Coefficient"
                    )
                    self.visualizer.save("04_correlation_by_stock.png")

            # 5. 滞后效应图
            if "lag" in self.analysis_results:
                lag_effects = self.analysis_results["lag"].get("lag_effects")
                if lag_effects is not None and len(lag_effects) > 0:
                    self._plot_lag_effects(lag_effects)

            # 6. 特征相关性热力图
            self._plot_feature_heatmap()

        # 7. 模型性能对比
        if "ml" in self.analysis_results:
            self.visualizer.plot_model_comparison(
                self.analysis_results["ml"]["model_results"],
                title="Model Performance Comparison"
            )
            self.visualizer.save("07_model_comparison.png")

            # 8. 特征重要性
            if self.analysis_results["ml"]["feature_importance"] is not None:
                self.visualizer.plot_feature_importance(
                    self.analysis_results["ml"]["feature_importance"],
                    title="Feature Importance (Random Forest)"
                )
                self.visualizer.save("08_feature_importance.png")

        # 9. 消融实验结果
        if "ablation" in self.analysis_results:
            self.visualizer.plot_ablation_results(
                self.analysis_results["ablation"]["ablation_results"],
                title="Ablation Study Results"
            )
            self.visualizer.save("09_ablation_results.png")

    def _plot_sentiment_distribution(self) -> None:
        """绘制情感分布直方图（期刊版：含KDE、分位数、按股票对比）"""
        import matplotlib.pyplot as plt
        from scipy.stats import gaussian_kde
        from src.utils.journal_style import (
            JOURNAL_COLORS, SEMANTIC_COLORS, format_date_axis,
            safe_annotate, expand_ylim_for_labels
        )

        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
        scores = self.merged_data["sentiment_score"].dropna()

        # --- 左上: 直方图+KDE ---
        ax1 = axes[0, 0]
        n, bins, patches = ax1.hist(scores, bins=25, density=True, alpha=0.7,
                                     color=JOURNAL_COLORS[0], edgecolor="white", linewidth=0.5)
        # 按数值着色
        for i, patch in enumerate(patches):
            bin_center = (bins[i] + bins[i+1]) / 2
            if bin_center < -0.3:
                patch.set_facecolor(SEMANTIC_COLORS['negative'])
            elif bin_center > 0.3:
                patch.set_facecolor(SEMANTIC_COLORS['positive'])

        # KDE曲线
        try:
            kde = gaussian_kde(scores)
            x_kde = np.linspace(scores.min(), scores.max(), 100)
            ax1.plot(x_kde, kde(x_kde), color=SEMANTIC_COLORS['neutral'], linewidth=2, label="KDE")
        except:
            pass

        ax1.axvline(x=0, color="black", linestyle="--", linewidth=1.2, label="Neutral")
        ax1.axvline(x=scores.mean(), color=JOURNAL_COLORS[3], linestyle="-", linewidth=1.5,
                    label=f"Mean={scores.mean():.3f}")
        ax1.axvline(x=scores.median(), color=JOURNAL_COLORS[4], linestyle="-.", linewidth=1.5,
                    label=f"Median={scores.median():.3f}")
        ax1.set_xlabel("Sentiment Score", fontweight="bold")
        ax1.set_ylabel("Density", fontweight="bold")
        ax1.set_title("(a) Distribution with KDE", fontweight="bold")
        ax1.legend(loc="upper right", framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle=":")

        # --- 右上: 按股票箱线图 ---
        ax2 = axes[0, 1]
        stock_groups = self.merged_data.groupby("name")["sentiment_score"].apply(list).to_dict()
        box_data = list(stock_groups.values())
        # 截短公司名称
        box_labels = [name.split()[0] if len(name) > 10 else name for name in stock_groups.keys()]
        bp = ax2.boxplot(box_data, labels=box_labels, patch_artist=True, widths=0.6)
        colors_box = [JOURNAL_COLORS[i % len(JOURNAL_COLORS)] for i in range(len(box_data))]
        for patch, color in zip(bp["boxes"], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax2.axhline(y=0, color="black", linestyle="--", linewidth=1)
        ax2.set_ylabel("Sentiment Score", fontweight="bold")
        ax2.set_title("(b) Distribution by Stock", fontweight="bold")
        ax2.grid(True, alpha=0.3, linestyle=":", axis="y")
        # 旋转标签避免重叠
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right")

        # --- 左下: 时间趋势 ---
        ax3 = axes[1, 0]
        daily_sentiment = self.merged_data.groupby("date")["sentiment_score"].mean()
        dates = pd.to_datetime(daily_sentiment.index)
        values = daily_sentiment.values
        colors_ts = [SEMANTIC_COLORS['positive'] if v > 0 else SEMANTIC_COLORS['negative'] for v in values]
        ax3.bar(dates, values, color=colors_ts, alpha=0.7, width=1.5)
        ax3.axhline(y=0, color="black", linewidth=1)
        # 移动平均
        ma = pd.Series(values).rolling(window=5, min_periods=1).mean()
        ax3.plot(dates, ma, color=JOURNAL_COLORS[3], linewidth=2, label="5-Day MA")
        ax3.set_xlabel("Date", fontweight="bold")
        ax3.set_ylabel("Daily Avg. Sentiment", fontweight="bold")
        ax3.set_title("(c) Time Trend", fontweight="bold")
        ax3.legend(loc="upper right")
        ax3.grid(True, alpha=0.3, linestyle=":")
        format_date_axis(ax3, interval_months=6, date_format='%Y-%m', rotation=0)

        # --- 右下: 分位数统计 ---
        ax4 = axes[1, 1]
        percentiles = [10, 25, 50, 75, 90]
        percentile_values = [np.percentile(scores, p) for p in percentiles]
        bars = ax4.barh(range(len(percentiles)), percentile_values, color=JOURNAL_COLORS[0],
                        alpha=0.7, height=0.6, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, percentile_values):
            if val < 0:
                bar.set_color(SEMANTIC_COLORS['negative'])
            elif val > 0:
                bar.set_color(SEMANTIC_COLORS['positive'])
        ax4.set_yticks(range(len(percentiles)))
        ax4.set_yticklabels([f"P{p}" for p in percentiles])
        ax4.axvline(x=0, color="black", linestyle="--", linewidth=1)
        ax4.set_xlabel("Sentiment Score", fontweight="bold")
        ax4.set_title("(d) Percentiles", fontweight="bold")
        ax4.grid(True, alpha=0.3, linestyle=":", axis="x")
        # 调整标注位置，避免重叠
        x_range = max(abs(min(percentile_values)), abs(max(percentile_values)))
        for i, (bar, val) in enumerate(zip(bars, percentile_values)):
            # 根据数值正负决定标注位置
            offset = x_range * 0.05
            ha = "left" if val >= 0 else "right"
            x_pos = val + offset if val >= 0 else val - offset
            ax4.text(x_pos, i, f"{val:.3f}", va="center", ha=ha, fontweight="bold")
        # 扩展x轴范围，确保标注不被截断
        ax4.set_xlim(-x_range * 1.3, x_range * 1.3)

        fig.suptitle("Sentiment Score Distribution Analysis", fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        self.visualizer.current_figure = fig
        self.visualizer.save("03_sentiment_distribution.png")

    def _plot_lag_effects(self, lag_effects: pd.DataFrame) -> None:
        """绘制滞后效应图（期刊版：双图布局，含P值曲线）"""
        import matplotlib.pyplot as plt
        from src.utils.journal_style import (
            JOURNAL_COLORS, SEMANTIC_COLORS, get_significance_marker,
            expand_ylim_for_labels, safe_bar_label
        )

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

        lags = lag_effects["lag"].values
        corrs = lag_effects["correlation"].values
        p_values = lag_effects["p_value"].values

        # --- 左图: 相关系数柱状图 ---
        ax1 = axes[0]
        colors = [SEMANTIC_COLORS['positive'] if c > 0 else SEMANTIC_COLORS['negative'] for c in corrs]
        bars = ax1.bar([f"T+{int(l)}" for l in lags], corrs, color=colors,
                       alpha=0.8, edgecolor="white", linewidth=1.5, width=0.6)

        # 最优滞后标记
        best_idx = np.argmax(np.abs(corrs))
        bars[best_idx].set_edgecolor(JOURNAL_COLORS[3])
        bars[best_idx].set_linewidth(3)

        ax1.axhline(y=0, color="black", linewidth=1)

        # 使用 expand_ylim_for_labels 扩展Y轴
        expand_ylim_for_labels(ax1, bottom_ratio=0.25, top_ratio=0.35)

        # 生成显著性标记列表
        sig_markers = [get_significance_marker(p) for p in p_values]

        # 使用 safe_bar_label 添加标签
        safe_bar_label(ax1, bars, fmt="{:.4f}", offset_ratio=0.03, sig_markers=sig_markers, sig_offset_ratio=0.12)

        ax1.set_xlabel("Lag", fontweight="bold")
        ax1.set_ylabel("Correlation", fontweight="bold")
        ax1.set_title("(a) Lagged Correlation", fontweight="bold")
        ax1.grid(True, alpha=0.3, linestyle=":", axis="y")

        # --- 右图: P值变化曲线 ---
        ax2 = axes[1]
        ax2.plot(lags, p_values, "o-", color=JOURNAL_COLORS[0], linewidth=2, markersize=8)
        ax2.axhline(y=0.05, color=SEMANTIC_COLORS['negative'], linestyle="--", linewidth=1.5, label="α=0.05")
        ax2.axhline(y=0.1, color=JOURNAL_COLORS[3], linestyle="-.", linewidth=1.5, label="α=0.10")
        ax2.fill_between(lags, 0, 0.05, alpha=0.15, color=SEMANTIC_COLORS['positive'], label="Sig. Region")

        ax2.set_xlabel("Lag", fontweight="bold")
        ax2.set_ylabel("P-value", fontweight="bold")
        ax2.set_title("(b) Significance Test", fontweight="bold")
        ax2.set_xticks(lags)
        ax2.set_xticklabels([f"T+{int(l)}" for l in lags])
        ax2.legend(loc="upper right", framealpha=0.9)
        ax2.grid(True, alpha=0.3, linestyle=":")
        ax2.set_ylim(0, 1.05)

        fig.suptitle("Sentiment-Return Lag Effect Analysis", fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        self.visualizer.current_figure = fig
        self.visualizer.save("05_lag_effects.png")

    def _plot_feature_heatmap(self) -> None:
        """绘制特征相关性热力图"""
        feature_cols = ["return", "volatility", "sentiment_score", "news_count", "return_t1"]
        valid_cols = [c for c in feature_cols if c in self.merged_data.columns]

        if len(valid_cols) >= 3:
            self.visualizer.plot_correlation_heatmap(
                self.merged_data,
                columns=valid_cols,
                title="Feature Correlation Heatmap"
            )
            self.visualizer.save("06_feature_heatmap.png")

    def generate_advanced_visualizations(self) -> None:
        """
        生成高级分析的可视化图表
        """
        self.logger.info("=" * 60)
        self.logger.info("阶段7.5: 高级可视化")
        self.logger.info("=" * 60)

        import matplotlib.pyplot as plt

        # 10. 分位数回归系数图
        if "quantile" in self.analysis_results:
            self._plot_quantile_coefficients()

        # 11. Bootstrap分布图
        if "bootstrap" in self.analysis_results:
            self._plot_bootstrap_distribution()

        # 12. 情感分组收益图
        if "cluster" in self.analysis_results:
            self._plot_cluster_returns()

        # 13. 滚动相关性图
        if "rolling" in self.analysis_results:
            self._plot_rolling_correlation()

        # 14. Granger因果检验对比图（前向vs反向）
        if "granger" in self.analysis_results:
            granger_res = self.analysis_results["granger"]
            if "forward_results" in granger_res and "reverse_results" in granger_res:
                self.visualizer.plot_granger_causality(
                    granger_res["forward_results"],
                    granger_res["reverse_results"],
                    title="Granger Causality Test: Forward vs Reverse"
                )
                self.visualizer.save("14_granger_causality.png")

        # 15. 面板回归系数对比图
        if "panel" in self.analysis_results:
            panel_res = self.analysis_results["panel"]
            if "stock_coefficients" in panel_res:
                self.visualizer.plot_panel_coefficients(
                    panel_res["stock_coefficients"],
                    title="Panel Regression Coefficients by Stock"
                )
                self.visualizer.save("15_panel_coefficients.png")

        # 16. 事件研究CAR图
        if "event" in self.analysis_results:
            self.visualizer.plot_event_study_car(
                self.analysis_results["event"],
                title="Event Study: Cumulative Abnormal Returns (CAR)"
            )
            self.visualizer.save("16_event_study_car.png")

        # 17. 交易策略累计收益曲线
        if "trading_strategy" in self.analysis_results:
            trading_res = self.analysis_results["trading_strategy"]
            if "overall" in trading_res:
                backtester = TradingStrategyBacktest()
                backtester.results = trading_res
                backtester.plot_cumulative_returns(
                    stock_code=None,
                    figsize=(12, 6),
                    save_path=str(OUTPUT_DIR / "figures" / "17_trading_strategy.png")
                )

        # 18. 异质性分析图
        if "heterogeneity" in self.analysis_results:
            self.visualizer.plot_heterogeneity_analysis(
                self.analysis_results["heterogeneity"],
                title="Heterogeneity Analysis: Stratified Regression Coefficients"
            )
            self.visualizer.save("18_heterogeneity_analysis.png")

        # 19. SHAP模型解释图
        if "ml" in self.analysis_results and "shap" in self.analysis_results["ml"]:
            self.visualizer.plot_shap_analysis(
                self.analysis_results["ml"]["shap"],
                title="SHAP Feature Explanation"
            )
            self.visualizer.save("19_shap_analysis.png")

        # 20. 稳健性检验矩阵
        if "robustness_extended" in self.analysis_results:
            self.visualizer.plot_robustness_matrix(
                self.analysis_results["robustness_extended"],
                title="Robustness Check Matrix"
            )
            self.visualizer.save("20_robustness_matrix.png")

        # ===== 新增可视化 ⭐ =====

        # 21. 样本外预测表现图 ⭐新增⭐
        if "ml" in self.analysis_results:
            ml_res = self.analysis_results["ml"]
            # 检查是否有滚动窗口预测结果
            if "out_of_sample" in ml_res:
                self.visualizer.plot_out_of_sample_performance(
                    ml_res["out_of_sample"],  # 修复：传入out_of_sample字典而非整个ml_res
                    title="In-Sample vs Out-of-Sample Performance"
                )
                self.visualizer.save("21_out_of_sample_performance.png")

        # 22. Placebo检验分布图 ⭐新增⭐
        # 注意: Placebo检验需要单独运行,这里假设已经在validation中运行
        if "placebo" in self.analysis_results:
            self.visualizer.plot_placebo_distribution(
                self.analysis_results["placebo"],
                title="Placebo Test Distribution"
            )
            self.visualizer.save("22_placebo_distribution.png")

        # 23. 交易策略累计收益曲线（新版本）⭐新增⭐
        if "trading_strategy" in self.analysis_results:
            trading_res = self.analysis_results["trading_strategy"]
            if "overall" in trading_res:
                self.visualizer.plot_trading_strategy_returns(
                    trading_res["overall"],
                    title="Trading Strategy Cumulative Returns"
                )
                self.visualizer.save("23_trading_strategy_returns.png")

        # 24. 回归诊断图 ⭐新增⭐
        if "correlation" in self.analysis_results:
            # 使用基础相关性分析的残差
            corr_res = self.analysis_results["correlation"]
            if "overall" in corr_res and "residuals" in corr_res["overall"]:
                residuals = corr_res["overall"]["residuals"]
                fitted = corr_res["overall"]["fitted_values"]
                self.visualizer.plot_regression_diagnostics(
                    residuals, fitted,
                    title="Regression Diagnostics"
                )
                self.visualizer.save("24_regression_diagnostics.png")

        # 25. 新闻数量效应图 ⭐新增⭐
        if "news_volume" in self.analysis_results:
            plot_news_volume_effect(
                self.analysis_results["news_volume"],
                self.visualizer,
                title="News Volume Effect on Sentiment-Return Relationship"
            )
            self.visualizer.save("25_news_volume_effect.png")

        # 26. 情感变化效应对比图 ⭐新增⭐
        if "sentiment_delta" in self.analysis_results:
            self._plot_sentiment_delta_effects()

        # 27. 长期效应时间序列图 ⭐新增⭐
        if "long_term" in self.analysis_results:
            self._plot_long_term_effects()

    def generate_tables(self) -> None:
        """
        生成学术表格
        """
        self.logger.info("=" * 60)
        self.logger.info("阶段7.6: 生成学术表格")
        self.logger.info("=" * 60)

        tables_dir = OUTPUT_DIR / "tables"
        os.makedirs(tables_dir, exist_ok=True)

        # Table 1: 描述性统计
        if self.merged_data is not None:
            generate_table1(
                self.merged_data,
                output_path=str(tables_dir / "table1_descriptive_stats.csv")
            )

        # Table 2: 相关性矩阵
        if self.merged_data is not None:
            feature_cols = ["sentiment_score", "return_t1", "volatility", "news_count"]
            valid_cols = [c for c in feature_cols if c in self.merged_data.columns]
            if len(valid_cols) >= 2:
                generate_correlation_table(
                    self.merged_data,
                    feature_cols=valid_cols,
                    output_path=str(tables_dir / "table2_correlation_matrix.csv")
                )

        # Table 3: 稳健性检验汇总表
        if self.analysis_results:
            generate_robustness_table(
                self.analysis_results,
                output_path=str(tables_dir / "table3_robustness_tests.csv")
            )

        # Table 4: 异质性分析表
        if "heterogeneity" in self.analysis_results:
            generate_heterogeneity_table(
                self.analysis_results["heterogeneity"],
                output_path=str(tables_dir / "table4_heterogeneity_analysis.csv")
            )

        # Table 5: 扩展稳健性检验表
        if "robustness_extended" in self.analysis_results:
            generate_extended_robustness_table(
                self.analysis_results["robustness_extended"],
                output_path=str(tables_dir / "table5_extended_robustness.csv")
            )

        self.logger.info("所有学术表格已生成完毕")

    def _plot_quantile_coefficients(self) -> None:
        """绘制分位数回归系数图（期刊版：带非对称性分析）"""
        import matplotlib.pyplot as plt
        from src.utils.journal_style import (
            JOURNAL_COLORS, SEMANTIC_COLORS, expand_ylim_for_labels
        )

        quantile_results = self.analysis_results["quantile"]["quantile_results"]
        asymmetry = self.analysis_results["quantile"]["asymmetry"]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

        quantiles = quantile_results["quantile"].values
        coefficients = quantile_results["coefficient"].values

        # --- 左图: 系数曲线 ---
        ax1 = axes[0]
        ax1.plot(quantiles, coefficients, "o-", color=JOURNAL_COLORS[0], linewidth=2, markersize=8)
        ax1.axhline(y=0, color=SEMANTIC_COLORS['negative'], linestyle="--", linewidth=1.5, alpha=0.7)

        # 填充正负区域
        ax1.fill_between(quantiles, coefficients, 0, where=[c > 0 for c in coefficients],
                         alpha=0.2, color=SEMANTIC_COLORS['positive'], label="Positive Effect")
        ax1.fill_between(quantiles, coefficients, 0, where=[c <= 0 for c in coefficients],
                         alpha=0.2, color=SEMANTIC_COLORS['negative'], label="Negative Effect")

        # 使用 expand_ylim_for_labels 扩展Y轴
        expand_ylim_for_labels(ax1, bottom_ratio=0.3, top_ratio=0.4)

        # 标注极值（调整位置避免重叠）
        max_idx = np.argmax(coefficients)
        min_idx = np.argmin(coefficients)

        # 根据位置选择标注方向
        ax1.annotate(f"Max={coefficients[max_idx]:.4f}",
                     xy=(quantiles[max_idx], coefficients[max_idx]),
                     xytext=(15, 15), textcoords="offset points",
                     color=SEMANTIC_COLORS['positive'], fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=SEMANTIC_COLORS['positive'], lw=1.5))
        ax1.annotate(f"Min={coefficients[min_idx]:.4f}",
                     xy=(quantiles[min_idx], coefficients[min_idx]),
                     xytext=(15, -20), textcoords="offset points",
                     color=SEMANTIC_COLORS['negative'], fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=SEMANTIC_COLORS['negative'], lw=1.5))

        ax1.set_xlabel("Quantile (τ)", fontweight="bold")
        ax1.set_ylabel("Sentiment Coefficient (β)", fontweight="bold")
        ax1.set_title("(a) Quantile Regression Coefficients", fontweight="bold")
        ax1.legend(loc="upper right", framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle=":")

        # --- 右图: 非对称性分析 ---
        ax2 = axes[1]
        low_coef = asymmetry["low_quantile_coef"]
        high_coef = asymmetry["high_quantile_coef"]

        bars = ax2.bar(["Low Quantile\n(τ≤0.25)", "High Quantile\n(τ≥0.75)"], [low_coef, high_coef],
                       color=[SEMANTIC_COLORS['negative'], SEMANTIC_COLORS['positive']], alpha=0.7,
                       edgecolor="white", linewidth=1.5, width=0.5)

        # 计算Y轴范围
        bar_max = max(abs(low_coef), abs(high_coef))
        ax2.set_ylim(-bar_max * 1.5, bar_max * 1.5)

        for bar, val in zip(bars, [low_coef, high_coef]):
            offset = bar_max * 0.1
            y_pos = val + offset if val > 0 else val - offset
            va = "bottom" if val > 0 else "top"
            ax2.text(bar.get_x() + bar.get_width()/2, y_pos,
                     f"{val:.4f}", ha="center", va=va, fontweight="bold")

        ax2.axhline(y=0, color="black", linewidth=1)

        # 添加差异标注
        diff = high_coef - low_coef
        mid_y = (low_coef + high_coef) / 2
        ax2.annotate("", xy=(1, high_coef), xytext=(0, low_coef),
                     arrowprops=dict(arrowstyle="<->", color=JOURNAL_COLORS[3], lw=1.5))
        ax2.text(0.5, mid_y + bar_max * 0.3, f"Δ={diff:.4f}",
                 ha="center", color=JOURNAL_COLORS[3], fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))

        ax2.set_ylabel("Avg. Coefficient", fontweight="bold")
        ax2.set_title("(b) Asymmetric Effects", fontweight="bold")
        ax2.grid(True, alpha=0.3, linestyle=":", axis="y")

        fig.suptitle("Quantile Regression Analysis", fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        self.visualizer.current_figure = fig
        self.visualizer.save("10_quantile_regression.png")

    def _plot_bootstrap_distribution(self) -> None:
        """绘制Bootstrap分布图（期刊版：带统计检验信息）"""
        import matplotlib.pyplot as plt
        from scipy.stats import norm

        bootstrap_result = self.analysis_results["bootstrap"]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

        # --- 左图: Bootstrap分布直方图 ---
        ax1 = axes[0]
        dist = bootstrap_result["bootstrap_distribution"]

        n, bins, patches = ax1.hist(dist, bins=50, density=True,
                                     color="#2E86AB", alpha=0.7, edgecolor="white", linewidth=0.5)

        # 正态拟合曲线
        mu, std = norm.fit(dist)
        x_norm = np.linspace(dist.min(), dist.max(), 100)
        ax1.plot(x_norm, norm.pdf(x_norm, mu, std), color="#343A40", linewidth=2,
                 linestyle="--", label=f"Normal (μ={mu:.4f})")

        # 原始估计
        ax1.axvline(x=bootstrap_result["original_corr"], color="#DC3545",
                   linestyle="-", linewidth=2.5, label=f"Original={bootstrap_result['original_corr']:.4f}")

        # 置信区间
        ax1.axvline(x=bootstrap_result["ci_lower"], color="#28A745",
                   linestyle="--", linewidth=1.5)
        ax1.axvline(x=bootstrap_result["ci_upper"], color="#28A745",
                   linestyle="--", linewidth=1.5, label=f"95% CI")

        # 零线
        ax1.axvline(x=0, color="black", linestyle=":", linewidth=1.5, alpha=0.7)

        # 填充置信区间
        ax1.fill_betweenx([0, ax1.get_ylim()[1]], bootstrap_result["ci_lower"],
                          bootstrap_result["ci_upper"], alpha=0.1, color="#28A745")

        ax1.set_xlabel("Correlation Coefficient", fontsize=10, fontweight="bold")
        ax1.set_ylabel("Density", fontsize=10, fontweight="bold")
        ax1.set_title("(a) Bootstrap Distribution (n=1000)", fontsize=10, fontweight="bold")
        ax1.legend(fontsize=8, loc="upper right", framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle=":")
        ax1.tick_params(labelsize=9)

        # --- 右图: 统计检验结果面板 ---
        ax2 = axes[1]
        ax2.axis("off")

        # 创建统计信息表格
        stats_data = [
            ["Statistic", "Value"],
            ["Original Corr.", f"{bootstrap_result['original_corr']:.4f}"],
            ["Bootstrap Mean", f"{bootstrap_result['bootstrap_mean']:.4f}"],
            ["Bootstrap SE", f"{bootstrap_result['bootstrap_se']:.4f}"],
            ["Bias", f"{bootstrap_result['bias']:.4f}"],
            ["95% CI Lower", f"{bootstrap_result['ci_lower']:.4f}"],
            ["95% CI Upper", f"{bootstrap_result['ci_upper']:.4f}"],
            ["CI Contains Zero", "Yes" if bootstrap_result['contains_zero'] else "No"],
        ]

        table = ax2.table(cellText=stats_data[1:], colLabels=stats_data[0],
                          loc="center", cellLoc="center",
                          colColours=["#2E86AB", "#2E86AB"])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.8)

        # 设置表头颜色
        for i in range(2):
            table[(0, i)].set_facecolor("#2E86AB")
            table[(0, i)].set_text_props(color="white", fontweight="bold")

        # 结论
        if bootstrap_result['contains_zero']:
            conclusion = "CI contains zero → NOT significant"
            conclusion_color = "#DC3545"
        else:
            conclusion = "CI excludes zero → Significant"
            conclusion_color = "#28A745"

        ax2.text(0.5, 0.1, f"Conclusion: {conclusion}", transform=ax2.transAxes,
                 ha="center", fontsize=10, fontweight="bold", color=conclusion_color,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))

        ax2.set_title("(b) Bootstrap Test Results", fontsize=10, fontweight="bold", pad=20)

        fig.suptitle("Bootstrap Robustness Test", fontsize=11, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        self.visualizer.current_figure = fig
        self.visualizer.save("11_bootstrap_distribution.png")

    def _plot_cluster_returns(self) -> None:
        """绘制情感分组收益图（期刊版：含统计指标和多头/空头策略）"""
        import matplotlib.pyplot as plt

        cluster_result = self.analysis_results["cluster"]
        group_stats = cluster_result["group_stats"]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)

        groups = group_stats.index.tolist()
        returns = group_stats["return_mean"].values
        sentiments = group_stats["sentiment_mean"].values

        # 计算全局Y轴范围用于一致性
        ret_max = max(returns) * 100
        ret_min = min(returns) * 100
        ret_range = ret_max - ret_min if ret_max != ret_min else 0.1

        # --- 左图: 分组收益柱状图 ---
        ax1 = axes[0]
        colors = ["#DC3545" if r < 0 else "#28A745" for r in returns]
        bars = ax1.bar(groups, returns * 100, color=colors, alpha=0.7,
                       edgecolor="white", linewidth=1.5, width=0.6)

        # 设置Y轴范围，确保标注不超出
        ax1.set_ylim(ret_min - ret_range * 0.3, ret_max + ret_range * 0.35)

        for bar, ret in zip(bars, returns):
            height = bar.get_height()
            offset = ret_range * 0.05
            y_pos = height + offset if height > 0 else height - offset
            va = "bottom" if height > 0 else "top"
            ax1.text(bar.get_x() + bar.get_width()/2, y_pos,
                     f"{ret*100:.2f}%", ha="center", va=va, fontsize=9, fontweight="bold")

        ax1.axhline(y=0, color="black", linewidth=1)
        ax1.set_xlabel("Sentiment Group", fontsize=10, fontweight="bold")
        ax1.set_ylabel("Avg. Return (%)", fontsize=10, fontweight="bold")
        ax1.set_title("(a) Group Return", fontsize=11, fontweight="bold")
        ax1.grid(True, alpha=0.3, linestyle=":", axis="y")
        ax1.tick_params(labelsize=9)

        # --- 中图: 情感分数与收益散点 ---
        ax2 = axes[1]
        scatter_colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(groups)))
        ax2.scatter(sentiments, returns * 100, c=scatter_colors, s=150,
                    edgecolors="white", linewidths=1.5)

        # 趋势线
        if len(sentiments) > 1:
            z = np.polyfit(sentiments, returns * 100, 1)
            p = np.poly1d(z)
            x_line = np.linspace(sentiments.min(), sentiments.max(), 100)
            ax2.plot(x_line, p(x_line), "--", color="#F18F01", linewidth=2,
                     label=f"Slope={z[0]:.4f}")
            ax2.legend(fontsize=8, loc="upper left", framealpha=0.9)

        # 标注（避免重叠）
        for i, (s, r, g) in enumerate(zip(sentiments, returns, groups)):
            # 根据位置选择标注方向
            offset_x = 5 if i % 2 == 0 else -30
            offset_y = 5 if r >= 0 else -10
            ax2.annotate(g, (s, r*100), xytext=(offset_x, offset_y),
                         textcoords="offset points", fontsize=8, fontweight="bold")

        ax2.axhline(y=0, color="black", linestyle=":", linewidth=1)
        ax2.set_xlabel("Avg. Sentiment", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Avg. Return (%)", fontsize=10, fontweight="bold")
        ax2.set_title("(b) Sentiment-Return", fontsize=11, fontweight="bold")
        ax2.grid(True, alpha=0.3, linestyle=":")
        ax2.tick_params(labelsize=9)

        # --- 右图: 多空策略收益 ---
        ax3 = axes[2]
        long_return = returns[-1] * 100 if len(returns) > 0 else 0
        short_return = -returns[0] * 100 if len(returns) > 0 else 0
        ls_return = long_return + short_return
        market_return = np.mean(returns) * 100

        strategy_names = ["Long", "Short", "L/S", "Avg."]
        strategy_returns = [long_return, short_return, ls_return, market_return]
        strategy_colors = ["#28A745", "#DC3545", "#2E86AB", "#6C757D"]

        bars3 = ax3.bar(strategy_names, strategy_returns, color=strategy_colors,
                        alpha=0.7, edgecolor="white", linewidth=1.5, width=0.5)

        # 计算Y轴范围
        strat_max = max(strategy_returns) if max(strategy_returns) > 0 else 0.01
        strat_min = min(strategy_returns) if min(strategy_returns) < 0 else -0.01
        strat_range = strat_max - strat_min
        ax3.set_ylim(strat_min - strat_range * 0.25, strat_max + strat_range * 0.3)

        for bar, ret in zip(bars3, strategy_returns):
            height = bar.get_height()
            offset = strat_range * 0.05
            y_pos = height + offset if height > 0 else height - offset
            va = "bottom" if height > 0 else "top"
            ax3.text(bar.get_x() + bar.get_width()/2, y_pos,
                     f"{ret:.2f}%", ha="center", va=va, fontsize=9, fontweight="bold")

        ax3.axhline(y=0, color="black", linewidth=1)
        ax3.set_ylabel("Return (%)", fontsize=10, fontweight="bold")
        ax3.set_title("(c) Strategy Backtest", fontsize=11, fontweight="bold")
        ax3.grid(True, alpha=0.3, linestyle=":", axis="y")
        ax3.tick_params(labelsize=9)

        # 总标题
        spread = (returns[-1] - returns[0]) * 100 if len(returns) > 1 else 0
        fig.suptitle(f"Sentiment Group Return Analysis (High-Low Spread: {spread:+.2f}%)",
                     fontsize=12, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        self.visualizer.current_figure = fig
        self.visualizer.save("12_cluster_returns.png")

    def _plot_rolling_correlation(self) -> None:
        """绘制滚动相关性图（期刊版：含稳定性分析和统计指标）"""
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        rolling_result = self.analysis_results["rolling"]

        if not rolling_result.get("rolling_series"):
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)

        stock_colors = {
            "NVDA": "#76B900",  # NVIDIA绿色
            "AAPL": "#555555",  # Apple灰色
            "WFC": "#D71E28",   # Wells Fargo红色
            "XOM": "#FA4616",   # Exxon橙红色
        }

        # --- 左上: 滚动相关性时间序列 ---
        ax1 = axes[0, 0]
        stock_stats = {}

        for code, series_df in rolling_result["rolling_series"].items():
            if len(series_df) > 0:
                dates = pd.to_datetime(series_df["date"])
                corrs = series_df["rolling_corr"].values
                color = stock_colors.get(code, "#6C757D")

                ax1.plot(dates, corrs, label=code, color=color, linewidth=1.5, alpha=0.8)

                # 计算统计
                stock_stats[code] = {
                    "mean": np.mean(corrs),
                    "std": np.std(corrs),
                    "positive_ratio": np.mean(corrs > 0) * 100,
                    "max": np.max(corrs),
                    "min": np.min(corrs)
                }

        ax1.axhline(y=0, color="black", linewidth=1)
        ax1.fill_between(ax1.get_xlim(), -0.3, 0.3, alpha=0.1, color="#6C757D")
        ax1.set_xlabel("Date", fontsize=10, fontweight="bold")
        ax1.set_ylabel("Rolling Correlation", fontsize=10, fontweight="bold")
        ax1.set_title("(a) Rolling Correlation (Window=15 Days)", fontsize=10, fontweight="bold")
        ax1.legend(fontsize=8, loc="upper right", ncol=2, framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle=":")
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=0, ha="center", fontsize=8)
        ax1.tick_params(labelsize=9)

        # --- 右上: 相关性分布箱线图 ---
        ax2 = axes[0, 1]
        box_data = []
        box_labels = []
        box_colors = []

        for code, series_df in rolling_result["rolling_series"].items():
            if len(series_df) > 0:
                box_data.append(series_df["rolling_corr"].values)
                box_labels.append(code)
                box_colors.append(stock_colors.get(code, "#6C757D"))

        if box_data:
            bp = ax2.boxplot(box_data, labels=box_labels, patch_artist=True, widths=0.5)
            for patch, color in zip(bp["boxes"], box_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

        ax2.axhline(y=0, color="black", linewidth=1)
        ax2.axhline(y=0.3, color="#28A745", linestyle="--", linewidth=1, alpha=0.7)
        ax2.axhline(y=-0.3, color="#DC3545", linestyle="--", linewidth=1, alpha=0.7)
        ax2.set_ylabel("Rolling Correlation", fontsize=10, fontweight="bold")
        ax2.set_title("(b) Distribution by Stock", fontsize=10, fontweight="bold")
        ax2.grid(True, alpha=0.3, linestyle=":", axis="y")
        ax2.tick_params(labelsize=9)

        # --- 左下: 正相关占比柱状图 ---
        ax3 = axes[1, 0]
        if stock_stats:
            codes = list(stock_stats.keys())
            positive_ratios = [stock_stats[c]["positive_ratio"] for c in codes]
            colors3 = [stock_colors.get(c, "#6C757D") for c in codes]

            bars = ax3.bar(codes, positive_ratios, color=colors3, alpha=0.7,
                           edgecolor="white", linewidth=1.5, width=0.5)

            for bar, ratio in zip(bars, positive_ratios):
                ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                         f"{ratio:.1f}%", ha="center", fontsize=9, fontweight="bold")

            ax3.axhline(y=50, color="#F18F01", linestyle="--", linewidth=1.5, label="50% Baseline")
            ax3.set_ylabel("Positive Corr. Ratio (%)", fontsize=10, fontweight="bold")
            ax3.set_title("(c) Stability Analysis", fontsize=10, fontweight="bold")
            ax3.set_ylim(0, 110)
            ax3.legend(fontsize=8, loc="upper right")
            ax3.grid(True, alpha=0.3, linestyle=":", axis="y")
            ax3.tick_params(labelsize=9)

        # --- 右下: 统计表格 ---
        ax4 = axes[1, 1]
        ax4.axis("off")

        if stock_stats:
            def format_val(v):
                """格式化数值，处理nan/inf"""
                if np.isnan(v) or np.isinf(v):
                    return "N/A"
                return f"{v:.3f}"

            table_data = [["Stock", "Mean", "Std", "Max", "Min", "Pos%"]]
            for code in stock_stats:
                s = stock_stats[code]
                table_data.append([
                    code,
                    format_val(s['mean']),
                    format_val(s['std']),
                    format_val(s['max']),
                    format_val(s['min']),
                    f"{s['positive_ratio']:.1f}%" if not np.isnan(s['positive_ratio']) else "N/A"
                ])

            table = ax4.table(cellText=table_data[1:], colLabels=table_data[0],
                              loc="center", cellLoc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1.1, 1.6)

            # 表头样式
            for i in range(len(table_data[0])):
                table[(0, i)].set_facecolor("#2E86AB")
                table[(0, i)].set_text_props(color="white", fontweight="bold")

            # 行颜色
            for i, code in enumerate(stock_stats.keys()):
                for j in range(len(table_data[0])):
                    table[(i+1, j)].set_facecolor(stock_colors.get(code, "#F8F9FA"))
                    table[(i+1, j)].set_alpha(0.3)

            ax4.set_title("(d) Statistics Summary", fontsize=10, fontweight="bold", pad=20)

        fig.suptitle("Rolling Correlation Analysis", fontsize=11, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        self.visualizer.current_figure = fig
        self.visualizer.save("13_rolling_correlation.png")

    def _plot_sentiment_delta_effects(self) -> None:
        """绘制情感变化效应对比图（期刊版）"""
        import matplotlib.pyplot as plt

        delta_res = self.analysis_results["sentiment_delta"]
        corr_res = delta_res["correlations"]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

        # 子图1: 相关系数对比
        ax1 = axes[0]
        variables = ['sentiment_score', 'sentiment_change', 'sentiment_acceleration']
        names = ['Sentiment Level', 'Sentiment Change', 'Sentiment Acceleration']
        corrs = [corr_res[v]['correlation'] for v in variables]
        colors = ['#3498db', '#e74c3c', '#2ecc71']

        bars = ax1.bar(names, corrs, color=colors, alpha=0.7, edgecolor='white', linewidth=1.5, width=0.6)

        # 计算Y轴范围
        y_max = max(corrs) if max(corrs) > 0 else 0.01
        y_min = min(corrs) if min(corrs) < 0 else -0.01
        y_range = y_max - y_min if y_max != y_min else 0.05
        ax1.set_ylim(y_min - y_range * 0.2, y_max + y_range * 0.35)

        ax1.set_ylabel('Correlation with Return', fontsize=10, fontweight='bold')
        ax1.set_title('(a) Sentiment Variable Predictive Power', fontsize=10, fontweight='bold')
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax1.grid(True, alpha=0.3, axis='y', linestyle=':')
        ax1.tick_params(labelsize=9)

        # 添加数值标签
        for bar, corr, var in zip(bars, corrs, variables):
            height = bar.get_height()
            pval = corr_res[var]['p_value']
            sig_mark = '***' if pval < 0.01 else ('**' if pval < 0.05 else ('*' if pval < 0.1 else ''))
            offset = y_range * 0.05
            y_pos = height + offset if height >= 0 else height - offset
            va = 'bottom' if height >= 0 else 'top'
            ax1.text(bar.get_x() + bar.get_width()/2., y_pos,
                    f'{corr:.4f}{sig_mark}', ha='center', va=va, fontsize=9, fontweight='bold')

        # 子图2: 回归R²对比
        ax2 = axes[1]
        reg_res = delta_res['regressions']
        models = ['model1', 'model2', 'model3']
        model_names = ['Level Only', 'Level+Change', 'Level+Change+Acc.']
        r2_values = [reg_res[m]['r_squared'] for m in models]

        bars2 = ax2.bar(model_names, r2_values, color=['#95a5a6', '#3498db', '#e74c3c'],
                       alpha=0.7, edgecolor='white', linewidth=1.5, width=0.5)

        # 计算Y轴范围
        r2_max = max(r2_values) if max(r2_values) > 0 else 0.001
        r2_range = r2_max
        ax2.set_ylim(0, r2_max + r2_range * 0.3)

        ax2.set_ylabel('R²', fontsize=10, fontweight='bold')
        ax2.set_title('(b) Regression Model R² Comparison', fontsize=10, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y', linestyle=':')
        ax2.tick_params(labelsize=9)

        for bar, r2 in zip(bars2, r2_values):
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + r2_range * 0.03,
                    f'{r2:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        fig.suptitle('Sentiment Change Effects Analysis', fontsize=11, fontweight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        self.visualizer.current_figure = fig
        self.visualizer.save("26_sentiment_delta_effects.png")

    def _plot_long_term_effects(self) -> None:
        """绘制长期效应时间序列图 ⭐新增⭐"""
        import matplotlib.pyplot as plt

        long_term_res = self.analysis_results["long_term"]
        horizon_res = long_term_res["horizon_results"]

        if len(horizon_res) == 0:
            self.logger.warning("长期效应数据不足,跳过可视化")
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 子图1: 单期收益系数随时间衰减
        ax1 = axes[0, 0]
        ax1.plot(horizon_res['horizon'], horizon_res['coef_single'],
                marker='o', color='#e74c3c', linewidth=2, markersize=8, label='Coefficient')
        ax1.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax1.set_xlabel('Time Horizon (T+N)', fontsize=11)
        ax1.set_ylabel('Regression Coefficient', fontsize=11)
        ax1.set_title('Single-Period Return Effect Decay', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 子图2: 累积收益系数
        ax2 = axes[0, 1]
        ax2.plot(horizon_res['horizon'], horizon_res['coef_cum'],
                marker='s', color='#3498db', linewidth=2, markersize=8, label='Cumulative Coef')
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax2.set_xlabel('Time Horizon (T+N)', fontsize=11)
        ax2.set_ylabel('Regression Coefficient', fontsize=11)
        ax2.set_title('Cumulative Return Effect', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 子图3: p值热力图
        ax3 = axes[1, 0]
        horizons = horizon_res['horizon'].values
        pvals_single = horizon_res['pval_single'].values
        pvals_cum = horizon_res['pval_cum'].values

        x = np.arange(len(horizons))
        width = 0.35

        bars1 = ax3.bar(x - width/2, -np.log10(pvals_single), width,
                       label='Single p-value (-log10)', color='#e74c3c', alpha=0.7)
        bars2 = ax3.bar(x + width/2, -np.log10(pvals_cum), width,
                       label='Cumul. p-value (-log10)', color='#3498db', alpha=0.7)

        ax3.axhline(y=-np.log10(0.05), color='green', linestyle='--', label='p=0.05')
        ax3.axhline(y=-np.log10(0.01), color='red', linestyle='--', label='p=0.01')
        ax3.set_xlabel('Time Horizon (T+N)', fontsize=11)
        ax3.set_ylabel('-log10(p-value)', fontsize=11)
        ax3.set_title('Statistical Significance', fontsize=12, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels([f'T+{h}' for h in horizons])
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')

        # 子图4: 统计汇总表
        ax4 = axes[1, 1]
        ax4.axis('off')

        table_data = [['Horizon', 'Single Coef', 'p-value', 'Cumul. Coef', 'p-value']]
        for _, row in horizon_res.iterrows():
            table_data.append([
                f"T+{row['horizon']}",
                f"{row['coef_single']:.5f}",
                f"{row['pval_single']:.4f}",
                f"{row['coef_cum']:.5f}",
                f"{row['pval_cum']:.4f}"
            ])

        table = ax4.table(cellText=table_data[1:], colLabels=table_data[0],
                         loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)

        # 表头样式
        for i in range(len(table_data[0])):
            table[(0, i)].set_facecolor('#3498db')
            table[(0, i)].set_text_props(weight='bold', color='white')

        plt.tight_layout()
        self.visualizer.current_figure = fig
        self.visualizer.save("27_long_term_effects.png")

    # =========================================================================
    # 报告生成阶段
    # =========================================================================

    def generate_report(self) -> None:
        """
        生成分析报告

        整合所有分析结果，生成Markdown格式报告。
        """
        self.logger.info("=" * 60)
        self.logger.info("阶段8: 生成报告")
        self.logger.info("=" * 60)

        report = self.report_generator.generate(
            correlation_results=self.analysis_results.get("correlation"),
            event_results=self.analysis_results.get("event"),
            lag_results=self.analysis_results.get("lag"),
            ml_results=self.analysis_results.get("ml"),
            ablation_results=self.analysis_results.get("ablation")
        )

        self.report_generator.save("analysis_report.md")

        self.logger.info("报告生成完成")

    # =========================================================================
    # 流水线控制
    # =========================================================================

    def run_full_pipeline(self) -> None:
        """运行完整流水线"""
        self._print_banner()

        start_time = datetime.now()
        self.logger.info(f"开始时间: {start_time}")

        try:
            # 数据采集
            self.collect_data()

            # 特征工程
            self.calculate_features()

            # 情感分析
            self.analyze_sentiment()

            # 数据合并
            self.merge_data()

            # 统计分析
            self.run_statistical_analysis()

            # 高级统计分析
            self.run_advanced_analysis()

            # 机器学习
            self.run_ml_prediction()

            # 可视化
            self.generate_visualizations()

            # 高级可视化
            self.generate_advanced_visualizations()

            # 生成学术表格
            self.generate_tables()

            # 报告
            self.generate_report()

        except Exception as e:
            self.logger.error(f"流水线执行失败: {e}")
            raise

        end_time = datetime.now()
        duration = end_time - start_time

        self.logger.info("=" * 60)
        self.logger.info(f"流水线完成")
        self.logger.info(f"结束时间: {end_time}")
        self.logger.info(f"总耗时: {duration}")
        self.logger.info("=" * 60)

    def run_analysis_only(self) -> None:
        """仅运行分析（使用已有数据）"""
        self._print_banner()

        self.logger.info("运行模式: 仅分析")

        start_time = datetime.now()
        self.logger.info(f"开始时间: {start_time}")

        try:
            # 加载数据
            self.load_data()
            self.load_sentiment()

            # 特征工程（需要计算return列）
            self.calculate_features()

            # 数据合并
            self.merge_data()

            # 统计分析
            self.run_statistical_analysis()

            # 高级统计分析
            self.run_advanced_analysis()

            # 机器学习
            self.run_ml_prediction()

            # 可视化
            self.generate_visualizations()

            # 高级可视化
            self.generate_advanced_visualizations()

            # 生成学术表格
            self.generate_tables()

            # 报告
            self.generate_report()

        except Exception as e:
            self.logger.error(f"流水线执行失败: {e}")
            raise

        end_time = datetime.now()
        duration = end_time - start_time

        self.logger.info("=" * 60)
        self.logger.info(f"流水线完成")
        self.logger.info(f"结束时间: {end_time}")
        self.logger.info(f"总耗时: {duration}")
        self.logger.info("=" * 60)

    def run_skip_collect(self) -> None:
        """跳过采集，使用已有数据运行（适合已有原始数据）"""
        self._print_banner()

        self.logger.info("运行模式: 跳过采集")

        start_time = datetime.now()
        self.logger.info(f"开始时间: {start_time}")

        try:
            # 加载原始数据
            self.load_data()

            # 特征工程
            self.calculate_features()

            # 情感分析
            self.analyze_sentiment()

            # 数据合并
            self.merge_data()

            # 统计分析
            self.run_statistical_analysis()

            # 高级统计分析
            self.run_advanced_analysis()

            # 机器学习
            self.run_ml_prediction()

            # 可视化
            self.generate_visualizations()

            # 高级可视化
            self.generate_advanced_visualizations()

            # 生成学术表格
            self.generate_tables()

            # 报告
            self.generate_report()

        except Exception as e:
            self.logger.error(f"流水线执行失败: {e}")
            raise

        end_time = datetime.now()
        duration = end_time - start_time

        self.logger.info("=" * 60)
        self.logger.info(f"流水线完成")
        self.logger.info(f"结束时间: {end_time}")
        self.logger.info(f"总耗时: {duration}")
        self.logger.info("=" * 60)

    def run_prediction_only(self) -> None:
        """仅运行预测（使用已有数据）"""
        self._print_banner()

        self.logger.info("运行模式: 仅预测")

        # 加载数据
        self.load_merged_data()

        if self.merged_data is None:
            self.logger.error("需要先运行完整流水线生成数据")
            return

        # 机器学习
        self.run_ml_prediction()

        # 可视化
        self.generate_visualizations()


def main():
    """主函数入口"""
    parser = argparse.ArgumentParser(
        description="金融文本情感分析研究系统 (多股票版)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 分析单只股票 (NVDA)
  poetry run python main.py --mode analysis

  # 分析多只股票
  poetry run python main.py --mode analysis --stocks NVDA,AAPL,WFC,XOM

  # 完整流程 (含情感分析)
  poetry run python main.py --mode skip-collect --stocks NVDA,AAPL --analyzer v2

  # 下载数据并运行完整流程
  poetry run python main.py --mode full --stocks NVDA,AAPL,WFC,XOM
        """
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["full", "skip-collect", "analysis", "predict", "download"],
        default="analysis",
        help="运行模式: full(完整流程), skip-collect(跳过采集), analysis(仅分析), predict(仅预测), download(仅下载数据)"
    )

    parser.add_argument(
        "--analyzer",
        type=str,
        choices=["v1", "v2"],
        default="v1",
        help="情感分析器版本: v1(原版,快速,并发8), v2(高精度,慢,并发4)"
    )

    parser.add_argument(
        "--stocks",
        type=str,
        default="NVDA,AAPL,WFC,XOM",
        help="要分析的股票代码，用逗号分隔。例如: NVDA,AAPL,WFC,XOM"
    )

    args = parser.parse_args()

    # 解析股票列表
    stocks = [s.strip().upper() for s in args.stocks.split(",")]

    # 创建流水线
    pipeline = FinancialAnalysisPipeline(stocks=stocks, analyzer_version=args.analyzer)

    # 根据模式运行
    if args.mode == "download":
        pipeline._print_banner()
        pipeline.download_data()
    elif args.mode == "full":
        pipeline.run_full_pipeline()
    elif args.mode == "skip-collect":
        pipeline.run_skip_collect()
    elif args.mode == "analysis":
        pipeline.run_analysis_only()
    elif args.mode == "predict":
        pipeline.run_prediction_only()


if __name__ == "__main__":
    main()
