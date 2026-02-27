"""
异质性分析模块 (Heterogeneity Analysis Module)

该模块提供多维度的异质性分析，用于探索情感效应在不同分组间的差异。

主要类:
- HeterogeneityAnalyzer: 异质性分析器

作者: SuZX
"""

import os
import sys
from typing import Dict, List, Optional, Any

import pandas as pd
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseAnalyzer, setup_logger


# 股票行业映射
INDUSTRY_MAP = {
    'NVDA': 'Semiconductor',
    'AAPL': 'Technology',
    'JPM': 'Finance',
    'WFC': 'Finance',
    'XOM': 'Energy',
    'BAC': 'Finance',
    'GOOGL': 'Technology',
    'MSFT': 'Technology',
    'AMZN': 'Technology'
}


class HeterogeneityAnalyzer(BaseAnalyzer):
    """
    异质性分析器

    分析情感效应在不同维度的异质性：
    1. 行业异质性: 不同行业的情感效应是否不同
    2. 市场状态异质性: 牛市vs熊市的情感效应差异
    3. 情感强度异质性: 极端情感vs温和情感的效应差异

    Attributes:
        logger: 日志记录器
        results: 分析结果字典

    Example:
        >>> analyzer = HeterogeneityAnalyzer()
        >>> results = analyzer.analyze(merged_data)
    """

    def __init__(self):
        """初始化异质性分析器"""
        super().__init__()
        self.logger = setup_logger("HeterogeneityAnalyzer")

    def classify_market_regime(self, data: pd.DataFrame, window: int = 60) -> pd.Series:
        """
        分类市场状态（牛市/熊市）

        基于滚动累积收益判断市场状态：
        - 牛市: 近期累积收益 > 0
        - 熊市: 近期累积收益 <= 0

        Args:
            data: 数据框，需包含'return'列
            window: 滚动窗口（交易日数），默认60天约3个月

        Returns:
            市场状态序列 ('Bull' or 'Bear')
        """
        data = data.sort_values(['code', 'date'])

        # 按股票分组计算滚动累积收益
        cumulative_return = data.groupby('code')['return'].transform(
            lambda x: x.rolling(window=window, min_periods=20).sum()
        )

        # 分类市场状态
        market_regime = np.where(cumulative_return > 0, 'Bull', 'Bear')

        return pd.Series(market_regime, index=data.index)

    def classify_sentiment_strength(self, sentiment: pd.Series) -> pd.Series:
        """
        分类情感强度

        将情感分数分为三档：
        - 强情感: |sentiment| >= 0.4
        - 中等情感: 0.15 <= |sentiment| < 0.4
        - 弱情感: |sentiment| < 0.15

        Args:
            sentiment: 情感分数序列

        Returns:
            情感强度分类序列
        """
        abs_sentiment = sentiment.abs()

        strength = pd.cut(
            abs_sentiment,
            bins=[-np.inf, 0.15, 0.4, np.inf],
            labels=['Weak', 'Moderate', 'Strong']
        )

        return strength

    def _run_stratified_regression(
        self,
        data: pd.DataFrame,
        group_col: str,
        sentiment_col: str = 'sentiment_score',
        return_col: str = 'return_t1'
    ) -> pd.DataFrame:
        """
        运行分层回归分析

        在每个分组内运行简单线性回归: return ~ sentiment

        Args:
            data: 数据框
            group_col: 分组列名
            sentiment_col: 情感列名
            return_col: 收益列名

        Returns:
            回归结果DataFrame，包含每组的系数、t统计量、p值等
        """
        results = []

        for group_name, group_data in data.groupby(group_col):
            # 过滤有效数据
            valid_data = group_data[[sentiment_col, return_col]].dropna()

            if len(valid_data) < 10:  # 样本量太小则跳过
                continue

            X = valid_data[sentiment_col].values
            y = valid_data[return_col].values

            # 线性回归
            slope, intercept, r_value, p_value, std_err = stats.linregress(X, y)

            # 计算t统计量
            t_stat = slope / std_err if std_err > 0 else 0

            results.append({
                'group': group_name,
                'group_col': group_col,
                'coefficient': slope,
                'std_error': std_err,
                't_statistic': t_stat,
                'p_value': p_value,
                'r_squared': r_value ** 2,
                'n': len(valid_data),
                'significant': p_value < 0.05
            })

        return pd.DataFrame(results)

    def analyze_industry_heterogeneity(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        分析行业异质性

        比较不同行业间情感效应的差异。

        Args:
            data: 合并数据，需包含'code'列

        Returns:
            行业异质性分析结果字典
        """
        self.logger.info("\n" + "=" * 60)
        self.logger.info("行业异质性分析")
        self.logger.info("=" * 60)

        # 添加行业列
        data = data.copy()
        data['industry'] = data['code'].map(INDUSTRY_MAP)

        # 统计每个行业的股票数
        industry_counts = data.groupby('industry')['code'].nunique()
        self.logger.info(f"\n行业分布:")
        for industry, count in industry_counts.items():
            self.logger.info(f"  {industry}: {count} 只股票")

        # 分层回归
        regression_results = self._run_stratified_regression(
            data,
            group_col='industry'
        )

        # 打印结果
        self.logger.info(f"\n行业分层回归结果:")
        self.logger.info("-" * 60)
        for _, row in regression_results.iterrows():
            sig_marker = "***" if row['p_value'] < 0.01 else "**" if row['p_value'] < 0.05 else "*" if row['p_value'] < 0.1 else ""
            self.logger.info(
                f"  {row['group']:15s}: β={row['coefficient']:+.6f}{sig_marker:3s} "
                f"(t={row['t_statistic']:+.3f}, p={row['p_value']:.4f}, n={row['n']})"
            )

        # 检验组间差异（方差分析）
        groups = [group_data['return_t1'].dropna().values
                  for _, group_data in data.groupby('industry')]

        if len(groups) >= 2 and all(len(g) > 0 for g in groups):
            f_stat, p_value_anova = stats.f_oneway(*groups)

            self.logger.info(f"\n行业间差异显著性检验 (ANOVA):")
            self.logger.info(f"  F统计量: {f_stat:.4f}")
            self.logger.info(f"  p值: {p_value_anova:.4f}")
            self.logger.info(f"  结论: {'存在显著差异' if p_value_anova < 0.05 else '无显著差异'}")
        else:
            f_stat, p_value_anova = np.nan, np.nan

        return {
            'regression_results': regression_results,
            'anova_f_stat': f_stat,
            'anova_p_value': p_value_anova,
            'industry_counts': industry_counts
        }

    def analyze_market_regime_heterogeneity(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        分析市场状态异质性

        比较牛市vs熊市期间情感效应的差异。

        Args:
            data: 合并数据，需包含'return'列

        Returns:
            市场状态异质性分析结果字典
        """
        self.logger.info("\n" + "=" * 60)
        self.logger.info("市场状态异质性分析")
        self.logger.info("=" * 60)

        # 分类市场状态
        data = data.copy()
        data['market_regime'] = self.classify_market_regime(data)

        # 统计牛熊市样本量
        regime_counts = data['market_regime'].value_counts()
        self.logger.info(f"\n市场状态分布:")
        for regime, count in regime_counts.items():
            self.logger.info(f"  {regime}: {count} 个观测值")

        # 分层回归
        regression_results = self._run_stratified_regression(
            data,
            group_col='market_regime'
        )

        # 打印结果
        self.logger.info(f"\n市场状态分层回归结果:")
        self.logger.info("-" * 60)
        for _, row in regression_results.iterrows():
            sig_marker = "***" if row['p_value'] < 0.01 else "**" if row['p_value'] < 0.05 else "*" if row['p_value'] < 0.1 else ""
            self.logger.info(
                f"  {row['group']:10s}: β={row['coefficient']:+.6f}{sig_marker:3s} "
                f"(t={row['t_statistic']:+.3f}, p={row['p_value']:.4f}, n={row['n']})"
            )

        # 计算系数差异
        if len(regression_results) == 2:
            bull_coef = regression_results[regression_results['group'] == 'Bull']['coefficient'].values[0]
            bear_coef = regression_results[regression_results['group'] == 'Bear']['coefficient'].values[0]
            coef_diff = bull_coef - bear_coef

            self.logger.info(f"\n系数差异:")
            self.logger.info(f"  牛市 - 熊市 = {coef_diff:+.6f}")
        else:
            coef_diff = np.nan

        return {
            'regression_results': regression_results,
            'regime_counts': regime_counts,
            'coefficient_difference': coef_diff
        }

    def analyze_sentiment_strength_heterogeneity(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        分析情感强度异质性

        比较极端情感vs温和情感的效应差异。

        Args:
            data: 合并数据，需包含'sentiment_score'列

        Returns:
            情感强度异质性分析结果字典
        """
        self.logger.info("\n" + "=" * 60)
        self.logger.info("情感强度异质性分析")
        self.logger.info("=" * 60)

        # 分类情感强度
        data = data.copy()
        data['sentiment_strength'] = self.classify_sentiment_strength(
            data['sentiment_score']
        )

        # 统计各强度样本量
        strength_counts = data['sentiment_strength'].value_counts()
        self.logger.info(f"\n情感强度分布:")
        for strength, count in strength_counts.items():
            self.logger.info(f"  {strength}: {count} 个观测值")

        # 分层回归
        regression_results = self._run_stratified_regression(
            data,
            group_col='sentiment_strength'
        )

        # 打印结果
        self.logger.info(f"\n情感强度分层回归结果:")
        self.logger.info("-" * 60)
        for _, row in regression_results.iterrows():
            sig_marker = "***" if row['p_value'] < 0.01 else "**" if row['p_value'] < 0.05 else "*" if row['p_value'] < 0.1 else ""
            self.logger.info(
                f"  {row['group']:10s}: β={row['coefficient']:+.6f}{sig_marker:3s} "
                f"(t={row['t_statistic']:+.3f}, p={row['p_value']:.4f}, n={row['n']})"
            )

        return {
            'regression_results': regression_results,
            'strength_counts': strength_counts
        }

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        运行完整的异质性分析

        Args:
            data: 合并数据

        Returns:
            完整的异质性分析结果字典
        """
        self.logger.info("=" * 60)
        self.logger.info("异质性分析 (Heterogeneity Analysis)")
        self.logger.info("=" * 60)

        # 确保数据已排序
        data = data.sort_values(['code', 'date'])

        # 1. 行业异质性
        industry_results = self.analyze_industry_heterogeneity(data)

        # 2. 市场状态异质性
        market_regime_results = self.analyze_market_regime_heterogeneity(data)

        # 3. 情感强度异质性
        sentiment_strength_results = self.analyze_sentiment_strength_heterogeneity(data)

        # 汇总结果
        self.results = {
            'industry': industry_results,
            'market_regime': market_regime_results,
            'sentiment_strength': sentiment_strength_results
        }

        self.logger.info("\n" + "=" * 60)
        self.logger.info("异质性分析完成")
        self.logger.info("=" * 60)

        return self.results


__all__ = ["HeterogeneityAnalyzer", "INDUSTRY_MAP"]
