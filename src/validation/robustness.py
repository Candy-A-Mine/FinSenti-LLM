"""
稳健性检验扩展模块 (Robustness Tests Extension)

该模块提供扩展的稳健性检验，包括替代变量检验。

主要类:
- RobustnessAnalyzer: 稳健性检验分析器

作者: SuZX
"""

import os
import sys
from typing import Dict, List, Optional, Any, Tuple

import pandas as pd
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseAnalyzer, setup_logger


class RobustnessAnalyzer(BaseAnalyzer):
    """
    稳健性检验分析器

    提供多种稳健性检验方法：
    1. 替代被解释变量：日收益 vs 累积收益 vs 异常收益
    2. 替代情感指标：平均情感 vs 新闻数量 vs 情感变化率
    3. 不同滚动窗口：测试结果对窗口选择的敏感性

    Attributes:
        logger: 日志记录器
        results: 分析结果字典

    Example:
        >>> analyzer = RobustnessAnalyzer()
        >>> results = analyzer.analyze(merged_data)
    """

    def __init__(self):
        """初始化稳健性检验分析器"""
        super().__init__()
        self.logger = setup_logger("RobustnessAnalyzer")

    def create_alternative_targets(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        创建替代的被解释变量

        Args:
            data: 原始数据，需包含'return'和'return_t1'列

        Returns:
            添加了替代目标变量的数据框
        """
        data = data.copy()
        data = data.sort_values(['code', 'date'])

        # 1. 累积收益（T+1至T+5的5日累积收益）
        data['cumulative_return_5d'] = data.groupby('code')['return'].transform(
            lambda x: x.shift(-1).rolling(window=5, min_periods=1).sum()
        )

        # 2. 异常收益（收益 - 市场平均收益）
        # 这里用所有股票的日均收益作为市场收益
        market_return = data.groupby('date')['return'].transform('mean')
        data['abnormal_return'] = data['return'] - market_return
        data['abnormal_return_t1'] = data.groupby('code')['abnormal_return'].shift(-1)

        # 3. 对数收益（更符合正态分布）
        data['log_return_t1'] = np.log1p(data['return_t1'])

        return data

    def create_alternative_sentiments(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        创建替代的情感指标

        Args:
            data: 原始数据，需包含'sentiment_score'和'news_count'列

        Returns:
            添加了替代情感指标的数据框
        """
        data = data.copy()
        data = data.sort_values(['code', 'date'])

        # 1. 新闻数量（作为情感强度的代理变量）
        data['news_volume'] = data['news_count']

        # 2. 情感变化率（今日情感 - 昨日情感）
        data['sentiment_change'] = data.groupby('code')['sentiment_score'].diff()
        data['sentiment_change'] = data['sentiment_change'].fillna(0)

        # 3. 情感极端度（绝对值）
        data['sentiment_extreme'] = data['sentiment_score'].abs()

        # 4. 正面新闻占比
        if 'positive_ratio' not in data.columns and 'positive_count' in data.columns:
            data['positive_ratio'] = np.where(
                data['news_count'] > 0,
                data['positive_count'] / data['news_count'],
                0.5
            )

        return data

    def _run_correlation_test(
        self,
        x: pd.Series,
        y: pd.Series,
        test_name: str
    ) -> Dict[str, Any]:
        """
        运行单次相关性检验

        Args:
            x: 自变量（情感指标）
            y: 因变量（收益指标）
            test_name: 检验名称

        Returns:
            检验结果字典
        """
        # 过滤有效数据
        valid_mask = x.notna() & y.notna()
        x_valid = x[valid_mask]
        y_valid = y[valid_mask]

        if len(x_valid) < 10:
            return {
                'test_name': test_name,
                'correlation': np.nan,
                'p_value': np.nan,
                'n': len(x_valid),
                'significant': False
            }

        # Pearson相关性检验
        corr, p_value = stats.pearsonr(x_valid, y_valid)

        return {
            'test_name': test_name,
            'correlation': corr,
            'p_value': p_value,
            'n': len(x_valid),
            'significant': p_value < 0.05
        }

    def test_alternative_targets(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        测试替代的被解释变量

        Args:
            data: 数据框

        Returns:
            替代目标变量检验结果
        """
        self.logger.info("\n" + "=" * 60)
        self.logger.info("替代被解释变量检验")
        self.logger.info("=" * 60)

        # 创建替代目标
        data = self.create_alternative_targets(data)

        # 定义测试对
        tests = [
            ('sentiment_score', 'return_t1', 'Baseline: 情感→日收益'),
            ('sentiment_score', 'cumulative_return_5d', 'Alt1: 情感→5日累积收益'),
            ('sentiment_score', 'abnormal_return_t1', 'Alt2: 情感→异常收益'),
            ('sentiment_score', 'log_return_t1', 'Alt3: 情感→对数收益'),
        ]

        results = []
        for x_col, y_col, test_name in tests:
            if x_col in data.columns and y_col in data.columns:
                result = self._run_correlation_test(
                    data[x_col], data[y_col], test_name
                )
                results.append(result)

                # 打印结果
                sig_marker = "***" if result['p_value'] < 0.01 else \
                            "**" if result['p_value'] < 0.05 else \
                            "*" if result['p_value'] < 0.1 else ""

                self.logger.info(
                    f"  {test_name:40s}: r={result['correlation']:+.4f}{sig_marker:3s} "
                    f"(p={result['p_value']:.4f}, n={result['n']})"
                )

        results_df = pd.DataFrame(results)

        # 统计显著性一致性
        sig_count = results_df['significant'].sum()
        total_count = len(results_df)

        self.logger.info(f"\n显著性一致性: {sig_count}/{total_count} ({sig_count/total_count*100:.1f}%)")

        return {
            'results': results_df,
            'consistency_rate': sig_count / total_count if total_count > 0 else 0
        }

    def test_alternative_sentiments(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        测试替代的情感指标

        Args:
            data: 数据框

        Returns:
            替代情感指标检验结果
        """
        self.logger.info("\n" + "=" * 60)
        self.logger.info("替代情感指标检验")
        self.logger.info("=" * 60)

        # 创建替代情感指标
        data = self.create_alternative_sentiments(data)

        # 定义测试对
        tests = [
            ('sentiment_score', 'return_t1', 'Baseline: 平均情感→收益'),
            ('news_volume', 'return_t1', 'Alt1: 新闻数量→收益'),
            ('sentiment_change', 'return_t1', 'Alt2: 情感变化→收益'),
            ('sentiment_extreme', 'return_t1', 'Alt3: 情感极端度→收益'),
        ]

        # 如果有正面新闻占比，也测试
        if 'positive_ratio' in data.columns:
            tests.append(('positive_ratio', 'return_t1', 'Alt4: 正面新闻占比→收益'))

        results = []
        for x_col, y_col, test_name in tests:
            if x_col in data.columns and y_col in data.columns:
                result = self._run_correlation_test(
                    data[x_col], data[y_col], test_name
                )
                results.append(result)

                # 打印结果
                sig_marker = "***" if result['p_value'] < 0.01 else \
                            "**" if result['p_value'] < 0.05 else \
                            "*" if result['p_value'] < 0.1 else ""

                self.logger.info(
                    f"  {test_name:40s}: r={result['correlation']:+.4f}{sig_marker:3s} "
                    f"(p={result['p_value']:.4f}, n={result['n']})"
                )

        results_df = pd.DataFrame(results)

        # 统计显著性一致性
        sig_count = results_df['significant'].sum()
        total_count = len(results_df)

        self.logger.info(f"\n显著性一致性: {sig_count}/{total_count} ({sig_count/total_count*100:.1f}%)")

        return {
            'results': results_df,
            'consistency_rate': sig_count / total_count if total_count > 0 else 0
        }

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        运行完整的稳健性检验

        Args:
            data: 合并数据

        Returns:
            完整的稳健性检验结果字典
        """
        self.logger.info("=" * 60)
        self.logger.info("稳健性检验扩展 (Robustness Tests)")
        self.logger.info("=" * 60)

        # 1. 替代被解释变量检验
        target_results = self.test_alternative_targets(data)

        # 2. 替代情感指标检验
        sentiment_results = self.test_alternative_sentiments(data)

        # 汇总结果
        self.results = {
            'alternative_targets': target_results,
            'alternative_sentiments': sentiment_results,
            'overall_consistency': (
                target_results['consistency_rate'] + sentiment_results['consistency_rate']
            ) / 2
        }

        self.logger.info("\n" + "=" * 60)
        self.logger.info(f"整体一致性: {self.results['overall_consistency']*100:.1f}%")
        self.logger.info("=" * 60)

        return self.results


__all__ = ["RobustnessAnalyzer"]
