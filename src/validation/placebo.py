"""
Placebo检验模块（安慰剂检验）

通过使用随机生成的"假情感"分数，验证研究结果不是偶然。

作者: SuZX
"""

import os
import sys
from typing import Dict, Any

import pandas as pd
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseAnalyzer, setup_logger


class PlaceboTest(BaseAnalyzer):
    """
    Placebo检验（安慰剂检验）

    使用随机生成的情感分数替代真实情感，检验结果是否仍然显著。
    如果随机情感也显著，说明结果可能是伪相关。

    Methods:
        analyze(): 执行Placebo检验
        generate_placebo_sentiment(): 生成随机情感
        compare_results(): 对比真实与Placebo结果

    Example:
        >>> placebo = PlaceboTest()
        >>> results = placebo.analyze(data, n_permutations=1000)
    """

    def __init__(self, n_permutations: int = 1000):
        """
        初始化Placebo检验

        Args:
            n_permutations: 随机置换次数
        """
        super().__init__()
        self.n_permutations = n_permutations
        self.logger = setup_logger("PlaceboTest")

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行Placebo检验

        Args:
            data: 面板数据，需包含 sentiment_score, return_t1

        Returns:
            Dict: Placebo检验结果
        """
        self.logger.info("=" * 60)
        self.logger.info(f"执行Placebo检验 (置换次数={self.n_permutations})")
        self.logger.info("=" * 60)

        # 1. 真实情感的相关性
        true_corr, true_pval = self._calc_true_correlation(data)

        # 2. Placebo情感相关性分布
        placebo_corrs = self._run_placebo_permutations(data)

        # 3. 计算p值（双尾检验）
        placebo_pval = self._calc_placebo_pvalue(true_corr, placebo_corrs)

        # 4. 结果统计
        self.results = {
            'true_correlation': true_corr,
            'true_pvalue': true_pval,
            'placebo_correlations': placebo_corrs,
            'placebo_mean': placebo_corrs.mean(),
            'placebo_std': placebo_corrs.std(),
            'placebo_pvalue': placebo_pval,
            'n_permutations': self.n_permutations,
            'significant_placebo_ratio': (np.abs(placebo_corrs) > np.abs(true_corr)).mean()
        }

        self._log_summary()

        return self.results

    def _calc_true_correlation(self, data: pd.DataFrame) -> tuple:
        """计算真实情感与收益的相关性"""
        valid_data = data[['sentiment_score', 'return_t1']].dropna()

        if len(valid_data) < 3:
            self.logger.error("样本量不足")
            return np.nan, np.nan

        corr, pval = stats.pearsonr(
            valid_data['sentiment_score'],
            valid_data['return_t1']
        )

        self.logger.info(f"真实情感相关性: r={corr:.4f}, p={pval:.4f}")

        return corr, pval

    def _run_placebo_permutations(self, data: pd.DataFrame) -> np.ndarray:
        """
        运行Placebo置换实验

        对真实情感进行随机打乱（破坏时间顺序），生成Placebo相关性分布
        """
        self.logger.info(f"\n运行{self.n_permutations}次Placebo置换...")

        valid_data = data[['sentiment_score', 'return_t1']].dropna()
        sentiment = valid_data['sentiment_score'].values
        returns = valid_data['return_t1'].values

        placebo_corrs = []
        np.random.seed(42)

        for _ in range(self.n_permutations):
            # 随机打乱情感顺序
            shuffled_sentiment = np.random.permutation(sentiment)

            # 计算相关性
            corr, _ = stats.pearsonr(shuffled_sentiment, returns)
            placebo_corrs.append(corr)

        return np.array(placebo_corrs)

    def _calc_placebo_pvalue(self, true_corr: float, placebo_corrs: np.ndarray) -> float:
        """
        计算Placebo p值

        p值 = (比真实相关性更极端的Placebo次数 + 1) / (总次数 + 1)
        """
        n_more_extreme = np.sum(np.abs(placebo_corrs) >= np.abs(true_corr))
        p_value = (n_more_extreme + 1) / (len(placebo_corrs) + 1)

        return p_value

    def _log_summary(self):
        """输出总结"""
        if not self.results:
            return

        self.logger.info("\n" + "=" * 60)
        self.logger.info("Placebo检验总结")
        self.logger.info("=" * 60)

        self.logger.info(f"真实相关性: {self.results['true_correlation']:.4f}")
        self.logger.info(f"Placebo平均相关性: {self.results['placebo_mean']:.4f}")
        self.logger.info(f"Placebo标准差: {self.results['placebo_std']:.4f}")
        self.logger.info(f"Placebo p值: {self.results['placebo_pvalue']:.4f}")
        self.logger.info(f"比真实更极端的Placebo比例: {self.results['significant_placebo_ratio']*100:.2f}%")

        if self.results['placebo_pvalue'] < 0.05:
            self.logger.warning("\n⚠️ 警告：Placebo检验显著，结果可能是伪相关")
        else:
            self.logger.info("\n✓ Placebo检验通过，真实情感效应显著")


class InteractionAnalyzer(BaseAnalyzer):
    """
    交互效应分析器

    分析情感与其他变量（如波动率、新闻量）的交互效应

    Example:
        >>> analyzer = InteractionAnalyzer()
        >>> results = analyzer.analyze(data, interaction_var='volatility')
    """

    def __init__(self):
        super().__init__()
        self.logger = setup_logger("InteractionAnalyzer")

    def analyze(
        self,
        data: pd.DataFrame,
        interaction_var: str = 'volatility'
    ) -> Dict[str, Any]:
        """
        分析情感与交互变量的交互效应

        Args:
            data: 面板数据
            interaction_var: 交互变量（如'volatility', 'news_count'）

        Returns:
            Dict: 交互效应分析结果
        """
        self.logger.info("=" * 60)
        self.logger.info(f"交互效应分析: sentiment × {interaction_var}")
        self.logger.info("=" * 60)

        # 按交互变量分组
        if interaction_var not in data.columns:
            self.logger.error(f"缺少交互变量: {interaction_var}")
            return {}

        # 将交互变量分为高/低两组
        median_val = data[interaction_var].median()
        data = data.copy()
        data['high_interaction'] = data[interaction_var] > median_val

        # 分组相关性分析
        high_group = data[data['high_interaction'] == True]
        low_group = data[data['high_interaction'] == False]

        high_corr, high_pval = self._calc_correlation(high_group)
        low_corr, low_pval = self._calc_correlation(low_group)

        # 交互效应检验（差异显著性）
        diff = high_corr - low_corr
        z_stat = diff / np.sqrt(1/len(high_group) + 1/len(low_group))
        interaction_pval = 2 * (1 - stats.norm.cdf(abs(z_stat)))

        self.results = {
            'interaction_var': interaction_var,
            'high_group': {
                'correlation': high_corr,
                'p_value': high_pval,
                'n': len(high_group)
            },
            'low_group': {
                'correlation': low_corr,
                'p_value': low_pval,
                'n': len(low_group)
            },
            'interaction_effect': diff,
            'interaction_pvalue': interaction_pval,
            'significant_interaction': interaction_pval < 0.05
        }

        self._log_summary()

        return self.results

    def _calc_correlation(self, data: pd.DataFrame) -> tuple:
        """计算相关性"""
        valid_data = data[['sentiment_score', 'return_t1']].dropna()

        if len(valid_data) < 3:
            return np.nan, np.nan

        return stats.pearsonr(
            valid_data['sentiment_score'],
            valid_data['return_t1']
        )

    def _log_summary(self):
        """输出总结"""
        if not self.results:
            return

        self.logger.info(f"\n高{self.results['interaction_var']}组:")
        self.logger.info(f"  相关性: {self.results['high_group']['correlation']:.4f}")
        self.logger.info(f"  p值: {self.results['high_group']['p_value']:.4f}")
        self.logger.info(f"  样本量: {self.results['high_group']['n']}")

        self.logger.info(f"\n低{self.results['interaction_var']}组:")
        self.logger.info(f"  相关性: {self.results['low_group']['correlation']:.4f}")
        self.logger.info(f"  p值: {self.results['low_group']['p_value']:.4f}")
        self.logger.info(f"  样本量: {self.results['low_group']['n']}")

        self.logger.info(f"\n交互效应检验:")
        self.logger.info(f"  差异: {self.results['interaction_effect']:.4f}")
        self.logger.info(f"  p值: {self.results['interaction_pvalue']:.4f}")

        if self.results['significant_interaction']:
            self.logger.info("  ✓ 交互效应显著")
        else:
            self.logger.info("  交互效应不显著")


__all__ = ['PlaceboTest', 'InteractionAnalyzer']
