"""
统计分析模块 (Statistical Analysis Module)

该模块提供多种统计分析方法，用于研究情感与收益之间的关系。

主要类:
- CorrelationAnalyzer: 相关性分析器
- EventStudyAnalyzer: 事件研究分析器
- LagEffectAnalyzer: 滞后效应分析器

作者: SuZX
"""

import os
import sys
from typing import Dict, List, Optional, Any, Tuple

import pandas as pd
import numpy as np
from scipy import stats

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseAnalyzer, setup_logger
from config import STOCK_POOL


class CorrelationAnalyzer(BaseAnalyzer):
    """
    相关性分析器

    计算情感分数与股票收益之间的相关性，支持整体分析和分组分析。

    Methods:
        analyze(): 执行相关性分析
        analyze_by_stock(): 按股票分组分析
        analyze_by_industry(): 按行业分组分析

    Example:
        >>> analyzer = CorrelationAnalyzer()
        >>> results = analyzer.analyze(merged_data)
        >>> print(analyzer.get_summary())
    """

    def __init__(self):
        """初始化相关性分析器"""
        super().__init__()
        self.logger = setup_logger("CorrelationAnalyzer")

    def _calc_correlation(
        self,
        x: pd.Series,
        y: pd.Series
    ) -> Tuple[float, float, int]:
        """
        计算Pearson相关系数

        Args:
            x (pd.Series): 自变量序列
            y (pd.Series): 因变量序列

        Returns:
            Tuple[float, float, int]: (相关系数, p值, 样本量)
        """
        # 移除缺失值
        valid_mask = x.notna() & y.notna()
        x_valid = x[valid_mask]
        y_valid = y[valid_mask]

        n = len(x_valid)

        if n < 3:
            return np.nan, np.nan, n

        corr, p_value = stats.pearsonr(x_valid, y_valid)

        return corr, p_value, n

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行整体相关性分析

        计算情感分数与T+1收益率的相关性。

        Args:
            data (pd.DataFrame): 合并后的数据，需包含
                'sentiment_score' 和 'return_t1' 列

        Returns:
            Dict[str, Any]: 分析结果字典
        """
        self.logger.info("=" * 60)
        self.logger.info("执行相关性分析")
        self.logger.info("=" * 60)

        # 计算整体相关性
        corr, p_value, n = self._calc_correlation(
            data["sentiment_score"],
            data["return_t1"]
        )

        # 计算残差和拟合值（用于诊断图）
        try:
            import statsmodels.api as sm
            valid_data = data[['sentiment_score', 'return_t1']].dropna()
            X = sm.add_constant(valid_data['sentiment_score'])
            y = valid_data['return_t1']
            model = sm.OLS(y, X).fit()
            residuals = model.resid.values
            fitted_values = model.fittedvalues.values
        except Exception as e:
            self.logger.warning(f"计算残差和拟合值失败: {e}")
            residuals = None
            fitted_values = None

        self.results = {
            "overall_correlation": corr,
            "overall_p_value": p_value,
            "sample_size": n,
            "is_significant": p_value < 0.05 if not np.isnan(p_value) else False,
            "overall": {
                "residuals": residuals,
                "fitted_values": fitted_values
            }
        }

        self.logger.info(f"整体相关系数: {corr:.4f}")
        self.logger.info(f"P值: {p_value:.4f}")
        self.logger.info(f"样本量: {n}")
        self.logger.info(
            f"显著性: {'显著' if self.results['is_significant'] else '不显著'}"
        )

        # 按股票分组分析
        stock_results = self.analyze_by_stock(data)
        self.results["by_stock"] = stock_results

        return self.results

    def analyze_by_stock(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        按股票分组进行相关性分析（含多重检验校正）

        Args:
            data (pd.DataFrame): 输入数据

        Returns:
            pd.DataFrame: 各股票的相关性结果
        """
        self.logger.info("\n按股票分组分析:")
        self.logger.info("-" * 40)

        results = []

        for name in data["name"].unique():
            subset = data[data["name"] == name]

            corr, p_value, n = self._calc_correlation(
                subset["sentiment_score"],
                subset["return_t1"]
            )

            sig = "**" if p_value < 0.05 else ""
            self.logger.info(
                f"  {name}: r={corr:+.4f}, p={p_value:.4f}, n={n} {sig}"
            )

            results.append({
                "name": name,
                "correlation": corr,
                "p_value": p_value,
                "n": n,
                "significant": p_value < 0.05 if not np.isnan(p_value) else False
            })

        df_results = pd.DataFrame(results)

        # 应用Bonferroni多重检验校正
        if len(df_results) > 0:
            from statsmodels.stats.multitest import multipletests
            p_values = df_results["p_value"].values
            valid_mask = ~np.isnan(p_values)

            if valid_mask.sum() > 0:
                # Bonferroni校正
                _, p_corrected_bonf, _, _ = multipletests(
                    p_values[valid_mask],
                    method='bonferroni',
                    alpha=0.05
                )

                # Holm-Bonferroni校正（更强大）
                _, p_corrected_holm, _, _ = multipletests(
                    p_values[valid_mask],
                    method='holm',
                    alpha=0.05
                )

                # 添加校正后的p值
                df_results.loc[valid_mask, "p_bonferroni"] = p_corrected_bonf
                df_results.loc[valid_mask, "p_holm"] = p_corrected_holm
                df_results.loc[valid_mask, "sig_bonferroni"] = p_corrected_bonf < 0.05
                df_results.loc[valid_mask, "sig_holm"] = p_corrected_holm < 0.05

                self.logger.info("\n多重检验校正结果:")
                for _, row in df_results.iterrows():
                    if not np.isnan(row.get("p_bonferroni", np.nan)):
                        bonf_sig = "**" if row["sig_bonferroni"] else ""
                        holm_sig = "**" if row["sig_holm"] else ""
                        self.logger.info(
                            f"  {row['name']}: "
                            f"p_raw={row['p_value']:.4f}, "
                            f"p_bonf={row['p_bonferroni']:.4f}{bonf_sig}, "
                            f"p_holm={row['p_holm']:.4f}{holm_sig}"
                        )

        return df_results

    def analyze_by_industry(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        按行业分组进行相关性分析

        Args:
            data (pd.DataFrame): 输入数据，需包含 'industry' 列

        Returns:
            pd.DataFrame: 各行业的相关性结果
        """
        self.logger.info("\n按行业分组分析:")
        self.logger.info("-" * 40)

        # 添加行业标签
        industry_map = {
            info.name: info.industry
            for info in STOCK_POOL.values()
        }
        data = data.copy()
        data["industry"] = data["name"].map(industry_map)

        results = []

        for industry in data["industry"].unique():
            subset = data[data["industry"] == industry]

            corr, p_value, n = self._calc_correlation(
                subset["sentiment_score"],
                subset["return_t1"]
            )

            sig = "**" if p_value < 0.05 else ""
            self.logger.info(
                f"  {industry}: r={corr:+.4f}, p={p_value:.4f}, n={n} {sig}"
            )

            results.append({
                "industry": industry,
                "correlation": corr,
                "p_value": p_value,
                "n": n
            })

        return pd.DataFrame(results)


class EventStudyAnalyzer(BaseAnalyzer):
    """
    事件研究分析器

    使用事件研究方法分析极端情感事件对股价的影响。

    Methods:
        analyze(): 执行事件研究分析
        calc_car(): 计算累计异常收益

    Example:
        >>> analyzer = EventStudyAnalyzer()
        >>> results = analyzer.analyze(merged_data)
    """

    def __init__(
        self,
        positive_threshold: float = 0.5,
        negative_threshold: float = -0.5
    ):
        """
        初始化事件研究分析器

        Args:
            positive_threshold (float): 正面事件阈值，默认0.5
            negative_threshold (float): 负面事件阈值，默认-0.5
        """
        super().__init__()
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold
        self.logger = setup_logger("EventStudyAnalyzer")

    def _identify_events(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        识别极端情感事件

        Args:
            data (pd.DataFrame): 输入数据

        Returns:
            pd.DataFrame: 标记了事件类型的数据
        """
        data = data.copy()

        # 标记事件类型
        conditions = [
            data["sentiment_score"] > self.positive_threshold,
            data["sentiment_score"] < self.negative_threshold
        ]
        choices = ["利好", "利空"]

        data["event_type"] = np.select(conditions, choices, default="无")

        return data

    def _calculate_caar_with_test(
        self,
        returns: pd.Series,
        event_name: str
    ) -> Dict[str, Any]:
        """
        计算累计平均异常收益 (CAAR) 及其统计检验

        符合 Brown & Warner (1985) 事件研究方法论:
        - AAR (Average Abnormal Return): 所有事件的平均异常收益
        - CAAR: 事件窗口内AAR的累计值（本研究使用单日窗口，故CAAR=AAR）

        Args:
            returns: 各事件的异常收益序列（每个值代表一个独立事件）
            event_name: 事件名称

        Returns:
            CAAR统计结果字典
        """
        if len(returns) < 2:
            return {}

        n = len(returns)  # 事件数量

        # ========================================
        # 核心修复：计算 AAR（平均异常收益），而非简单求和
        # ========================================
        # AAR = (1/N) * Σ AR_i，即所有事件异常收益的平均值
        aar = returns.mean()  # 平均异常收益 (Average Abnormal Return)
        aar_std = returns.std()  # 异常收益的标准差

        # 对于单日事件窗口 [0, +1]，CAAR = AAR
        # 如果是多日窗口如 [-1, +1]，CAAR = Σ AAR_t
        caar = aar  # 单日窗口，CAAR等于AAR

        # ========================================
        # t检验: H0: CAAR = 0 (Brown & Warner 标准检验)
        # ========================================
        # 标准误 = σ(AR) / √N
        se = aar_std / np.sqrt(n)
        t_stat = aar / se if se > 0 else 0
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=n-1))

        # 显著性星号
        sig_stars = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.10 else ""

        return {
            "n_events": n,                    # 事件数量
            "aar": aar,                       # 平均异常收益 (AAR)
            "caar": caar,                     # 累计平均异常收益 (CAAR)
            "aar_std": aar_std,               # 异常收益标准差
            "se": se,                         # 标准误
            "t_stat": t_stat,                 # t统计量
            "p_value": p_value,               # p值
            "significant": p_value < 0.05,    # 是否显著
            "sig_stars": sig_stars            # 显著性星号
        }

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行事件研究分析（增强版：含CAAR和统计检验）

        符合 Brown & Warner (1985) 事件研究方法论。

        Args:
            data (pd.DataFrame): 合并后的数据

        Returns:
            Dict[str, Any]: 分析结果
        """
        self.logger.info("=" * 60)
        self.logger.info("执行事件研究分析（Brown & Warner CAAR方法）")
        self.logger.info("=" * 60)

        # 识别事件
        data = self._identify_events(data)

        # 分析利好事件
        positive_events = data[data["event_type"] == "利好"]
        negative_events = data[data["event_type"] == "利空"]

        self.logger.info(f"利好事件数: {len(positive_events)}")
        self.logger.info(f"利空事件数: {len(negative_events)}")

        # 初始化结果
        results = {
            "positive_count": len(positive_events),
            "negative_count": len(negative_events),
        }

        # === 利好事件分析 ===
        if len(positive_events) > 0:
            pos_returns = positive_events["return_t1"].dropna()
            results["positive_return_t1"] = pos_returns.mean()

            # 计算CAAR及检验（修复后的方法）
            pos_caar_results = self._calculate_caar_with_test(pos_returns, "利好")
            results["positive_caar"] = pos_caar_results

            self.logger.info("\n利好事件分析:")
            self.logger.info(f"  事件数量: {pos_caar_results.get('n_events', 0)}")
            self.logger.info(f"  AAR (平均异常收益): {pos_caar_results.get('aar', 0)*100:+.4f}%")
            self.logger.info(f"  CAAR (累计平均异常收益): {pos_caar_results.get('caar', 0)*100:+.4f}%")
            if pos_caar_results:
                self.logger.info(f"  t统计量: {pos_caar_results['t_stat']:+.4f}")
                self.logger.info(f"  p值: {pos_caar_results['p_value']:.4f}{pos_caar_results['sig_stars']}")
                sig = "**显著**" if pos_caar_results['significant'] else "不显著"
                self.logger.info(f"  显著性: {sig} (α=0.05)")

        # === 利空事件分析 ===
        if len(negative_events) > 0:
            neg_returns = negative_events["return_t1"].dropna()
            results["negative_return_t1"] = neg_returns.mean()

            # 计算CAAR及检验（修复后的方法）
            neg_caar_results = self._calculate_caar_with_test(neg_returns, "利空")
            results["negative_caar"] = neg_caar_results

            self.logger.info("\n利空事件分析:")
            self.logger.info(f"  事件数量: {neg_caar_results.get('n_events', 0)}")
            self.logger.info(f"  AAR (平均异常收益): {neg_caar_results.get('aar', 0)*100:+.4f}%")
            self.logger.info(f"  CAAR (累计平均异常收益): {neg_caar_results.get('caar', 0)*100:+.4f}%")
            if neg_caar_results:
                self.logger.info(f"  t统计量: {neg_caar_results['t_stat']:+.4f}")
                self.logger.info(f"  p值: {neg_caar_results['p_value']:.4f}{neg_caar_results['sig_stars']}")
                sig = "**显著**" if neg_caar_results['significant'] else "不显著"
                self.logger.info(f"  显著性: {sig} (α=0.05)")

        # === 利好vs利空对比检验 ===
        if len(positive_events) > 0 and len(negative_events) > 0:
            pos_returns = positive_events["return_t1"].dropna()
            neg_returns = negative_events["return_t1"].dropna()

            # 双样本t检验
            t_stat, p_value = stats.ttest_ind(pos_returns, neg_returns)
            sig_stars = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.10 else ""
            results["diff_test"] = {
                "t_stat": t_stat,
                "p_value": p_value,
                "significant": p_value < 0.05,
                "sig_stars": sig_stars
            }

            self.logger.info("\n利好vs利空对比检验:")
            self.logger.info(f"  t统计量: {t_stat:+.4f}")
            self.logger.info(f"  p值: {p_value:.4f}{sig_stars}")
            sig = "**显著差异**" if p_value < 0.05 else "无显著差异"
            self.logger.info(f"  结论: {sig}")

        self.results = results
        return self.results


class LagEffectAnalyzer(BaseAnalyzer):
    """
    滞后效应分析器

    分析情感对不同滞后期收益的影响，确定最优预测窗口。

    Methods:
        analyze(): 执行滞后效应分析
        find_optimal_lag(): 找出最优滞后期

    Example:
        >>> analyzer = LagEffectAnalyzer(max_lag=5)
        >>> results = analyzer.analyze(merged_data)
    """

    def __init__(self, max_lag: int = 5):
        """
        初始化滞后效应分析器

        Args:
            max_lag (int): 最大滞后期数，默认5
        """
        super().__init__()
        self.max_lag = max_lag
        self.logger = setup_logger("LagEffectAnalyzer")

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行滞后效应分析

        Args:
            data (pd.DataFrame): 输入数据

        Returns:
            Dict[str, Any]: 分析结果
        """
        self.logger.info("=" * 60)
        self.logger.info("执行滞后效应分析")
        self.logger.info("=" * 60)

        # 构建滞后收益
        data = data.sort_values(["code", "date"]).copy()

        lag_results = []

        for lag in range(1, self.max_lag + 1):
            # 计算滞后收益
            data[f"return_t{lag}"] = data.groupby("code")["return"].shift(-lag)

            # 计算相关性
            valid = data[["sentiment_score", f"return_t{lag}"]].dropna()

            if len(valid) >= 3:
                corr, p_value = stats.pearsonr(
                    valid["sentiment_score"],
                    valid[f"return_t{lag}"]
                )

                sig = "**" if p_value < 0.05 else "*" if p_value < 0.1 else ""
                self.logger.info(
                    f"  T+{lag}: r={corr:+.4f}, p={p_value:.4f}, n={len(valid)} {sig}"
                )

                lag_results.append({
                    "lag": lag,
                    "correlation": corr,
                    "p_value": p_value,
                    "n": len(valid)
                })

        self.results = {
            "lag_effects": pd.DataFrame(lag_results),
            "optimal_lag": self._find_optimal_lag(lag_results)
        }

        return self.results

    def _find_optimal_lag(self, lag_results: List[Dict]) -> int:
        """
        找出最优滞后期（相关性最强）

        Args:
            lag_results (List[Dict]): 各滞后期的分析结果

        Returns:
            int: 最优滞后期
        """
        if not lag_results:
            return 1

        # 找相关性绝对值最大的
        best = max(lag_results, key=lambda x: abs(x["correlation"]))

        self.logger.info(f"\n最优滞后期: T+{best['lag']} (r={best['correlation']:.4f})")

        return best["lag"]


# =============================================================================
# 模块导出
# =============================================================================

__all__ = [
    "CorrelationAnalyzer",
    "EventStudyAnalyzer",
    "LagEffectAnalyzer"
]
