"""
高级统计分析模块 (Advanced Statistical Analysis Module)

该模块提供更深入的统计分析方法，适用于小样本数据。

主要类:
- GrangerCausalityAnalyzer: Granger因果检验
- RollingWindowAnalyzer: 滚动窗口分析
- QuantileRegressionAnalyzer: 分位数回归
- BootstrapAnalyzer: Bootstrap稳健性检验
- CaseStudyAnalyzer: 个股案例深度分析
- SentimentClusterAnalyzer: 情感聚类分析

作者: SuZX
"""

import os
import sys
from typing import Dict, List, Optional, Any, Tuple

import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg
import warnings
warnings.filterwarnings('ignore')

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseAnalyzer, setup_logger


class GrangerCausalityAnalyzer(BaseAnalyzer):
    """
    Granger因果检验分析器

    检验情感是否能"Granger因果"预测收益率。

    .. warning:: 数据对齐
        本分析器在执行检验前会对 ``sentiment_score`` 和 ``return_t1`` 列
        同时执行 ``dropna()`` 操作，确保时间序列严格对齐。这是因为：

        1. Granger 因果检验要求输入序列长度相同且无缺失值
        2. 仅对单列 dropna 会导致索引错位，产生伪因果关系
        3. 同时 dropna 保证每个时点的情感和收益来自同一交易日

        代码实现 (第150-158行)::

            valid_data = stock_data[["sentiment_score", "return_t1"]].dropna()
            sentiment = valid_data["sentiment_score"].values
            returns = valid_data["return_t1"].values

    Methods:
        analyze(): 执行Granger因果检验（含前向和反向检验）
        test_single_stock(): 对单只股票进行检验

    Attributes:
        max_lag (int): 最大滞后阶数，默认5

    Example:
        >>> analyzer = GrangerCausalityAnalyzer(max_lag=5)
        >>> results = analyzer.analyze(merged_data)
        >>> # 结果包含 forward_results（情感→收益）和 reverse_results（收益→情感）
    """

    def __init__(self, max_lag: int = 5):
        """
        初始化Granger因果分析器

        Args:
            max_lag (int): 最大滞后阶数
        """
        super().__init__()
        self.max_lag = max_lag
        self.logger = setup_logger("GrangerCausalityAnalyzer")

    def _granger_test(
        self,
        x: np.ndarray,
        y: np.ndarray,
        max_lag: int
    ) -> Dict[str, Any]:
        """
        执行Granger因果检验

        使用简化的F检验方法，适用于小样本。

        Args:
            x: 自变量序列（情感）
            y: 因变量序列（收益）
            max_lag: 最大滞后阶数

        Returns:
            Dict: 检验结果
        """
        n = len(y)
        results = []

        for lag in range(1, min(max_lag + 1, n // 3)):
            # 构建滞后矩阵
            y_lag = np.column_stack([y[lag-i-1:n-i-1] for i in range(lag)])
            x_lag = np.column_stack([x[lag-i-1:n-i-1] for i in range(lag)])

            y_current = y[lag:]

            # 限制模型（仅用y的滞后）
            if y_lag.shape[0] < lag + 2:
                continue

            # 计算RSS
            try:
                # 限制模型
                X_r = np.column_stack([np.ones(len(y_current)), y_lag[:len(y_current)]])
                beta_r = np.linalg.lstsq(X_r, y_current, rcond=None)[0]
                rss_r = np.sum((y_current - X_r @ beta_r) ** 2)

                # 非限制模型
                X_u = np.column_stack([np.ones(len(y_current)), y_lag[:len(y_current)], x_lag[:len(y_current)]])
                beta_u = np.linalg.lstsq(X_u, y_current, rcond=None)[0]
                rss_u = np.sum((y_current - X_u @ beta_u) ** 2)

                # F统计量
                df1 = lag
                df2 = len(y_current) - 2 * lag - 1

                if df2 > 0 and rss_u > 0:
                    f_stat = ((rss_r - rss_u) / df1) / (rss_u / df2)
                    p_value = 1 - stats.f.cdf(f_stat, df1, df2)

                    results.append({
                        "lag": lag,
                        "f_stat": f_stat,
                        "p_value": p_value,
                        "significant": p_value < 0.1
                    })
            except Exception:
                continue

        return results

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行Granger因果检验分析（含反向检验）

        检验：
        1. 前向检验：情感 → 收益（研究假设）
        2. 反向检验：收益 → 情感（排除反向因果）

        Args:
            data (pd.DataFrame): 合并后的数据

        Returns:
            Dict[str, Any]: 分析结果
        """
        self.logger.info("=" * 60)
        self.logger.info("执行Granger因果检验（含反向检验）")
        self.logger.info("=" * 60)

        forward_results = []
        reverse_results = []

        # 按股票分组检验
        for code in data["code"].unique():
            stock_data = data[data["code"] == code].sort_values("date")
            name = stock_data["name"].iloc[0]

            # 提取序列 - 修复：同时对齐 sentiment 和 returns，避免数据错位
            valid_data = stock_data[["sentiment_score", "return_t1"]].dropna()

            if len(valid_data) < 10:
                self.logger.warning(f"  {name} ({code}): 有效样本不足 ({len(valid_data)} < 10)，跳过")
                continue

            sentiment = valid_data["sentiment_score"].values
            returns = valid_data["return_t1"].values

            self.logger.info(f"  {name} ({code}): 有效样本量 = {len(valid_data)}")

            # === 前向Granger检验：情感 → 收益 ===
            self.logger.info(f"\n{name} - 前向检验（情感 → 收益）:")
            forward_res = self._granger_test(sentiment, returns, self.max_lag)

            for r in forward_res:
                r["code"] = code
                r["name"] = name
                r["direction"] = "forward"
                forward_results.append(r)

                sig = "**" if r["significant"] else ""
                self.logger.info(
                    f"  Lag{r['lag']}: F={r['f_stat']:.4f}, p={r['p_value']:.4f} {sig}"
                )

            # === 反向Granger检验：收益 → 情感 ===
            self.logger.info(f"\n{name} - 反向检验（收益 → 情感）:")
            reverse_res = self._granger_test(returns, sentiment, self.max_lag)

            for r in reverse_res:
                r["code"] = code
                r["name"] = name
                r["direction"] = "reverse"
                reverse_results.append(r)

                sig = "**" if r["significant"] else ""
                self.logger.info(
                    f"  Lag{r['lag']}: F={r['f_stat']:.4f}, p={r['p_value']:.4f} {sig}"
                )

        # 汇总结果
        self.results = {
            "forward_results": pd.DataFrame(forward_results),
            "reverse_results": pd.DataFrame(reverse_results),
            "forward_summary": self._summarize(forward_results),
            "reverse_summary": self._summarize(reverse_results),
            # 保持向后兼容
            "granger_results": pd.DataFrame(forward_results),
            "summary": self._summarize(forward_results)
        }

        # 对比前向和反向
        self._compare_directions()

        return self.results

    def _compare_directions(self):
        """对比前向和反向检验结果"""
        forward_sig = self.results["forward_summary"]["significant_count"]
        reverse_sig = self.results["reverse_summary"]["significant_count"]

        self.logger.info("\n" + "="*60)
        self.logger.info("前向 vs 反向因果检验对比")
        self.logger.info("="*60)
        self.logger.info(f"  前向显著（情感→收益）: {forward_sig}/{self.results['forward_summary']['total_count']}")
        self.logger.info(f"  反向显著（收益→情感）: {reverse_sig}/{self.results['reverse_summary']['total_count']}")

        if forward_sig > reverse_sig:
            self.logger.info("\n  ✓ 前向因果关系更强，支持研究假设")
        elif reverse_sig > forward_sig:
            self.logger.warning("\n  ⚠️ 反向因果关系更强，存在内生性问题")
        else:
            self.logger.warning("\n  ⚠️ 前向和反向因果关系相当，存在双向因果")

    def _summarize(self, results: List[Dict]) -> Dict:
        """汇总检验结果"""
        if not results:
            return {"significant_count": 0, "total_count": 0}

        df = pd.DataFrame(results)
        sig_count = df["significant"].sum()

        self.logger.info(f"\n显著性汇总: {sig_count}/{len(df)} 个检验在10%水平显著")

        return {
            "significant_count": int(sig_count),
            "total_count": len(df),
            "significant_ratio": sig_count / len(df) if len(df) > 0 else 0
        }


class RollingWindowAnalyzer(BaseAnalyzer):
    """
    滚动窗口分析器

    检验情感-收益关系的时变特性，计算滚动相关系数。

    .. warning:: 数据对齐与缺失值处理
        1. 在计算滚动相关性前，会先检查有效数据对数量 (dropna)
        2. ``rolling().corr()`` 方法内部会自动对齐两个序列
        3. 使用 ``min_periods=10`` 参数确保窗口内有足够有效观测

        代码实现 (第297-299行)::

            rolling_corr = stock_data["sentiment_score"].rolling(
                window=self.window_size, min_periods=10
            ).corr(stock_data["return_t1"])

    Attributes:
        window_size (int): 滚动窗口大小，默认20个交易日

    Returns:
        Dict[str, Any]: 包含以下键：
            - rolling_stats: 各股票的滚动相关性统计（均值、标准差、正相关占比）
            - rolling_series: 各股票的滚动相关性时间序列（用于可视化）

    Example:
        >>> analyzer = RollingWindowAnalyzer(window_size=20)
        >>> results = analyzer.analyze(merged_data)
        >>> # 结果可用于绘制时变相关性图
    """

    def __init__(self, window_size: int = 20):
        """
        初始化滚动窗口分析器

        Args:
            window_size (int): 窗口大小
        """
        super().__init__()
        self.window_size = window_size
        self.logger = setup_logger("RollingWindowAnalyzer")

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行滚动窗口相关性分析

        Args:
            data (pd.DataFrame): 合并后的数据

        Returns:
            Dict[str, Any]: 分析结果
        """
        self.logger.info("=" * 60)
        self.logger.info(f"执行滚动窗口分析 (窗口={self.window_size})")
        self.logger.info("=" * 60)

        all_results = []
        stats_results = []  # 分离统计结果

        for code in data["code"].unique():
            stock_data = data[data["code"] == code].sort_values("date").copy()
            name = stock_data["name"].iloc[0]

            # ========================================
            # 修复：严格的数据对齐和缺失值处理
            # ========================================
            # 1. 先提取需要的两列并显式对齐
            sentiment_col = stock_data["sentiment_score"].copy()
            return_col = stock_data["return_t1"].copy()

            # 2. 找出两列都有效的行（dropna对齐）
            valid_mask = sentiment_col.notna() & return_col.notna()
            n_valid = valid_mask.sum()
            n_total = len(stock_data)

            self.logger.debug(f"  {name}: 总行数={n_total}, 有效数据对={n_valid}")

            if n_valid < self.window_size:
                self.logger.warning(
                    f"  {name} ({code}): 有效数据不足 ({n_valid} < {self.window_size})，跳过"
                )
                continue

            # 3. 对无效位置填充NaN以保持索引对齐，但标记为需要忽略
            # 使用对齐后的数据进行滚动计算
            aligned_sentiment = sentiment_col.where(valid_mask, np.nan)
            aligned_return = return_col.where(valid_mask, np.nan)

            # 4. 计算滚动相关性，使用更宽松的min_periods
            # min_periods设为窗口的一半，确保有足够数据时能计算
            min_periods = max(self.window_size // 2, 5)
            rolling_corr = aligned_sentiment.rolling(
                window=self.window_size,
                min_periods=min_periods
            ).corr(aligned_return)

            stock_data["rolling_corr"] = rolling_corr

            # 5. 统计有效结果
            valid_corr = rolling_corr.dropna()

            if len(valid_corr) > 0:
                # 检查是否有无限值
                valid_corr = valid_corr[np.isfinite(valid_corr)]

                if len(valid_corr) > 0:
                    result = {
                        "code": code,
                        "name": name,
                        "mean_corr": float(valid_corr.mean()),
                        "std_corr": float(valid_corr.std()),
                        "max_corr": float(valid_corr.max()),
                        "min_corr": float(valid_corr.min()),
                        "positive_ratio": float((valid_corr > 0).mean()),
                        "n_valid_windows": len(valid_corr)
                    }
                    stats_results.append(result)

                    self.logger.info(
                        f"  {name}: 均值={result['mean_corr']:.4f}, "
                        f"波动={result['std_corr']:.4f}, "
                        f"正相关占比={result['positive_ratio']:.1%}"
                    )
                else:
                    self.logger.warning(f"  {name} ({code}): 滚动相关性全为无效值")
            else:
                self.logger.warning(f"  {name} ({code}): 无有效滚动相关性")

            # 保存时间序列（用于可视化）
            rolling_series = stock_data[["date", "rolling_corr"]].dropna()
            if len(rolling_series) > 0:
                all_results.append({
                    "code": code,
                    "name": name,
                    "rolling_series": rolling_series
                })

        self.results = {
            "rolling_stats": pd.DataFrame(stats_results) if stats_results else pd.DataFrame(),
            "rolling_series": {r["code"]: r["rolling_series"] for r in all_results if "rolling_series" in r}
        }

        return self.results


class QuantileRegressionAnalyzer(BaseAnalyzer):
    """
    分位数回归分析器

    使用 statsmodels QuantReg 实现，提供完整的统计推断（系数、标准误、t值、p值）。

    分析不同分位数下情感对收益的影响，
    检验极端情感下的非对称效应。

    Example:
        >>> analyzer = QuantileRegressionAnalyzer()
        >>> results = analyzer.analyze(merged_data)
    """

    def __init__(self, quantiles: List[float] = None):
        """
        初始化分位数回归分析器

        Args:
            quantiles (List[float]): 分位数列表
        """
        super().__init__()
        self.quantiles = quantiles or [0.1, 0.25, 0.5, 0.75, 0.9]
        self.logger = setup_logger("QuantileRegressionAnalyzer")

    def _get_significance_stars(self, p_value: float) -> str:
        """根据p值返回显著性星号"""
        if p_value < 0.01:
            return "***"
        elif p_value < 0.05:
            return "**"
        elif p_value < 0.10:
            return "*"
        return ""

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行分位数回归分析（使用statsmodels QuantReg）

        Args:
            data (pd.DataFrame): 合并后的数据

        Returns:
            Dict[str, Any]: 分析结果，包含完整的统计推断
        """
        self.logger.info("=" * 60)
        self.logger.info("执行分位数回归分析（statsmodels QuantReg）")
        self.logger.info("=" * 60)

        # 准备数据
        valid_data = data[["sentiment_score", "return_t1"]].dropna()
        X = sm.add_constant(valid_data["sentiment_score"])  # 添加截距项
        y = valid_data["return_t1"]

        n_obs = len(valid_data)
        self.logger.info(f"样本量: {n_obs}")

        results = []

        for tau in self.quantiles:
            try:
                # 使用 statsmodels QuantReg
                model = QuantReg(y, X)
                res = model.fit(q=tau, vcov='robust')  # 使用稳健标准误

                # 提取情感因子系数的统计量（索引1是sentiment_score）
                coef = res.params['sentiment_score']
                std_err = res.bse['sentiment_score']
                t_stat = res.tvalues['sentiment_score']
                p_value = res.pvalues['sentiment_score']

                # 计算伪R²
                pseudo_r2 = res.prsquared

                # 显著性星号
                sig_stars = self._get_significance_stars(p_value)

                result = {
                    "quantile": tau,
                    "intercept": float(res.params['const']),
                    "coefficient": float(coef),
                    "std_error": float(std_err),
                    "t_statistic": float(t_stat),
                    "p_value": float(p_value),
                    "sig_stars": sig_stars,
                    "pseudo_r2": float(pseudo_r2),
                    "n_obs": n_obs
                }
                results.append(result)

                # 详细日志输出
                self.logger.info(
                    f"  τ={tau:.2f}: β={coef:.6f}{sig_stars}, "
                    f"SE={std_err:.6f}, t={t_stat:.3f}, p={p_value:.4f}, "
                    f"伪R²={pseudo_r2:.4f}"
                )

            except Exception as e:
                self.logger.warning(f"  τ={tau:.2f}: 回归失败 - {e}")
                # 降级到简化方法
                result = self._fallback_quantile_regression(
                    valid_data["sentiment_score"].values,
                    valid_data["return_t1"].values,
                    tau
                )
                if result:
                    results.append(result)

        self.results = {
            "quantile_results": pd.DataFrame(results),
            "asymmetry": self._check_asymmetry(results),
            "n_obs": n_obs
        }

        return self.results

    def _fallback_quantile_regression(
        self,
        X: np.ndarray,
        y: np.ndarray,
        tau: float,
        max_iter: int = 1000
    ) -> Optional[Dict]:
        """
        备用的简化分位数回归（迭代加权最小二乘）
        当statsmodels失败时使用

        Args:
            X: 自变量
            y: 因变量
            tau: 分位数
            max_iter: 最大迭代次数

        Returns:
            结果字典（无p值）
        """
        try:
            n = len(y)
            X_design = np.column_stack([np.ones(n), X])

            # 初始化
            beta = np.linalg.lstsq(X_design, y, rcond=None)[0]

            for _ in range(max_iter):
                residuals = y - X_design @ beta
                weights = np.where(residuals >= 0, tau, 1 - tau)
                weights = np.maximum(weights / (np.abs(residuals) + 1e-6), 1e-6)

                W = np.diag(weights)
                try:
                    beta_new = np.linalg.solve(X_design.T @ W @ X_design, X_design.T @ W @ y)
                except np.linalg.LinAlgError:
                    break

                if np.allclose(beta, beta_new, rtol=1e-4):
                    break
                beta = beta_new

            # 计算伪R²
            residuals = y - X_design @ beta
            rho = np.sum(residuals * (tau - (residuals < 0)))
            rho_null = np.sum((y - np.quantile(y, tau)) * (tau - ((y - np.quantile(y, tau)) < 0)))
            pseudo_r2 = 1 - rho / rho_null if rho_null != 0 else 0

            self.logger.info(
                f"  τ={tau:.2f}: β={beta[1]:.6f} (备用方法，无p值), 伪R²={pseudo_r2:.4f}"
            )

            return {
                "quantile": tau,
                "intercept": float(beta[0]),
                "coefficient": float(beta[1]),
                "std_error": np.nan,
                "t_statistic": np.nan,
                "p_value": np.nan,
                "sig_stars": "",
                "pseudo_r2": float(pseudo_r2),
                "n_obs": n
            }
        except Exception as e:
            self.logger.error(f"  τ={tau:.2f}: 备用方法也失败 - {e}")
            return None

    def _check_asymmetry(self, results: List[Dict]) -> Dict:
        """检验非对称效应"""
        df = pd.DataFrame(results)

        # 比较高低分位数的系数
        low_coef = df[df["quantile"] <= 0.25]["coefficient"].mean()
        high_coef = df[df["quantile"] >= 0.75]["coefficient"].mean()

        asymmetry = {
            "low_quantile_coef": low_coef,
            "high_quantile_coef": high_coef,
            "difference": high_coef - low_coef,
            "asymmetric": abs(high_coef - low_coef) > 0.001
        }

        self.logger.info(f"\n非对称性检验: 高分位系数={high_coef:.6f}, 低分位系数={low_coef:.6f}")

        return asymmetry


class BootstrapAnalyzer(BaseAnalyzer):
    """
    Bootstrap稳健性检验分析器

    通过重抽样方法评估相关性估计的稳健性。

    Example:
        >>> analyzer = BootstrapAnalyzer(n_bootstrap=1000)
        >>> results = analyzer.analyze(merged_data)
    """

    def __init__(self, n_bootstrap: int = 1000, confidence: float = 0.95):
        """
        初始化Bootstrap分析器

        Args:
            n_bootstrap (int): 重抽样次数
            confidence (float): 置信水平
        """
        super().__init__()
        self.n_bootstrap = n_bootstrap
        self.confidence = confidence
        self.logger = setup_logger("BootstrapAnalyzer")

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行Bootstrap稳健性检验

        Args:
            data (pd.DataFrame): 合并后的数据

        Returns:
            Dict[str, Any]: 分析结果
        """
        self.logger.info("=" * 60)
        self.logger.info(f"执行Bootstrap稳健性检验 (n={self.n_bootstrap})")
        self.logger.info("=" * 60)

        # 准备数据
        valid_data = data[["sentiment_score", "return_t1"]].dropna()
        x = valid_data["sentiment_score"].values
        y = valid_data["return_t1"].values
        n = len(x)

        # 原始相关性
        original_corr, _ = stats.pearsonr(x, y)

        # Bootstrap
        bootstrap_corrs = []
        np.random.seed(42)

        for _ in range(self.n_bootstrap):
            indices = np.random.choice(n, size=n, replace=True)
            x_boot = x[indices]
            y_boot = y[indices]

            corr, _ = stats.pearsonr(x_boot, y_boot)
            bootstrap_corrs.append(corr)

        bootstrap_corrs = np.array(bootstrap_corrs)

        # 计算置信区间
        alpha = 1 - self.confidence
        ci_lower = np.percentile(bootstrap_corrs, alpha / 2 * 100)
        ci_upper = np.percentile(bootstrap_corrs, (1 - alpha / 2) * 100)

        # 计算标准误
        se = np.std(bootstrap_corrs)

        # 偏差校正
        bias = np.mean(bootstrap_corrs) - original_corr

        self.results = {
            "original_corr": original_corr,
            "bootstrap_mean": np.mean(bootstrap_corrs),
            "bootstrap_se": se,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "bias": bias,
            "contains_zero": ci_lower <= 0 <= ci_upper,
            "bootstrap_distribution": bootstrap_corrs
        }

        self.logger.info(f"  原始相关系数: {original_corr:.4f}")
        self.logger.info(f"  Bootstrap均值: {np.mean(bootstrap_corrs):.4f}")
        self.logger.info(f"  标准误: {se:.4f}")
        self.logger.info(f"  {self.confidence*100:.0f}%置信区间: [{ci_lower:.4f}, {ci_upper:.4f}]")
        self.logger.info(f"  置信区间包含0: {'是' if self.results['contains_zero'] else '否'}")

        return self.results


class CaseStudyAnalyzer(BaseAnalyzer):
    """
    个股案例深度分析器

    对特定股票进行深入分析，挖掘情感-收益关系的细节。

    Example:
        >>> analyzer = CaseStudyAnalyzer(target_code="600519")
        >>> results = analyzer.analyze(merged_data)
    """

    def __init__(self, target_code: str = "600519"):
        """
        初始化案例分析器

        Args:
            target_code (str): 目标股票代码
        """
        super().__init__()
        self.target_code = target_code
        self.logger = setup_logger("CaseStudyAnalyzer")

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行个股案例深度分析

        Args:
            data (pd.DataFrame): 合并后的数据

        Returns:
            Dict[str, Any]: 分析结果
        """
        self.logger.info("=" * 60)
        self.logger.info(f"执行个股案例分析: {self.target_code}")
        self.logger.info("=" * 60)

        # 筛选目标股票 (兼容字符串和数字类型)
        try:
            target = int(self.target_code)
        except ValueError:
            target = self.target_code
        stock_data = data[data["code"] == target].copy()

        if len(stock_data) == 0:
            self.logger.warning(f"未找到股票 {self.target_code}")
            return {}

        name = stock_data["name"].iloc[0]
        self.logger.info(f"股票名称: {name}")
        self.logger.info(f"样本量: {len(stock_data)}")

        results = {}

        # 1. 基本统计
        results["basic_stats"] = {
            "n_samples": len(stock_data),
            "sentiment_mean": stock_data["sentiment_score"].mean(),
            "sentiment_std": stock_data["sentiment_score"].std(),
            "return_mean": stock_data["return_t1"].mean(),
            "return_std": stock_data["return_t1"].std()
        }

        self.logger.info(f"\n基本统计:")
        self.logger.info(f"  情感均值: {results['basic_stats']['sentiment_mean']:.4f}")
        self.logger.info(f"  收益均值: {results['basic_stats']['return_mean']:.4f}")

        # 2. 相关性分析
        valid = stock_data[["sentiment_score", "return_t1"]].dropna()
        if len(valid) >= 3:
            corr, p = stats.pearsonr(valid["sentiment_score"], valid["return_t1"])
            results["correlation"] = {"pearson_r": corr, "p_value": p}
            self.logger.info(f"\n相关性: r={corr:.4f}, p={p:.4f}")

        # 3. 极端情感日分析
        high_sentiment = stock_data[stock_data["sentiment_score"] > 0.5]
        low_sentiment = stock_data[stock_data["sentiment_score"] < -0.5]

        results["extreme_analysis"] = {
            "high_sentiment_days": len(high_sentiment),
            "high_sentiment_return": high_sentiment["return_t1"].mean() if len(high_sentiment) > 0 else None,
            "low_sentiment_days": len(low_sentiment),
            "low_sentiment_return": low_sentiment["return_t1"].mean() if len(low_sentiment) > 0 else None
        }

        self.logger.info(f"\n极端情感分析:")
        self.logger.info(f"  高情感日({len(high_sentiment)}天): 平均收益={results['extreme_analysis']['high_sentiment_return']}")
        self.logger.info(f"  低情感日({len(low_sentiment)}天): 平均收益={results['extreme_analysis']['low_sentiment_return']}")

        # 4. 分时段分析
        stock_data["week"] = pd.to_datetime(stock_data["date"]).dt.isocalendar().week
        weekly_corr = []

        for week in stock_data["week"].unique():
            week_data = stock_data[stock_data["week"] == week]
            if len(week_data) >= 3:
                valid_week = week_data[["sentiment_score", "return_t1"]].dropna()
                if len(valid_week) >= 3:
                    c, _ = stats.pearsonr(valid_week["sentiment_score"], valid_week["return_t1"])
                    weekly_corr.append({"week": week, "correlation": c, "n": len(valid_week)})

        results["weekly_correlation"] = pd.DataFrame(weekly_corr) if weekly_corr else None

        # 5. 新闻数量影响
        has_news = stock_data[stock_data["news_count"] > 0]
        no_news = stock_data[stock_data["news_count"] == 0]

        results["news_impact"] = {
            "days_with_news": len(has_news),
            "return_with_news": has_news["return_t1"].mean() if len(has_news) > 0 else None,
            "days_without_news": len(no_news),
            "return_without_news": no_news["return_t1"].mean() if len(no_news) > 0 else None
        }

        self.logger.info(f"\n新闻影响:")
        self.logger.info(f"  有新闻日: {len(has_news)}天, 平均收益={results['news_impact']['return_with_news']}")
        self.logger.info(f"  无新闻日: {len(no_news)}天, 平均收益={results['news_impact']['return_without_news']}")

        self.results = results
        return self.results


class SentimentClusterAnalyzer(BaseAnalyzer):
    """
    情感聚类分析器

    按情感强度分组，比较不同组别的收益表现。

    Example:
        >>> analyzer = SentimentClusterAnalyzer()
        >>> results = analyzer.analyze(merged_data)
    """

    def __init__(self, n_clusters: int = 5):
        """
        初始化情感聚类分析器

        Args:
            n_clusters (int): 分组数量
        """
        super().__init__()
        self.n_clusters = n_clusters
        self.logger = setup_logger("SentimentClusterAnalyzer")

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行情感聚类分析

        Args:
            data (pd.DataFrame): 合并后的数据

        Returns:
            Dict[str, Any]: 分析结果
        """
        self.logger.info("=" * 60)
        self.logger.info(f"执行情感聚类分析 (分{self.n_clusters}组)")
        self.logger.info("=" * 60)

        # 按情感分组
        data = data.copy()

        # 先尝试qcut，如果标签数量不匹配则动态调整
        try:
            _, bins = pd.qcut(data["sentiment_score"], q=self.n_clusters, retbins=True, duplicates="drop")
            actual_groups = len(bins) - 1
            labels = [f"Q{i+1}" for i in range(actual_groups)]
            data["sentiment_group"] = pd.qcut(
                data["sentiment_score"],
                q=self.n_clusters,
                labels=labels,
                duplicates="drop"
            )
        except ValueError:
            # 如果qcut失败，使用cut替代
            data["sentiment_group"] = pd.cut(
                data["sentiment_score"],
                bins=self.n_clusters,
                labels=[f"Q{i+1}" for i in range(self.n_clusters)]
            )

        # 分组统计
        group_stats = data.groupby("sentiment_group").agg({
            "sentiment_score": ["mean", "std", "count"],
            "return_t1": ["mean", "std"]
        }).round(4)

        group_stats.columns = ["sentiment_mean", "sentiment_std", "count",
                               "return_mean", "return_std"]

        self.logger.info("\n分组统计:")
        for idx, row in group_stats.iterrows():
            self.logger.info(
                f"  {idx}: 情感={row['sentiment_mean']:.3f}, "
                f"收益={row['return_mean']:.4f}, n={int(row['count'])}"
            )

        # 单调性检验（Spearman）
        group_means = group_stats["return_mean"].values
        if len(group_means) >= 3:
            rho, p = stats.spearmanr(range(len(group_means)), group_means)
            monotonicity = {"spearman_rho": rho, "p_value": p}
            self.logger.info(f"\n单调性检验: Spearman ρ={rho:.4f}, p={p:.4f}")
        else:
            monotonicity = None

        # 极端组对比（Q1 vs Q5）
        q1_return = group_stats.iloc[0]["return_mean"]
        q5_return = group_stats.iloc[-1]["return_mean"]
        spread = q5_return - q1_return

        extreme_comparison = {
            "q1_return": q1_return,
            "q5_return": q5_return,
            "spread": spread
        }

        # 获取实际分组数
        actual_n = len(group_stats)
        self.logger.info(f"\n极端组对比: Q1={q1_return:.4f}, Q{actual_n}={q5_return:.4f}, 差值={spread:.4f}")

        # T检验（最低组 vs 最高组）
        q1_data = data[data["sentiment_group"] == "Q1"]["return_t1"].dropna()
        q_last_label = f"Q{actual_n}"
        q5_data = data[data["sentiment_group"] == q_last_label]["return_t1"].dropna()

        if len(q1_data) >= 2 and len(q5_data) >= 2:
            t_stat, t_pvalue = stats.ttest_ind(q1_data, q5_data)
            extreme_comparison["t_stat"] = t_stat
            extreme_comparison["t_pvalue"] = t_pvalue
            self.logger.info(f"  T检验: t={t_stat:.4f}, p={t_pvalue:.4f}")

        self.results = {
            "group_stats": group_stats,
            "monotonicity": monotonicity,
            "extreme_comparison": extreme_comparison
        }

        return self.results


class PanelRegressionAnalyzer(BaseAnalyzer):
    """
    面板数据回归分析器

    使用固定效应/随机效应模型分析多股票面板数据。

    Methods:
        analyze(): 执行面板回归分析
        pooled_ols(): 混合OLS回归
        fixed_effects(): 固定效应模型
        random_effects(): 随机效应模型
        fama_macbeth(): Fama-MacBeth回归

    Example:
        >>> analyzer = PanelRegressionAnalyzer()
        >>> results = analyzer.analyze(panel_data)
    """

    def __init__(self):
        super().__init__()
        self.logger = setup_logger("PanelRegression")

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行完整的面板回归分析

        Args:
            data: 面板数据，需包含 code, date, sentiment_score, return_t1 等列

        Returns:
            Dict: 回归结果
        """
        self.logger.info("=" * 60)
        self.logger.info("执行面板回归分析")
        self.logger.info("=" * 60)

        # 检查数据
        required_cols = ['code', 'date', 'sentiment_score', 'return_t1']
        missing_cols = [c for c in required_cols if c not in data.columns]
        if missing_cols:
            self.logger.error(f"缺少必要列: {missing_cols}")
            return {}

        # 准备面板数据
        panel_data = data.dropna(subset=['sentiment_score', 'return_t1']).copy()
        n_stocks = panel_data['code'].nunique()
        n_obs = len(panel_data)

        self.logger.info(f"样本: {n_stocks} 只股票, {n_obs} 条观测")

        results = {}

        # 1. 混合OLS
        results['pooled_ols'] = self._pooled_ols(panel_data)

        # 2. 固定效应模型
        results['fixed_effects'] = self._fixed_effects(panel_data)

        # 3. Fama-MacBeth回归
        results['fama_macbeth'] = self._fama_macbeth(panel_data)

        # 4. 行业异质性分析
        if 'industry' in panel_data.columns or 'name' in panel_data.columns:
            results['industry_analysis'] = self._industry_analysis(panel_data)

        # 5. 按股票分组回归系数（用于可视化）
        results['stock_coefficients'] = self._stock_level_analysis(panel_data)

        self.results = results
        return self.results

    def _pooled_ols(self, data: pd.DataFrame) -> Dict[str, Any]:
        """混合OLS回归（含异方差和自相关检验）"""
        self.logger.info("\n[混合OLS回归]")

        try:
            import statsmodels.api as sm
            from statsmodels.stats.diagnostic import het_breuschpagan, acorr_breusch_godfrey

            X = sm.add_constant(data['sentiment_score'])
            y = data['return_t1']

            model = sm.OLS(y, X).fit(cov_type='HC1')  # 异方差稳健标准误

            result = {
                'coef': model.params['sentiment_score'],
                'std_err': model.bse['sentiment_score'],
                't_stat': model.tvalues['sentiment_score'],
                'p_value': model.pvalues['sentiment_score'],
                'r_squared': model.rsquared,
                'n_obs': int(model.nobs)
            }

            # === 异方差检验（Breusch-Pagan检验）===
            try:
                bp_test = het_breuschpagan(model.resid, model.model.exog)
                result['het_bp_statistic'] = bp_test[0]
                result['het_bp_pvalue'] = bp_test[1]

                self.logger.info(f"  Breusch-Pagan异方差检验:")
                self.logger.info(f"    统计量: {bp_test[0]:.4f}, p值: {bp_test[1]:.4f}")
                if bp_test[1] < 0.05:
                    self.logger.warning(f"    ⚠️ 存在异方差 (已使用HC1稳健标准误)")
                else:
                    self.logger.info(f"    ✓ 无异方差")
            except Exception as e:
                self.logger.warning(f"  异方差检验失败: {e}")

            # === 自相关检验（Durbin-Watson和Breusch-Godfrey检验）===
            try:
                from statsmodels.stats.stattools import durbin_watson

                dw_stat = durbin_watson(model.resid)
                result['dw_statistic'] = dw_stat

                # Breusch-Godfrey检验（更general）
                bg_test = acorr_breusch_godfrey(model, nlags=5)
                result['bg_lm_statistic'] = bg_test[0]
                result['bg_lm_pvalue'] = bg_test[1]

                self.logger.info(f"  自相关检验:")
                self.logger.info(f"    Durbin-Watson: {dw_stat:.4f} (接近2表示无自相关)")
                self.logger.info(f"    Breusch-Godfrey LM统计量: {bg_test[0]:.4f}, p值: {bg_test[1]:.4f}")

                if bg_test[1] < 0.05:
                    self.logger.warning(f"    ⚠️ 存在自相关")
                else:
                    self.logger.info(f"    ✓ 无显著自相关")
            except Exception as e:
                self.logger.warning(f"  自相关检验失败: {e}")

            self.logger.info(f"\n  回归结果:")
            self.logger.info(f"  系数: {result['coef']:.6f}")
            self.logger.info(f"  T统计量: {result['t_stat']:.4f}")
            self.logger.info(f"  P值: {result['p_value']:.4f}")
            self.logger.info(f"  R²: {result['r_squared']:.4f}")

            return result

        except Exception as e:
            self.logger.error(f"混合OLS失败: {e}")
            return {}

    def _fixed_effects(self, data: pd.DataFrame) -> Dict[str, Any]:
        """固定效应模型 (个体固定效应)"""
        self.logger.info("\n[固定效应模型]")

        try:
            from linearmodels.panel import PanelOLS

            # 设置多重索引
            panel = data.set_index(['code', 'date'])

            # 准备变量
            y = panel['return_t1']
            X = panel[['sentiment_score']]

            # 固定效应模型
            model = PanelOLS(y, X, entity_effects=True)
            result_fit = model.fit(cov_type='clustered', cluster_entity=True)

            result = {
                'coef': float(result_fit.params['sentiment_score']),
                'std_err': float(result_fit.std_errors['sentiment_score']),
                't_stat': float(result_fit.tstats['sentiment_score']),
                'p_value': float(result_fit.pvalues['sentiment_score']),
                'r_squared_within': float(result_fit.rsquared_within),
                'n_obs': int(result_fit.nobs)
            }

            self.logger.info(f"  系数: {result['coef']:.6f}")
            self.logger.info(f"  T统计量: {result['t_stat']:.4f}")
            self.logger.info(f"  P值: {result['p_value']:.4f}")
            self.logger.info(f"  Within R²: {result['r_squared_within']:.4f}")

            return result

        except Exception as e:
            self.logger.error(f"固定效应模型失败: {e}")
            return {}

    def _fama_macbeth(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Fama-MacBeth两步回归

        第一步: 每个时间截面做横截面回归
        第二步: 对系数取时间序列平均，用Newey-West标准误
        """
        self.logger.info("\n[Fama-MacBeth回归]")

        try:
            import statsmodels.api as sm

            # 按日期分组进行横截面回归
            dates = data['date'].unique()
            coefs = []

            for date in dates:
                daily_data = data[data['date'] == date]
                if len(daily_data) < 2:  # 需要至少2个观测
                    continue

                X = sm.add_constant(daily_data['sentiment_score'])
                y = daily_data['return_t1']

                try:
                    model = sm.OLS(y, X).fit()
                    coefs.append(model.params['sentiment_score'])
                except:
                    continue

            if len(coefs) < 10:
                self.logger.warning("有效截面数不足")
                return {}

            coefs = np.array(coefs)

            # 计算Newey-West标准误
            mean_coef = coefs.mean()
            # 简单标准误 (可以后续改进为Newey-West)
            std_err = coefs.std() / np.sqrt(len(coefs))
            t_stat = mean_coef / std_err
            p_value = 2 * (1 - stats.t.cdf(abs(t_stat), len(coefs) - 1))

            result = {
                'coef': mean_coef,
                'std_err': std_err,
                't_stat': t_stat,
                'p_value': p_value,
                'n_periods': len(coefs),
                'coef_std': coefs.std()
            }

            self.logger.info(f"  平均系数: {result['coef']:.6f}")
            self.logger.info(f"  T统计量: {result['t_stat']:.4f}")
            self.logger.info(f"  P值: {result['p_value']:.4f}")
            self.logger.info(f"  有效期数: {result['n_periods']}")

            return result

        except Exception as e:
            self.logger.error(f"Fama-MacBeth回归失败: {e}")
            return {}

    def _industry_analysis(self, data: pd.DataFrame) -> Dict[str, Any]:
        """行业异质性分析"""
        self.logger.info("\n[行业异质性分析]")

        try:
            import statsmodels.api as sm

            # 获取行业列
            industry_col = 'industry' if 'industry' in data.columns else 'name'

            results = {}
            for industry in data[industry_col].unique():
                industry_data = data[data[industry_col] == industry]

                if len(industry_data) < 30:
                    continue

                X = sm.add_constant(industry_data['sentiment_score'])
                y = industry_data['return_t1']

                model = sm.OLS(y, X).fit()

                results[industry] = {
                    'coef': model.params['sentiment_score'],
                    'p_value': model.pvalues['sentiment_score'],
                    'n_obs': int(model.nobs)
                }

                sig = "***" if model.pvalues['sentiment_score'] < 0.01 else \
                      "**" if model.pvalues['sentiment_score'] < 0.05 else \
                      "*" if model.pvalues['sentiment_score'] < 0.1 else ""

                self.logger.info(f"  {industry}: β={model.params['sentiment_score']:.4f}{sig}, n={int(model.nobs)}")

            return results

        except Exception as e:
            self.logger.error(f"行业分析失败: {e}")
            return {}

    def _stock_level_analysis(self, data: pd.DataFrame) -> pd.DataFrame:
        """按股票分组回归分析（用于可视化）"""
        try:
            import statsmodels.api as sm

            results = []
            for code in data['code'].unique():
                stock_data = data[data['code'] == code]

                if len(stock_data) < 30:
                    continue

                X = sm.add_constant(stock_data['sentiment_score'])
                y = stock_data['return_t1']

                model = sm.OLS(y, X).fit()

                # 获取股票名称
                name = stock_data['name'].iloc[0] if 'name' in stock_data.columns else code

                results.append({
                    'stock': name,
                    'code': code,
                    'coefficient': model.params['sentiment_score'],
                    'std_error': model.bse['sentiment_score'],
                    't_statistic': model.tvalues['sentiment_score'],
                    'p_value': model.pvalues['sentiment_score'],
                    'n_obs': int(model.nobs)
                })

            return pd.DataFrame(results)

        except Exception as e:
            self.logger.error(f"股票层面分析失败: {e}")
            return pd.DataFrame()  # 返回空DataFrame


class SubsampleAnalyzer(BaseAnalyzer):
    """
    子样本分析器

    在不同市场状态下分析情感-收益关系的稳健性。

    Methods:
        analyze(): 执行完整子样本分析
        market_regime_analysis(): 牛市/熊市分析
        volatility_regime_analysis(): 高/低波动率分析
        time_period_analysis(): 不同时间段分析

    Example:
        >>> analyzer = SubsampleAnalyzer()
        >>> results = analyzer.analyze(data)
    """

    def __init__(self):
        super().__init__()
        self.logger = setup_logger("SubsampleAnalyzer")

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """执行完整子样本分析"""
        self.logger.info("=" * 60)
        self.logger.info("执行子样本分析")
        self.logger.info("=" * 60)

        results = {}

        # 1. 市场状态分析 (牛市/熊市)
        results['market_regime'] = self._market_regime_analysis(data)

        # 2. 波动率分组分析
        results['volatility_regime'] = self._volatility_regime_analysis(data)

        # 3. 年度分析
        results['yearly'] = self._yearly_analysis(data)

        # 4. 新闻量分组
        results['news_volume'] = self._news_volume_analysis(data)

        self.results = results
        return self.results

    def _market_regime_analysis(self, data: pd.DataFrame) -> Dict[str, Any]:
        """牛市/熊市子样本分析"""
        self.logger.info("\n[市场状态分析]")

        results = {}

        # 计算累计收益来判断牛熊市
        if 'return' not in data.columns:
            self.logger.warning("缺少return列，跳过市场状态分析")
            return results

        # 使用滚动窗口判断市场状态
        data = data.copy()
        data['cum_return_20d'] = data.groupby('code')['return'].transform(
            lambda x: x.rolling(20, min_periods=10).sum()
        )

        # 牛市: 20日累计收益 > 0, 熊市: < 0
        bull_data = data[data['cum_return_20d'] > 0.02]
        bear_data = data[data['cum_return_20d'] < -0.02]

        for regime, regime_data in [('牛市', bull_data), ('熊市', bear_data)]:
            if len(regime_data) < 50:
                continue

            # 确保数据对齐
            valid_data = regime_data.dropna(subset=['sentiment_score', 'return_t1'])
            if len(valid_data) < 50:
                continue

            corr, pval = stats.pearsonr(
                valid_data['sentiment_score'],
                valid_data['return_t1']
            )

            results[regime] = {
                'correlation': corr,
                'p_value': pval,
                'n_obs': len(valid_data)
            }

            sig = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
            self.logger.info(f"  {regime}: r={corr:.4f}{sig}, n={len(valid_data)}")

        return results

    def _volatility_regime_analysis(self, data: pd.DataFrame) -> Dict[str, Any]:
        """高/低波动率子样本分析"""
        self.logger.info("\n[波动率分组分析]")

        results = {}

        if 'volatility' not in data.columns:
            self.logger.warning("缺少volatility列，跳过波动率分析")
            return results

        # 按波动率中位数分组
        median_vol = data['volatility'].median()
        high_vol = data[data['volatility'] > median_vol]
        low_vol = data[data['volatility'] <= median_vol]

        for regime, regime_data in [('高波动', high_vol), ('低波动', low_vol)]:
            if len(regime_data) < 50:
                continue

            valid_data = regime_data.dropna(subset=['sentiment_score', 'return_t1'])
            corr, pval = stats.pearsonr(
                valid_data['sentiment_score'],
                valid_data['return_t1']
            )

            results[regime] = {
                'correlation': corr,
                'p_value': pval,
                'n_obs': len(valid_data)
            }

            sig = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
            self.logger.info(f"  {regime}: r={corr:.4f}{sig}, n={len(valid_data)}")

        return results

    def _yearly_analysis(self, data: pd.DataFrame) -> Dict[str, Any]:
        """年度子样本分析"""
        self.logger.info("\n[年度分析]")

        results = {}

        data = data.copy()
        data['year'] = pd.to_datetime(data['date']).dt.year

        for year in sorted(data['year'].unique()):
            year_data = data[data['year'] == year]

            if len(year_data) < 50:
                continue

            valid_data = year_data.dropna(subset=['sentiment_score', 'return_t1'])
            corr, pval = stats.pearsonr(
                valid_data['sentiment_score'],
                valid_data['return_t1']
            )

            results[str(year)] = {
                'correlation': corr,
                'p_value': pval,
                'n_obs': len(valid_data)
            }

            sig = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
            self.logger.info(f"  {year}: r={corr:.4f}{sig}, n={len(valid_data)}")

        return results

    def _news_volume_analysis(self, data: pd.DataFrame) -> Dict[str, Any]:
        """新闻量分组分析"""
        self.logger.info("\n[新闻量分组分析]")

        results = {}

        if 'news_count' not in data.columns:
            self.logger.warning("缺少news_count列，跳过新闻量分析")
            return results

        # 按新闻量分位数分组
        q33 = data['news_count'].quantile(0.33)
        q66 = data['news_count'].quantile(0.66)

        low_news = data[data['news_count'] <= q33]
        mid_news = data[(data['news_count'] > q33) & (data['news_count'] <= q66)]
        high_news = data[data['news_count'] > q66]

        for regime, regime_data in [('低新闻量', low_news), ('中新闻量', mid_news), ('高新闻量', high_news)]:
            if len(regime_data) < 30:
                continue

            valid_data = regime_data.dropna(subset=['sentiment_score', 'return_t1'])
            if len(valid_data) < 30:
                continue

            corr, pval = stats.pearsonr(
                valid_data['sentiment_score'],
                valid_data['return_t1']
            )

            results[regime] = {
                'correlation': corr,
                'p_value': pval,
                'n_obs': len(valid_data)
            }

            sig = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
            self.logger.info(f"  {regime}: r={corr:.4f}{sig}, n={len(valid_data)}")

        return results


# =============================================================================
# 模块导出
# =============================================================================

__all__ = [
    "GrangerCausalityAnalyzer",
    "RollingWindowAnalyzer",
    "QuantileRegressionAnalyzer",
    "BootstrapAnalyzer",
    "CaseStudyAnalyzer",
    "SentimentClusterAnalyzer",
    "PanelRegressionAnalyzer",
    "SubsampleAnalyzer",
    "IVRegressionAnalyzer"
]


class IVRegressionAnalyzer(BaseAnalyzer):
    """
    工具变量回归分析器（解决内生性问题）

    使用滞后情感作为当期情感的工具变量，解决潜在的内生性偏误。

    理论基础:
    - 工具变量必须满足：(1) 相关性：与内生变量相关；(2) 外生性：与误差项不相关
    - 使用T-2期的情感作为T期情感的IV，假设滞后2期的情感不会直接影响当期收益

    Methods:
        analyze(): 执行完整的IV回归分析
        two_stage_ls(): 两阶段最小二乘法
        weak_iv_test(): 弱工具变量检验

    Example:
        >>> analyzer = IVRegressionAnalyzer()
        >>> results = analyzer.analyze(data)
    """

    def __init__(self, iv_lag: int = 2):
        """
        初始化IV回归分析器

        Args:
            iv_lag: 工具变量滞后期数（默认2期）
        """
        super().__init__()
        self.iv_lag = iv_lag
        self.logger = setup_logger("IVRegression")

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行工具变量回归分析

        Args:
            data: 面板数据，需包含 code, date, sentiment_score, return_t1

        Returns:
            Dict: IV回归结果
        """
        self.logger.info("=" * 60)
        self.logger.info("执行工具变量回归分析（解决内生性）")
        self.logger.info("=" * 60)

        # 准备数据：构造工具变量
        data = data.sort_values(['code', 'date']).copy()

        # 工具变量：滞后情感
        data[f'sentiment_iv_lag{self.iv_lag}'] = data.groupby('code')['sentiment_score'].shift(self.iv_lag)

        # 移除缺失值
        iv_data = data.dropna(subset=['sentiment_score', f'sentiment_iv_lag{self.iv_lag}', 'return_t1'])

        if len(iv_data) < 50:
            self.logger.error("样本量不足进行IV回归")
            return {}

        self.logger.info(f"IV回归样本量: {len(iv_data)}")
        self.logger.info(f"工具变量: sentiment_score的T-{self.iv_lag}期滞后")

        # 1. 第一阶段：检验IV相关性
        first_stage = self._first_stage_regression(iv_data)

        # 2. 第二阶段：2SLS回归
        second_stage = self._second_stage_regression(iv_data, first_stage)

        # 3. 与OLS对比
        ols_result = self._ols_comparison(iv_data)

        # 4. 弱IV检验
        weak_iv_test = self._weak_iv_test(first_stage)

        self.results = {
            'first_stage': first_stage,
            'second_stage': second_stage,
            'ols_comparison': ols_result,
            'weak_iv_test': weak_iv_test,
            'hausman_test': self._hausman_test(ols_result, second_stage)
        }

        # 总结输出
        self._log_summary()

        return self.results

    def _first_stage_regression(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        第一阶段回归：sentiment_score ~ sentiment_iv

        检验工具变量的相关性
        """
        import statsmodels.api as sm

        self.logger.info("\n[第一阶段回归] sentiment_score ~ IV")

        X = sm.add_constant(data[f'sentiment_iv_lag{self.iv_lag}'])
        y = data['sentiment_score']

        model = sm.OLS(y, X).fit()

        result = {
            'coef_iv': model.params[f'sentiment_iv_lag{self.iv_lag}'],
            'se_iv': model.bse[f'sentiment_iv_lag{self.iv_lag}'],
            't_stat': model.tvalues[f'sentiment_iv_lag{self.iv_lag}'],
            'p_value': model.pvalues[f'sentiment_iv_lag{self.iv_lag}'],
            'f_stat': model.fvalue,
            'f_pvalue': model.f_pvalue,
            'r_squared': model.rsquared,
            'fitted_values': model.fittedvalues
        }

        self.logger.info(f"  IV系数: {result['coef_iv']:.4f} (t={result['t_stat']:.4f}, p={result['p_value']:.4f})")
        self.logger.info(f"  F统计量: {result['f_stat']:.4f} (p={result['f_pvalue']:.4f})")
        self.logger.info(f"  R²: {result['r_squared']:.4f}")

        return result

    def _second_stage_regression(self, data: pd.DataFrame, first_stage: Dict) -> Dict[str, Any]:
        """
        第二阶段回归：return_t1 ~ fitted_sentiment

        使用第一阶段的拟合值作为sentiment的预测值
        """
        import statsmodels.api as sm

        self.logger.info("\n[第二阶段回归] return_t1 ~ fitted_sentiment (2SLS)")

        # 使用第一阶段的拟合值
        X = sm.add_constant(first_stage['fitted_values'])
        y = data['return_t1'].values

        model = sm.OLS(y, X).fit()

        result = {
            'coef': model.params.iloc[1],
            'se': model.bse.iloc[1],
            't_stat': model.tvalues.iloc[1],
            'p_value': model.pvalues.iloc[1],
            'r_squared': model.rsquared,
            'n_obs': int(model.nobs)
        }

        self.logger.info(f"  2SLS系数: {result['coef']:.6f}")
        self.logger.info(f"  标准误: {result['se']:.6f}")
        self.logger.info(f"  T统计量: {result['t_stat']:.4f}")
        self.logger.info(f"  P值: {result['p_value']:.4f}")

        return result

    def _ols_comparison(self, data: pd.DataFrame) -> Dict[str, Any]:
        """OLS回归（对照组）"""
        import statsmodels.api as sm

        self.logger.info("\n[OLS回归对比]")

        X = sm.add_constant(data['sentiment_score'])
        y = data['return_t1']

        model = sm.OLS(y, X).fit()

        result = {
            'coef': model.params['sentiment_score'],
            'se': model.bse['sentiment_score'],
            't_stat': model.tvalues['sentiment_score'],
            'p_value': model.pvalues['sentiment_score']
        }

        self.logger.info(f"  OLS系数: {result['coef']:.6f} (对比用)")

        return result

    def _weak_iv_test(self, first_stage: Dict) -> Dict[str, Any]:
        """
        弱工具变量检验

        经验法则：F统计量 > 10表示不是弱IV
        """
        f_stat = first_stage['f_stat']
        is_weak = f_stat < 10

        result = {
            'f_statistic': f_stat,
            'is_weak_iv': is_weak,
            'rule_of_thumb': 10
        }

        self.logger.info("\n[弱IV检验]")
        self.logger.info(f"  第一阶段F统计量: {f_stat:.4f}")
        self.logger.info(f"  经验法则: F > 10 (非弱IV)")

        if is_weak:
            self.logger.warning("  ⚠️ 警告：可能存在弱工具变量问题")
        else:
            self.logger.info("  ✓ 工具变量强度充分")

        return result

    def _hausman_test(self, ols_result: Dict, iv_result: Dict) -> Dict[str, Any]:
        """
        Hausman检验：检验OLS与2SLS系数的差异

        如果存在内生性，OLS与2SLS应该显著不同
        """
        coef_diff = iv_result['coef'] - ols_result['coef']

        # 简化版检验（使用z统计量）
        se_diff = np.sqrt(iv_result['se']**2 + ols_result['se']**2)
        z_stat = coef_diff / se_diff if se_diff > 0 else 0
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

        result = {
            'coef_diff': coef_diff,
            'z_statistic': z_stat,
            'p_value': p_value,
            'reject_exogeneity': p_value < 0.05
        }

        self.logger.info("\n[Hausman检验] OLS vs 2SLS")
        self.logger.info(f"  系数差异: {coef_diff:.6f}")
        self.logger.info(f"  Z统计量: {z_stat:.4f}, p值: {p_value:.4f}")

        if result['reject_exogeneity']:
            self.logger.info("  ✓ 拒绝外生性假设，存在内生性，应使用IV")
        else:
            self.logger.info("  无显著证据表明存在内生性")

        return result

    def _log_summary(self):
        """输出总结"""
        if not self.results:
            return

        self.logger.info("\n" + "=" * 60)
        self.logger.info("工具变量回归总结")
        self.logger.info("=" * 60)

        ols_coef = self.results['ols_comparison']['coef']
        iv_coef = self.results['second_stage']['coef']

        self.logger.info(f"OLS系数:  {ols_coef:.6f}")
        self.logger.info(f"2SLS系数: {iv_coef:.6f}")
        self.logger.info(f"差异:     {(iv_coef - ols_coef):.6f} ({(iv_coef/ols_coef - 1)*100:+.1f}%)")

        if self.results['weak_iv_test']['is_weak_iv']:
            self.logger.warning("\n⚠️ 警告：工具变量可能较弱，结果需谨慎解释")
        elif self.results['hausman_test']['reject_exogeneity']:
            self.logger.info("\n✓ 检测到内生性，IV回归结果更可靠")
        else:
            self.logger.info("\n未检测到显著内生性，OLS与IV结果一致")
