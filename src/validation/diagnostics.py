"""
回归诊断模块 (Regression Diagnostics)

该模块提供回归模型的诊断检验。

主要检验:
- 正态性检验（Jarque-Bera, Shapiro-Wilk）
- 异方差检验（Breusch-Pagan, White）
- 自相关检验（Durbin-Watson, Ljung-Box）
- 多重共线性检验（VIF）

作者: SuZX
"""

import os
import sys
from typing import Dict, Optional, Tuple

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import setup_logger


class RegressionDiagnostics:
    """
    回归诊断器

    对回归模型进行全面的诊断检验。

    Methods:
        diagnose(): 执行全套诊断
        test_normality(): 正态性检验
        test_heteroscedasticity(): 异方差检验
        test_autocorrelation(): 自相关检验
        calculate_vif(): VIF多重共线性检验

    Example:
        >>> diagnostics = RegressionDiagnostics()
        >>> results = diagnostics.diagnose(model, X, y)
        >>> diagnostics.plot_residuals()
    """

    def __init__(self):
        """初始化诊断器"""
        self.logger = setup_logger("RegressionDiagnostics")
        self.results = {}

    def diagnose(
        self,
        residuals: np.ndarray,
        X: pd.DataFrame,
        y: Optional[np.ndarray] = None,
        fitted_values: Optional[np.ndarray] = None
    ) -> Dict:
        """
        执行全套回归诊断

        Args:
            residuals: 残差
            X: 自变量矩阵
            y: 因变量（可选，用于某些检验）
            fitted_values: 拟合值（可选）

        Returns:
            诊断结果字典
        """
        self.logger.info("=" * 60)
        self.logger.info("回归诊断")
        self.logger.info("=" * 60)

        # 1. 正态性检验
        self.results['normality'] = self.test_normality(residuals)

        # 2. 异方差检验
        if X is not None and fitted_values is not None:
            self.results['heteroscedasticity'] = self.test_heteroscedasticity(
                residuals, X, fitted_values
            )

        # 3. 自相关检验
        self.results['autocorrelation'] = self.test_autocorrelation(residuals)

        # 4. VIF检验
        if X is not None:
            self.results['vif'] = self.calculate_vif(X)

        return self.results

    def test_normality(self, residuals: np.ndarray) -> Dict:
        """
        正态性检验

        H0: 残差服从正态分布

        Args:
            residuals: 残差

        Returns:
            检验结果字典
        """
        self.logger.info("\n[正态性检验]")

        # Jarque-Bera检验
        jb_stat, jb_pvalue = stats.jarque_bera(residuals)

        # Shapiro-Wilk检验（小样本更准确）
        if len(residuals) < 5000:
            sw_stat, sw_pvalue = stats.shapiro(residuals)
        else:
            sw_stat, sw_pvalue = np.nan, np.nan

        # 偏度和峰度
        skewness = stats.skew(residuals)
        kurtosis = stats.kurtosis(residuals)

        results = {
            'jb_statistic': jb_stat,
            'jb_pvalue': jb_pvalue,
            'sw_statistic': sw_stat,
            'sw_pvalue': sw_pvalue,
            'skewness': skewness,
            'kurtosis': kurtosis,
            'is_normal': jb_pvalue > 0.05
        }

        self.logger.info(f"  Jarque-Bera检验: 统计量={jb_stat:.4f}, p值={jb_pvalue:.4f}")
        if not np.isnan(sw_pvalue):
            self.logger.info(f"  Shapiro-Wilk检验: 统计量={sw_stat:.4f}, p值={sw_pvalue:.4f}")
        self.logger.info(f"  偏度: {skewness:.4f} (理想=0)")
        self.logger.info(f"  峰度: {kurtosis:.4f} (理想=0, 正态分布峰度=3-3=0)")

        if jb_pvalue < 0.05:
            self.logger.warning("  ⚠️ 残差不服从正态分布（p<0.05）")
        else:
            self.logger.info("  ✓ 残差服从正态分布（p≥0.05）")

        return results

    def test_heteroscedasticity(
        self,
        residuals: np.ndarray,
        X: pd.DataFrame,
        fitted_values: np.ndarray
    ) -> Dict:
        """
        异方差检验

        H0: 同方差（残差方差恒定）

        Args:
            residuals: 残差
            X: 自变量
            fitted_values: 拟合值

        Returns:
            检验结果字典
        """
        self.logger.info("\n[异方差检验]")

        try:
            import statsmodels.api as sm
            import statsmodels.stats.diagnostic as smd

            # Breusch-Pagan检验
            bp_stat, bp_pvalue, _, _ = smd.het_breuschpagan(residuals, X)

            # White检验
            white_stat, white_pvalue, _, _ = smd.het_white(residuals, X)

            results = {
                'bp_statistic': bp_stat,
                'bp_pvalue': bp_pvalue,
                'white_statistic': white_stat,
                'white_pvalue': white_pvalue,
                'is_homoscedastic': bp_pvalue > 0.05 and white_pvalue > 0.05
            }

            self.logger.info(f"  Breusch-Pagan检验: 统计量={bp_stat:.4f}, p值={bp_pvalue:.4f}")
            self.logger.info(f"  White检验: 统计量={white_stat:.4f}, p值={white_pvalue:.4f}")

            if bp_pvalue < 0.05 or white_pvalue < 0.05:
                self.logger.warning("  ⚠️ 存在异方差（p<0.05），建议使用稳健标准误")
            else:
                self.logger.info("  ✓ 同方差假设成立（p≥0.05）")

        except Exception as e:
            self.logger.error(f"异方差检验失败: {e}")
            results = {}

        return results

    def test_autocorrelation(self, residuals: np.ndarray) -> Dict:
        """
        自相关检验

        H0: 残差无自相关

        Args:
            residuals: 残差

        Returns:
            检验结果字典
        """
        self.logger.info("\n[自相关检验]")

        # Durbin-Watson检验
        try:
            import statsmodels.stats.stattools as st
            dw_stat = st.durbin_watson(residuals)

            # DW统计量解释:
            # 接近2: 无自相关
            # 接近0: 正自相关
            # 接近4: 负自相关
            dw_interpretation = "无自相关" if 1.5 < dw_stat < 2.5 else "存在自相关"

        except Exception as e:
            self.logger.error(f"Durbin-Watson检验失败: {e}")
            dw_stat = np.nan
            dw_interpretation = "未知"

        # Ljung-Box检验（滞后5期）
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            lb_result = acorr_ljungbox(residuals, lags=[5], return_df=True)
            lb_stat = lb_result['lb_stat'].iloc[0]
            lb_pvalue = lb_result['lb_pvalue'].iloc[0]
        except Exception as e:
            self.logger.error(f"Ljung-Box检验失败: {e}")
            lb_stat, lb_pvalue = np.nan, np.nan

        results = {
            'dw_statistic': dw_stat,
            'dw_interpretation': dw_interpretation,
            'lb_statistic': lb_stat,
            'lb_pvalue': lb_pvalue,
            'is_no_autocorr': (1.5 < dw_stat < 2.5) and (lb_pvalue > 0.05 if not np.isnan(lb_pvalue) else True)
        }

        self.logger.info(f"  Durbin-Watson统计量: {dw_stat:.4f} ({dw_interpretation})")
        self.logger.info(f"    解释: 接近2表示无自相关，接近0/4表示有自相关")

        if not np.isnan(lb_pvalue):
            self.logger.info(f"  Ljung-Box检验: 统计量={lb_stat:.4f}, p值={lb_pvalue:.4f}")

            if lb_pvalue < 0.05:
                self.logger.warning("  ⚠️ 残差存在自相关（p<0.05）")
            else:
                self.logger.info("  ✓ 无显著自相关（p≥0.05）")

        return results

    def calculate_vif(self, X: pd.DataFrame, threshold: float = 10.0) -> pd.DataFrame:
        """
        计算方差膨胀因子（VIF）

        VIF > 10 表示严重多重共线性

        Args:
            X: 自变量矩阵
            threshold: VIF阈值

        Returns:
            VIF结果DataFrame
        """
        self.logger.info("\n[多重共线性检验 (VIF)]")

        try:
            from statsmodels.stats.outliers_influence import variance_inflation_factor

            # 移除常数列
            X_no_const = X.copy()
            if 'const' in X_no_const.columns:
                X_no_const = X_no_const.drop('const', axis=1)

            # 计算VIF
            vif_data = pd.DataFrame()
            vif_data['Feature'] = X_no_const.columns
            vif_data['VIF'] = [
                variance_inflation_factor(X_no_const.values, i)
                for i in range(X_no_const.shape[1])
            ]

            vif_data = vif_data.sort_values('VIF', ascending=False)

            self.logger.info("\nVIF结果:")
            self.logger.info("-" * 40)
            for _, row in vif_data.iterrows():
                status = "⚠️ 严重" if row['VIF'] > threshold else "✓ 正常"
                self.logger.info(f"  {row['Feature']:20s}: {row['VIF']:8.2f} {status}")

            self.logger.info("\n判断标准:")
            self.logger.info("  VIF < 5:  无多重共线性")
            self.logger.info("  5 ≤ VIF < 10: 中度多重共线性")
            self.logger.info("  VIF ≥ 10: 严重多重共线性")

            # 警告
            high_vif = vif_data[vif_data['VIF'] > threshold]
            if len(high_vif) > 0:
                self.logger.warning(f"\n  ⚠️ {len(high_vif)}个特征存在严重多重共线性 (VIF>{threshold})")
                self.logger.warning("  建议: 删除高VIF特征或使用正则化")

        except Exception as e:
            self.logger.error(f"VIF计算失败: {e}")
            vif_data = pd.DataFrame()

        return vif_data

    def plot_residuals(
        self,
        residuals: np.ndarray,
        fitted_values: Optional[np.ndarray] = None,
        figsize: Tuple[int, int] = (12, 8),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        绘制残差诊断图

        Args:
            residuals: 残差
            fitted_values: 拟合值（可选）
            figsize: 图表尺寸
            save_path: 保存路径

        Returns:
            Figure对象
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # 1. 残差直方图
        ax1 = axes[0, 0]
        ax1.hist(residuals, bins=30, edgecolor='white', alpha=0.7, color='steelblue')
        ax1.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax1.set_xlabel('残差', fontsize=10)
        ax1.set_ylabel('频数', fontsize=10)
        ax1.set_title('残差分布', fontsize=11, fontweight='bold')
        ax1.grid(True, alpha=0.3)

        # 2. QQ图
        ax2 = axes[0, 1]
        stats.probplot(residuals, dist="norm", plot=ax2)
        ax2.set_title('QQ图（正态性检验）', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # 3. 残差vs拟合值
        if fitted_values is not None:
            ax3 = axes[1, 0]
            ax3.scatter(fitted_values, residuals, alpha=0.5, s=20)
            ax3.axhline(y=0, color='red', linestyle='--', linewidth=2)
            ax3.set_xlabel('拟合值', fontsize=10)
            ax3.set_ylabel('残差', fontsize=10)
            ax3.set_title('残差 vs 拟合值（异方差检验）', fontsize=11, fontweight='bold')
            ax3.grid(True, alpha=0.3)
        else:
            axes[1, 0].axis('off')

        # 4. 残差自相关图
        ax4 = axes[1, 1]
        from statsmodels.graphics.tsaplots import plot_acf
        plot_acf(residuals, lags=20, ax=ax4, alpha=0.05)
        ax4.set_title('残差自相关函数（ACF）', fontsize=11, fontweight='bold')

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            self.logger.info(f"诊断图已保存: {save_path}")

        return fig


__all__ = ["RegressionDiagnostics"]
