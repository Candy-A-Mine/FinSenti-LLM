"""
扩展分析模块 (Extended Analysis)

该模块提供额外的分析功能:
1. 情感变化(Delta)效应分析
2. 长期效应分析 (多时间窗口)

作者: SuZX
"""

import os
import sys
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseAnalyzer, setup_logger


class SentimentDeltaAnalyzer(BaseAnalyzer):
    """
    情感变化效应分析器

    分析情感变化量(Delta)和加速度对收益的影响。

    理论假说:
    - 投资者对情感"变化"更敏感(惊喜效应)
    - Delta可能比Level有更强的预测力

    Attributes:
        logger (logging.Logger): 日志记录器
        results (Dict): 分析结果

    Example:
        >>> analyzer = SentimentDeltaAnalyzer()
        >>> results = analyzer.analyze(merged_data)
    """

    def __init__(self):
        """初始化情感变化分析器"""
        super().__init__()
        self.logger = setup_logger("SentimentDelta")
        self.results = {}

    def analyze(self, data: pd.DataFrame) -> Dict:
        """
        执行情感变化效应分析

        Args:
            data: 合并数据，需包含:
                - date: 日期
                - code: 股票代码
                - sentiment_score: 情感分数
                - return_t1: 次日收益

        Returns:
            分析结果字典
        """
        self.logger.info("=" * 60)
        self.logger.info("情感变化(Delta)效应分析")
        self.logger.info("=" * 60)

        # 1. 计算情感变化指标
        data_with_delta = self._calculate_sentiment_changes(data)

        # 2. 相关性分析
        correlation_results = self._correlation_analysis(data_with_delta)

        # 3. 回归分析
        regression_results = self._regression_analysis(data_with_delta)

        # 4. 分位数分析
        quantile_results = self._quantile_analysis(data_with_delta)

        # 整合结果
        self.results = {
            'data': data_with_delta,
            'correlations': correlation_results,
            'regressions': regression_results,
            'quantiles': quantile_results
        }

        self._print_summary()

        return self.results

    def _calculate_sentiment_changes(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算情感变化指标

        Args:
            data: 原始数据

        Returns:
            包含Delta指标的数据
        """
        self.logger.info("计算情感变化指标...")

        data_sorted = data.sort_values(['code', 'date']).copy()

        # 按股票分组计算变化
        data_sorted['sentiment_change'] = data_sorted.groupby('code')['sentiment_score'].diff()
        data_sorted['sentiment_acceleration'] = data_sorted.groupby('code')['sentiment_change'].diff()

        # 移动平均变化
        data_sorted['sentiment_ma3'] = data_sorted.groupby('code')['sentiment_score'].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
        data_sorted['sentiment_ma3_change'] = data_sorted.groupby('code')['sentiment_ma3'].diff()

        # 统计信息
        valid_data = data_sorted.dropna(subset=['sentiment_change', 'return_t1'])
        self.logger.info(f"有效样本量: {len(valid_data)}")
        self.logger.info(f"情感水平均值: {valid_data['sentiment_score'].mean():.4f}")
        self.logger.info(f"情感变化均值: {valid_data['sentiment_change'].mean():.4f}")
        self.logger.info(f"情感加速度均值: {valid_data['sentiment_acceleration'].mean():.4f} (忽略NaN)")

        return data_sorted

    def _correlation_analysis(self, data: pd.DataFrame) -> Dict:
        """
        相关性分析

        Args:
            data: 包含Delta的数据

        Returns:
            相关性结果
        """
        self.logger.info("\n" + "-" * 60)
        self.logger.info("相关性分析")
        self.logger.info("-" * 60)

        # 移除缺失值
        analysis_data = data[['sentiment_score', 'sentiment_change',
                              'sentiment_acceleration', 'return_t1']].dropna()

        variables = {
            'sentiment_score': '情感水平',
            'sentiment_change': '情感变化',
            'sentiment_acceleration': '情感加速度'
        }

        results = {}

        for var, name in variables.items():
            corr, pval = stats.pearsonr(analysis_data[var], analysis_data['return_t1'])
            results[var] = {
                'name': name,
                'correlation': corr,
                'p_value': pval,
                'n_samples': len(analysis_data)
            }

            self.logger.info(f"{name}与收益相关性: r={corr:.4f}, p={pval:.4f}")

        # 比较哪个更强
        best_var = max(results.items(), key=lambda x: abs(x[1]['correlation']))
        self.logger.info(f"\n预测力最强: {best_var[1]['name']} (|r|={abs(best_var[1]['correlation']):.4f})")

        return results

    def _regression_analysis(self, data: pd.DataFrame) -> Dict:
        """
        回归分析

        模型: return_t1 ~ sentiment_level + sentiment_change + sentiment_acceleration

        Args:
            data: 数据

        Returns:
            回归结果
        """
        self.logger.info("\n" + "-" * 60)
        self.logger.info("回归分析")
        self.logger.info("-" * 60)

        # 准备数据
        reg_data = data[['return_t1', 'sentiment_score', 'sentiment_change',
                        'sentiment_acceleration']].dropna()

        # 标准化
        for col in ['sentiment_score', 'sentiment_change', 'sentiment_acceleration']:
            reg_data[f'{col}_z'] = (reg_data[col] - reg_data[col].mean()) / reg_data[col].std()

        # 模型1: 仅情感水平
        X1 = sm.add_constant(reg_data[['sentiment_score_z']])
        model1 = sm.OLS(reg_data['return_t1'], X1).fit(cov_type='HC1')

        # 模型2: 水平 + 变化
        X2 = sm.add_constant(reg_data[['sentiment_score_z', 'sentiment_change_z']])
        model2 = sm.OLS(reg_data['return_t1'], X2).fit(cov_type='HC1')

        # 模型3: 水平 + 变化 + 加速度
        X3 = sm.add_constant(reg_data[['sentiment_score_z', 'sentiment_change_z',
                                      'sentiment_acceleration_z']])
        model3 = sm.OLS(reg_data['return_t1'], X3).fit(cov_type='HC1')

        results = {
            'model1': self._extract_model_results(model1, '仅情感水平'),
            'model2': self._extract_model_results(model2, '水平+变化'),
            'model3': self._extract_model_results(model3, '水平+变化+加速度')
        }

        # 输出对比
        self.logger.info("\n模型对比:")
        self.logger.info(f"{'模型':<20} {'R²':<10} {'AIC':<10}")
        self.logger.info("-" * 40)
        for key, res in results.items():
            self.logger.info(f"{res['name']:<20} {res['r_squared']:<10.4f} {res['aic']:<10.2f}")

        # R²增量检验
        r2_gain_12 = results['model2']['r_squared'] - results['model1']['r_squared']
        r2_gain_23 = results['model3']['r_squared'] - results['model2']['r_squared']

        self.logger.info(f"\nR²增量:")
        self.logger.info(f"  添加变化项: ΔR²={r2_gain_12:.6f}")
        self.logger.info(f"  添加加速度: ΔR²={r2_gain_23:.6f}")

        return results

    def _extract_model_results(self, model, name: str) -> Dict:
        """提取模型结果"""
        return {
            'name': name,
            'r_squared': model.rsquared,
            'aic': model.aic,
            'bic': model.bic,
            'n_obs': int(model.nobs),
            'params': dict(model.params),
            'pvalues': dict(model.pvalues),
            'model': model
        }

    def _quantile_analysis(self, data: pd.DataFrame) -> Dict:
        """
        分位数分析

        按情感变化幅度分组

        Args:
            data: 数据

        Returns:
            分位数结果
        """
        self.logger.info("\n" + "-" * 60)
        self.logger.info("情感变化分位数分析")
        self.logger.info("-" * 60)

        analysis_data = data[['sentiment_change', 'return_t1']].dropna()

        # 定义极端变化
        q25 = analysis_data['sentiment_change'].quantile(0.25)
        q75 = analysis_data['sentiment_change'].quantile(0.75)

        groups = {
            'large_negative': analysis_data[analysis_data['sentiment_change'] < q25],
            'stable': analysis_data[(analysis_data['sentiment_change'] >= q25) &
                                   (analysis_data['sentiment_change'] <= q75)],
            'large_positive': analysis_data[analysis_data['sentiment_change'] > q75]
        }

        group_names = {
            'large_negative': '大幅下降',
            'stable': '稳定',
            'large_positive': '大幅上升'
        }

        results = {}

        for key, group_data in groups.items():
            mean_return = group_data['return_t1'].mean()
            std_return = group_data['return_t1'].std()

            results[key] = {
                'name': group_names[key],
                'n': len(group_data),
                'mean_return': mean_return,
                'std_return': std_return,
                'mean_change': group_data['sentiment_change'].mean()
            }

            self.logger.info(f"{group_names[key]}组:")
            self.logger.info(f"  样本量: {len(group_data)}")
            self.logger.info(f"  平均收益: {mean_return:.6f}")
            self.logger.info(f"  平均变化: {results[key]['mean_change']:.4f}")

        return results

    def _print_summary(self) -> None:
        """打印汇总"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("情感变化分析总结")
        self.logger.info("=" * 60)

        corr = self.results['correlations']
        best_predictor = max(corr.items(), key=lambda x: abs(x[1]['correlation']))

        self.logger.info(f"最强预测变量: {best_predictor[1]['name']}")
        self.logger.info(f"  相关系数: {best_predictor[1]['correlation']:.4f}")
        self.logger.info(f"  p值: {best_predictor[1]['p_value']:.4f}")


class LongTermEffectAnalyzer(BaseAnalyzer):
    """
    长期效应分析器

    分析情感对不同时间窗口收益的影响 (T+1至T+10)。

    Attributes:
        logger (logging.Logger): 日志记录器
        horizons (List[int]): 时间窗口列表
        results (Dict): 分析结果

    Example:
        >>> analyzer = LongTermEffectAnalyzer(horizons=[1, 2, 3, 5, 10])
        >>> results = analyzer.analyze(merged_data)
    """

    def __init__(self, horizons: List[int] = None):
        """
        初始化长期效应分析器

        Args:
            horizons: 时间窗口列表，默认[1,2,3,5,10]
        """
        super().__init__()
        self.logger = setup_logger("LongTermEffect")
        self.horizons = horizons or [1, 2, 3, 5, 10]
        self.results = {}

    def analyze(self, data: pd.DataFrame) -> Dict:
        """
        执行长期效应分析

        Args:
            data: 合并数据，需包含:
                - date: 日期
                - code: 股票代码
                - sentiment_score: 情感分数
                - return: 日收益

        Returns:
            分析结果字典，包含:
            - horizon_results: 各时间窗口结果
            - cumulative_effects: 累积效应
            - plot_data: 可视化数据
        """
        self.logger.info("=" * 60)
        self.logger.info(f"长期效应分析 (T+1至T+{max(self.horizons)})")
        self.logger.info("=" * 60)

        # 1. 计算多时间窗口收益
        data_with_returns = self._calculate_future_returns(data)

        # 2. 分时间窗口分析
        horizon_results = self._analyze_by_horizon(data_with_returns)

        # 3. 累积效应
        cumulative_effects = self._calculate_cumulative_effects(data_with_returns)

        # 4. 时间衰减模式
        decay_pattern = self._analyze_decay_pattern(horizon_results)

        # 整合结果
        self.results = {
            'data': data_with_returns,
            'horizon_results': horizon_results,
            'cumulative_effects': cumulative_effects,
            'decay_pattern': decay_pattern,
            'plot_data': self._prepare_plot_data(horizon_results)
        }

        self._print_summary()

        return self.results

    def _calculate_future_returns(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算未来各期收益

        Args:
            data: 原始数据

        Returns:
            包含未来收益的数据
        """
        self.logger.info(f"计算未来{max(self.horizons)}期收益...")

        data_sorted = data.sort_values(['code', 'date']).copy()

        # 计算各时间窗口的收益
        for h in self.horizons:
            # 单期收益
            data_sorted[f'return_t{h}'] = data_sorted.groupby('code')['return'].shift(-h)

            # 累积收益 (h期复合)
            data_sorted[f'cum_return_t{h}'] = (
                data_sorted.groupby('code')['return']
                .rolling(window=h, min_periods=h)
                .apply(lambda x: (1 + x).prod() - 1, raw=True)
                .shift(-h+1)
                .reset_index(level=0, drop=True)
            )

        valid_count = data_sorted[[f'return_t{h}' for h in self.horizons]].notna().sum(axis=0)
        self.logger.info(f"各期有效样本量:\n{valid_count}")

        return data_sorted

    def _analyze_by_horizon(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        分时间窗口分析

        Args:
            data: 数据

        Returns:
            各时间窗口结果
        """
        self.logger.info("\n" + "-" * 60)
        self.logger.info("分时间窗口回归分析")
        self.logger.info("-" * 60)

        results_list = []

        for h in self.horizons:
            # 准备数据
            reg_data = data[['sentiment_score', f'return_t{h}', f'cum_return_t{h}']].dropna()

            if len(reg_data) < 30:
                self.logger.warning(f"T+{h}期样本量不足 (n={len(reg_data)}), 跳过")
                continue

            # 标准化
            reg_data['sentiment_z'] = (reg_data['sentiment_score'] - reg_data['sentiment_score'].mean()) / reg_data['sentiment_score'].std()

            # 单期收益回归
            X = sm.add_constant(reg_data[['sentiment_z']])
            y = reg_data[f'return_t{h}']
            model_single = sm.OLS(y, X).fit(cov_type='HC1')

            # 累积收益回归
            y_cum = reg_data[f'cum_return_t{h}']
            model_cum = sm.OLS(y_cum, X).fit(cov_type='HC1')

            # 保存结果
            result = {
                'horizon': h,
                'n_obs': len(reg_data),
                'coef_single': model_single.params['sentiment_z'],
                'tstat_single': model_single.tvalues['sentiment_z'],
                'pval_single': model_single.pvalues['sentiment_z'],
                'r2_single': model_single.rsquared,
                'coef_cum': model_cum.params['sentiment_z'],
                'tstat_cum': model_cum.tvalues['sentiment_z'],
                'pval_cum': model_cum.pvalues['sentiment_z'],
                'r2_cum': model_cum.rsquared
            }

            results_list.append(result)

            # 输出
            self.logger.info(f"\nT+{h}期:")
            self.logger.info(f"  样本量: {result['n_obs']}")
            self.logger.info(f"  单期收益系数: β={result['coef_single']:.6f} (t={result['tstat_single']:.3f}, p={result['pval_single']:.4f})")
            self.logger.info(f"  累积收益系数: β={result['coef_cum']:.6f} (t={result['tstat_cum']:.3f}, p={result['pval_cum']:.4f})")

        return pd.DataFrame(results_list)

    def _calculate_cumulative_effects(self, data: pd.DataFrame) -> Dict:
        """
        计算累积效应

        Args:
            data: 数据

        Returns:
            累积效应结果
        """
        cumulative = {}

        for h in self.horizons:
            cum_col = f'cum_return_t{h}'
            if cum_col in data.columns:
                mean_cum_return = data[cum_col].mean()
                cumulative[h] = mean_cum_return

        return cumulative

    def _analyze_decay_pattern(self, horizon_results: pd.DataFrame) -> Dict:
        """
        分析时间衰减模式

        Args:
            horizon_results: 时间窗口结果

        Returns:
            衰减模式分析
        """
        self.logger.info("\n" + "-" * 60)
        self.logger.info("时间衰减模式分析")
        self.logger.info("-" * 60)

        if len(horizon_results) < 3:
            self.logger.warning("时间窗口数量不足，跳过衰减分析")
            return {}

        # 指数衰减拟合: coef(t) = a * exp(-b * t)
        from scipy.optimize import curve_fit

        def exp_decay(t, a, b):
            return a * np.exp(-b * t)

        try:
            popt, _ = curve_fit(
                exp_decay,
                horizon_results['horizon'],
                np.abs(horizon_results['coef_single']),
                p0=[0.01, 0.1]
            )

            decay_result = {
                'decay_rate': popt[1],
                'initial_effect': popt[0],
                'half_life': np.log(2) / popt[1] if popt[1] > 0 else np.inf
            }

            self.logger.info(f"衰减率: {decay_result['decay_rate']:.4f}")
            self.logger.info(f"半衰期: {decay_result['half_life']:.2f}天")

            return decay_result

        except Exception as e:
            self.logger.warning(f"衰减拟合失败: {e}")
            return {}

    def _prepare_plot_data(self, horizon_results: pd.DataFrame) -> pd.DataFrame:
        """准备绘图数据"""
        return horizon_results

    def _print_summary(self) -> None:
        """打印汇总"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("长期效应分析总结")
        self.logger.info("=" * 60)

        horizon_res = self.results['horizon_results']

        if len(horizon_res) > 0:
            # 找出效应最强的时间窗口
            strongest = horizon_res.loc[horizon_res['coef_cum'].abs().idxmax()]
            self.logger.info(f"累积效应最强期: T+{strongest['horizon']}")
            self.logger.info(f"  系数: {strongest['coef_cum']:.6f}")
            self.logger.info(f"  t统计量: {strongest['tstat_cum']:.3f}")

            # 效应持续性
            sig_horizons = horizon_res[horizon_res['pval_cum'] < 0.05]
            if len(sig_horizons) > 0:
                max_sig_horizon = sig_horizons['horizon'].max()
                self.logger.info(f"\n效应持续至: T+{max_sig_horizon}期")
            else:
                self.logger.info("\n无显著长期效应")
