"""
新闻数量效应分析模块 (News Volume Effect Analysis)

该模块分析新闻数量对情感-收益关系的调节作用。

核心假说:
- H1 (信息聚合假说): 新闻数量越多,情感信号越强,收益反应越大
- H2 (信息过载假说): 新闻数量过多会导致信息过载,削弱情感效应

主要类:
- NewsVolumeEffectAnalyzer: 新闻数量效应分析器

作者: SuZX
"""

import os
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseAnalyzer, setup_logger


class NewsVolumeEffectAnalyzer(BaseAnalyzer):
    """
    新闻数量效应分析器

    分析单日新闻数量对情感-收益关系的调节作用。

    方法:
    1. 计算每日新闻数量
    2. 按新闻数量分组(低/中/高)
    3. 分组计算情感-收益相关性
    4. 检验组间差异显著性
    5. 回归分析交互效应

    Attributes:
        logger (logging.Logger): 日志记录器
        results (Dict): 分析结果

    Example:
        >>> analyzer = NewsVolumeEffectAnalyzer()
        >>> results = analyzer.analyze(merged_data)
        >>> print(results['trend_test']['p_value'])
    """

    def __init__(self):
        """初始化新闻数量效应分析器"""
        super().__init__()
        self.logger = setup_logger("NewsVolumeEffect")
        self.results = {}

    def analyze(self, data: pd.DataFrame) -> Dict:
        """
        执行新闻数量效应分析

        Args:
            data: 合并后的数据，需包含:
                - date: 日期
                - code: 股票代码
                - sentiment_score: 情感分数
                - return_t1: 次日收益
                - news_count: (可选)新闻数量,如无则自动计算

        Returns:
            分析结果字典，包含:
            - daily_news_count: 每日新闻数量统计
            - groups: {group_name: {corr, p, n, mean_volume}}
            - trend_test: 线性趋势检验结果
            - interaction_regression: 交互效应回归
            - plot_data: 可视化数据
        """
        self.logger.info("=" * 60)
        self.logger.info("新闻数量效应分析")
        self.logger.info("=" * 60)

        # 确保数据有必要的列
        required_cols = ['date', 'code', 'sentiment_score', 'return_t1']
        for col in required_cols:
            if col not in data.columns:
                raise ValueError(f"数据缺少必要列: {col}")

        # 检查是否已有 news_count 列
        if 'news_count' in data.columns:
            self.logger.info("使用数据中已有的 news_count 列")
            data_with_volume = data.copy()
            # 创建 daily_news 用于统计输出
            daily_news = data_with_volume.groupby(['date', 'code']).agg({
                'news_count': 'first',
                'sentiment_score': 'mean',
                'return_t1': 'first'
            }).reset_index()
            daily_news.columns = ['date', 'code', 'news_count', 'sentiment_mean', 'return_t1']
        else:
            self.logger.info("数据中无 news_count 列，重新计算")
            # 1. 计算每日新闻数量
            daily_news = self._calculate_daily_news_count(data)

            # 2. 将新闻数量合并回原数据
            data_with_volume = data.copy()
            data_with_volume = data_with_volume.merge(
                daily_news[['date', 'code', 'news_count']],
                on=['date', 'code'],
                how='left'
            )

        # 输出统计信息
        self.logger.info(f"数据日期范围: {data_with_volume['date'].min()} 至 {data_with_volume['date'].max()}")
        self.logger.info(f"总样本量: {len(data_with_volume)}")
        self.logger.info(f"平均每日新闻数: {data_with_volume['news_count'].mean():.2f}")
        self.logger.info(f"新闻数量范围: {int(data_with_volume['news_count'].min())} - {int(data_with_volume['news_count'].max())}")

        # 3. 按新闻数量分组
        group_results = self._group_analysis(data_with_volume)

        # 4. 线性趋势检验
        trend_test = self._test_linear_trend(group_results)

        # 5. 交互效应回归
        interaction_reg = self._interaction_regression(data_with_volume)

        # 6. 二次效应检验(倒U型)
        quadratic_test = self._test_quadratic_effect(data_with_volume)

        # 整合结果
        self.results = {
            'daily_news_count': daily_news,
            'groups': group_results,
            'trend_test': trend_test,
            'interaction_regression': interaction_reg,
            'quadratic_test': quadratic_test,
            'plot_data': self._prepare_plot_data(group_results)
        }

        # 输出汇总
        self._print_summary()

        return self.results

    def _calculate_daily_news_count(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算每日每只股票的新闻数量

        Args:
            data: 原始数据

        Returns:
            包含每日新闻数量的DataFrame
        """
        self.logger.info("计算每日新闻数量...")

        # 按日期和股票分组统计新闻数量
        daily_news = data.groupby(['date', 'code']).agg({
            'sentiment_score': ['count', 'mean', 'std'],
            'return_t1': 'first'  # 收益是日期级别的,取第一个即可
        }).reset_index()

        # 重命名列
        daily_news.columns = ['date', 'code', 'news_count', 'sentiment_mean',
                              'sentiment_std', 'return_t1']

        # 填充缺失的标准差(单条新闻时std为NaN)
        daily_news['sentiment_std'].fillna(0, inplace=True)

        self.logger.info(f"数据日期范围: {daily_news['date'].min()} 至 {daily_news['date'].max()}")
        self.logger.info(f"总样本量: {len(daily_news)}")
        self.logger.info(f"平均每日新闻数: {daily_news['news_count'].mean():.2f}")
        self.logger.info(f"新闻数量范围: {daily_news['news_count'].min()} - {daily_news['news_count'].max()}")

        return daily_news

    def _group_analysis(self, data: pd.DataFrame) -> Dict[str, Dict]:
        """
        按新闻数量分组分析

        按33%和67%分位数将数据分为低/中/高三组

        Args:
            data: 包含news_count的数据

        Returns:
            分组分析结果
        """
        self.logger.info("\n" + "-" * 60)
        self.logger.info("按新闻数量分组分析")
        self.logger.info("-" * 60)

        # 计算分位数
        q33 = data['news_count'].quantile(0.33)
        q67 = data['news_count'].quantile(0.67)

        self.logger.info(f"分组阈值: 33%分位={q33:.0f}, 67%分位={q67:.0f}")

        # 分组
        groups = {
            'low': data[data['news_count'] <= q33],
            'medium': data[(data['news_count'] > q33) & (data['news_count'] <= q67)],
            'high': data[data['news_count'] > q67]
        }

        group_names = {'low': '低新闻量', 'medium': '中新闻量', 'high': '高新闻量'}

        results = {}

        for group_key, group_data in groups.items():
            # 同时删除两列中的缺失值,确保长度一致
            valid_data = group_data[['sentiment_score', 'return_t1']].dropna()

            if len(valid_data) < 2:
                # 样本太少,无法计算相关性
                results[group_key] = {
                    'name': group_names[group_key],
                    'corr': np.nan,
                    'p_value': np.nan,
                    'n_samples': len(group_data),
                    'mean_volume': group_data['news_count'].mean(),
                    'volume_range': (group_data['news_count'].min(),
                                    group_data['news_count'].max())
                }
                continue

            # 计算相关性
            corr_result = stats.pearsonr(
                valid_data['sentiment_score'],
                valid_data['return_t1']
            )

            results[group_key] = {
                'name': group_names[group_key],
                'corr': corr_result[0],
                'p_value': corr_result[1],
                'n_samples': len(valid_data),
                'mean_volume': group_data['news_count'].mean(),
                'volume_range': (group_data['news_count'].min(),
                                group_data['news_count'].max())
            }

            # 输出结果
            self.logger.info(f"\n{group_names[group_key]}组:")
            self.logger.info(f"  新闻数量范围: {results[group_key]['volume_range'][0]:.0f} - {results[group_key]['volume_range'][1]:.0f}")
            self.logger.info(f"  平均新闻数: {results[group_key]['mean_volume']:.2f}")
            self.logger.info(f"  样本量: {results[group_key]['n_samples']}")
            self.logger.info(f"  情感-收益相关性: r={results[group_key]['corr']:.4f}")
            self.logger.info(f"  p值: {results[group_key]['p_value']:.4f}")

            if results[group_key]['p_value'] < 0.01:
                self.logger.info("  ✓ 高度显著 (p < 0.01)")
            elif results[group_key]['p_value'] < 0.05:
                self.logger.info("  ✓ 显著 (p < 0.05)")
            elif results[group_key]['p_value'] < 0.1:
                self.logger.info("  ⚠ 边际显著 (p < 0.1)")
            else:
                self.logger.info("  ✗ 不显著")

        return results

    def _test_linear_trend(self, group_results: Dict) -> Dict:
        """
        检验相关系数的线性趋势

        测试H1: 新闻数量越多,相关性越强(单调递增)

        Args:
            group_results: 分组结果

        Returns:
            趋势检验结果
        """
        self.logger.info("\n" + "-" * 60)
        self.logger.info("线性趋势检验")
        self.logger.info("-" * 60)

        # 提取数据
        x = [1, 2, 3]  # 低/中/高编码为1/2/3
        y = [group_results['low']['corr'],
             group_results['medium']['corr'],
             group_results['high']['corr']]

        # 线性回归
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        result = {
            'slope': slope,
            'intercept': intercept,
            'r_squared': r_value ** 2,
            'p_value': p_value,
            'std_err': std_err
        }

        self.logger.info(f"趋势斜率: {slope:.6f}")
        self.logger.info(f"R²: {r_value**2:.4f}")
        self.logger.info(f"p值: {p_value:.4f}")

        if slope > 0 and p_value < 0.05:
            self.logger.info("✓ 支持H1 (信息聚合假说): 新闻数量越多,情感效应越强")
        elif slope < 0 and p_value < 0.05:
            self.logger.info("✓ 支持H2 (信息过载假说): 新闻数量越多,情感效应越弱")
        else:
            self.logger.info("✗ 未检测到显著线性趋势")

        return result

    def _interaction_regression(self, data: pd.DataFrame) -> Dict:
        """
        交互效应回归分析

        模型: return_t1 ~ sentiment_score + news_count + sentiment × news_count

        Args:
            data: 包含所有变量的数据

        Returns:
            回归结果
        """
        self.logger.info("\n" + "-" * 60)
        self.logger.info("交互效应回归")
        self.logger.info("-" * 60)

        # 标准化变量(便于解释交互项)
        data_reg = data.copy()
        data_reg['sentiment_z'] = (data_reg['sentiment_score'] - data_reg['sentiment_score'].mean()) / data_reg['sentiment_score'].std()
        data_reg['volume_z'] = (data_reg['news_count'] - data_reg['news_count'].mean()) / data_reg['news_count'].std()
        data_reg['interaction'] = data_reg['sentiment_z'] * data_reg['volume_z']

        # 移除缺失值
        data_reg = data_reg[['return_t1', 'sentiment_z', 'volume_z', 'interaction']].dropna()

        # 回归模型
        X = sm.add_constant(data_reg[['sentiment_z', 'volume_z', 'interaction']])
        y = data_reg['return_t1']

        model = sm.OLS(y, X).fit(cov_type='HC1')

        # 提取结果
        result = {
            'coef_sentiment': model.params['sentiment_z'],
            'coef_volume': model.params['volume_z'],
            'coef_interaction': model.params['interaction'],
            'tstat_interaction': model.tvalues['interaction'],
            'pval_interaction': model.pvalues['interaction'],
            'r_squared': model.rsquared,
            'n_obs': int(model.nobs),
            'full_summary': str(model.summary())
        }

        self.logger.info(f"样本量: {result['n_obs']}")
        self.logger.info(f"R²: {result['r_squared']:.4f}")
        self.logger.info(f"\n回归系数:")
        self.logger.info(f"  情感主效应: β={result['coef_sentiment']:.6f} (t={model.tvalues['sentiment_z']:.3f}, p={model.pvalues['sentiment_z']:.4f})")
        self.logger.info(f"  新闻量主效应: β={result['coef_volume']:.6f} (t={model.tvalues['volume_z']:.3f}, p={model.pvalues['volume_z']:.4f})")
        self.logger.info(f"  交互效应: β={result['coef_interaction']:.6f} (t={result['tstat_interaction']:.3f}, p={result['pval_interaction']:.4f})")

        if result['pval_interaction'] < 0.05:
            if result['coef_interaction'] > 0:
                self.logger.info("✓ 交互效应显著为正: 新闻数量增强情感效应 (支持信息聚合假说)")
            else:
                self.logger.info("✓ 交互效应显著为负: 新闻数量削弱情感效应 (支持信息过载假说)")
        else:
            self.logger.info("✗ 交互效应不显著")

        return result

    def _test_quadratic_effect(self, data: pd.DataFrame) -> Dict:
        """
        检验二次效应(倒U型关系)

        测试非线性关系: 适度新闻量最优,过少或过多都不利

        Args:
            data: 数据

        Returns:
            二次效应检验结果
        """
        self.logger.info("\n" + "-" * 60)
        self.logger.info("二次效应检验 (倒U型)")
        self.logger.info("-" * 60)

        # 标准化
        data_reg = data.copy()
        data_reg['sentiment_z'] = (data_reg['sentiment_score'] - data_reg['sentiment_score'].mean()) / data_reg['sentiment_score'].std()
        data_reg['volume_z'] = (data_reg['news_count'] - data_reg['news_count'].mean()) / data_reg['news_count'].std()
        data_reg['volume_sq'] = data_reg['volume_z'] ** 2
        data_reg['interaction'] = data_reg['sentiment_z'] * data_reg['volume_z']
        data_reg['interaction_sq'] = data_reg['sentiment_z'] * data_reg['volume_sq']

        # 移除缺失值
        data_reg = data_reg[['return_t1', 'sentiment_z', 'volume_z', 'volume_sq',
                             'interaction', 'interaction_sq']].dropna()

        # 二次回归模型
        X = sm.add_constant(data_reg[['sentiment_z', 'volume_z', 'volume_sq',
                                      'interaction', 'interaction_sq']])
        y = data_reg['return_t1']

        model = sm.OLS(y, X).fit(cov_type='HC1')

        result = {
            'coef_volume_sq': model.params['volume_sq'],
            'pval_volume_sq': model.pvalues['volume_sq'],
            'coef_interaction_sq': model.params['interaction_sq'],
            'pval_interaction_sq': model.pvalues['interaction_sq'],
            'r_squared': model.rsquared
        }

        self.logger.info(f"新闻量二次项: β={result['coef_volume_sq']:.6f} (p={result['pval_volume_sq']:.4f})")
        self.logger.info(f"交互二次项: β={result['coef_interaction_sq']:.6f} (p={result['pval_interaction_sq']:.4f})")

        if result['pval_interaction_sq'] < 0.05:
            if result['coef_interaction_sq'] < 0:
                self.logger.info("✓ 检测到倒U型关系: 适度新闻量效果最佳")
            else:
                self.logger.info("✓ 检测到U型关系: 极端新闻量效果较好")
        else:
            self.logger.info("✗ 未检测到显著二次效应")

        return result

    def _prepare_plot_data(self, group_results: Dict) -> pd.DataFrame:
        """
        准备可视化数据

        Args:
            group_results: 分组结果

        Returns:
            可视化用DataFrame
        """
        plot_data = pd.DataFrame([
            {
                'group': '低新闻量',
                'group_code': 'low',
                'mean_volume': group_results['low']['mean_volume'],
                'correlation': group_results['low']['corr'],
                'p_value': group_results['low']['p_value'],
                'n_samples': group_results['low']['n_samples'],
                'significant': group_results['low']['p_value'] < 0.05
            },
            {
                'group': '中新闻量',
                'group_code': 'medium',
                'mean_volume': group_results['medium']['mean_volume'],
                'correlation': group_results['medium']['corr'],
                'p_value': group_results['medium']['p_value'],
                'n_samples': group_results['medium']['n_samples'],
                'significant': group_results['medium']['p_value'] < 0.05
            },
            {
                'group': '高新闻量',
                'group_code': 'high',
                'mean_volume': group_results['high']['mean_volume'],
                'correlation': group_results['high']['corr'],
                'p_value': group_results['high']['p_value'],
                'n_samples': group_results['high']['n_samples'],
                'significant': group_results['high']['p_value'] < 0.05
            }
        ])

        return plot_data

    def _print_summary(self) -> None:
        """打印分析汇总"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("新闻数量效应分析总结")
        self.logger.info("=" * 60)

        groups = self.results['groups']
        trend = self.results['trend_test']
        interaction = self.results['interaction_regression']

        # 相关性变化
        corr_low = groups['low']['corr']
        corr_high = groups['high']['corr']
        corr_change = corr_high - corr_low

        self.logger.info(f"相关性变化: {corr_low:.4f} (低) → {corr_high:.4f} (高), 变化={corr_change:+.4f}")
        self.logger.info(f"线性趋势斜率: {trend['slope']:.6f} (p={trend['p_value']:.4f})")
        self.logger.info(f"交互效应系数: {interaction['coef_interaction']:.6f} (p={interaction['pval_interaction']:.4f})")

        # 结论
        self.logger.info("\n主要发现:")
        if trend['slope'] > 0 and trend['p_value'] < 0.05:
            self.logger.info("1. 新闻数量越多,情感对收益的预测力越强")
            self.logger.info("   → 支持信息聚合假说")
        elif trend['slope'] < 0 and trend['p_value'] < 0.05:
            self.logger.info("1. 新闻数量越多,情感效应越弱")
            self.logger.info("   → 支持信息过载假说")
        else:
            self.logger.info("1. 未检测到显著的新闻数量效应")

        if interaction['pval_interaction'] < 0.05:
            self.logger.info("2. 情感×新闻量交互效应显著")
        else:
            self.logger.info("2. 交互效应不显著")


def plot_news_volume_effect(
    volume_results: Dict,
    visualizer,
    title: str = "News Volume Moderating Effect on Sentiment"
) -> None:
    """
    绘制新闻数量效应图 (Journal-quality English version)

    Args:
        volume_results: NewsVolumeEffectAnalyzer的结果
        visualizer: FinanceVisualizer实例
        title: 图表标题
    """
    import matplotlib.pyplot as plt
    from src.utils.journal_style import (
        JOURNAL_COLORS, SEMANTIC_COLORS, get_figure_size,
        get_significance_marker, expand_ylim_for_labels,
        safe_bar_label, style_table
    )

    # 使用期刊标准尺寸 (double column, complex figure)
    figsize = get_figure_size(width='double', aspect_ratio=0.7)
    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=150)
    fig.suptitle(title, fontweight='bold')

    plot_data = volume_results['plot_data']
    groups = volume_results['groups']

    # 英文组名映射
    group_labels_en = {
        '低新闻量': 'Low Volume',
        '中新闻量': 'Medium Volume',
        '高新闻量': 'High Volume'
    }
    group_names = [group_labels_en.get(g, g) for g in plot_data['group']]

    # 子图1: 相关系数柱状图
    ax1 = axes[0, 0]
    colors = [JOURNAL_COLORS[0] if sig else SEMANTIC_COLORS['neutral']
              for sig in plot_data['significant']]

    bars = ax1.bar(group_names, plot_data['correlation'],
                   color=colors, alpha=0.85, edgecolor='white', linewidth=1.0)
    ax1.set_ylabel('Sentiment-Return Correlation')
    ax1.set_title('(a) Correlation by Group', fontweight='bold')
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax1.grid(True, alpha=0.3, axis='y', linestyle=':')

    # 使用 expand_ylim_for_labels 扩展Y轴
    expand_ylim_for_labels(ax1, bottom_ratio=0.15, top_ratio=0.3)

    # 生成显著性标记列表
    sig_markers = [get_significance_marker(p) for p in plot_data['p_value']]

    # 使用 safe_bar_label 添加标签
    safe_bar_label(ax1, bars, values=list(plot_data['correlation']), fmt="{:.3f}",
                   offset_ratio=0.03, sig_markers=sig_markers, sig_offset_ratio=0.1)

    # 子图2: 趋势线
    ax2 = axes[0, 1]
    x = [1, 2, 3]
    y = plot_data['correlation'].values

    ax2.plot(x, y, marker='o', markersize=8, linewidth=2, color=JOURNAL_COLORS[3])
    ax2.set_xticks(x)
    ax2.set_xticklabels(group_names)
    ax2.set_ylabel('Correlation')
    ax2.set_title('(b) Correlation Trend', fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle=':')

    # 添加线性拟合
    trend = volume_results['trend_test']
    fit_y = [trend['intercept'] + trend['slope'] * xi for xi in x]
    ax2.plot(x, fit_y, linestyle='--', color=JOURNAL_COLORS[1], linewidth=2,
            label=f"Trend (p={trend['p_value']:.3f})")
    ax2.legend(loc='best')

    # 子图3: 样本量分布
    ax3 = axes[1, 0]
    ax3.bar(group_names, plot_data['n_samples'],
           color=SEMANTIC_COLORS['positive'], alpha=0.85, edgecolor='white', linewidth=1.0)
    ax3.set_ylabel('Sample Size')
    ax3.set_title('(c) Sample Size by Group', fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y', linestyle=':')

    n_max = max(plot_data['n_samples'])
    for i, (group, n) in enumerate(zip(group_names, plot_data['n_samples'])):
        ax3.text(i, n + n_max * 0.02, str(n), ha='center', va='bottom', fontweight='bold')

    # 子图4: 统计汇总表
    ax4 = axes[1, 1]
    ax4.axis('off')

    table_data = [['Metric', 'Low Vol.', 'Medium Vol.', 'High Vol.']]
    table_data.append([
        'Mean News',
        f"{groups['low']['mean_volume']:.1f}",
        f"{groups['medium']['mean_volume']:.1f}",
        f"{groups['high']['mean_volume']:.1f}"
    ])
    table_data.append([
        'Correlation',
        f"{groups['low']['corr']:.4f}",
        f"{groups['medium']['corr']:.4f}",
        f"{groups['high']['corr']:.4f}"
    ])
    table_data.append([
        'p-value',
        f"{groups['low']['p_value']:.4f}",
        f"{groups['medium']['p_value']:.4f}",
        f"{groups['high']['p_value']:.4f}"
    ])

    table = ax4.table(cellText=table_data, cellLoc='center', loc='center',
                     bbox=[0, 0.2, 1, 0.6])

    # 使用统一的表格样式
    style_table(table, header_row=0, alt_rows=True)
    table.scale(1, 1.8)

    # 添加结论文本
    interaction = volume_results['interaction_regression']
    conclusion = f"Interaction: β={interaction['coef_interaction']:.6f}, p={interaction['pval_interaction']:.4f}"
    ax4.text(0.5, 0.08, conclusion, ha='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=SEMANTIC_COLORS['highlight'],
                     alpha=0.3, edgecolor='none'))
    ax4.set_title('(d) Summary Statistics', fontweight='bold')

    plt.tight_layout()
    visualizer.current_figure = fig
    return fig
