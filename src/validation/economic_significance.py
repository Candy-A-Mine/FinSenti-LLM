"""
经济显著性分析模块 (Economic Significance Analysis)

该模块提供基于情感的交易策略回测，评估经济显著性。

主要类:
- TradingStrategyBacktest: 交易策略回测器

作者: SuZX
"""

import os
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import setup_logger


class TradingStrategyBacktest:
    """
    交易策略回测器

    基于情感信号的交易策略回测，评估经济显著性。

    Strategies:
        - Long-Short: 多空策略（情感高做多，情感低做空）
        - Long-Only: 仅做多策略（情感高做多，其他持现金）
        - Benchmark: 买入持有策略

    Performance Metrics:
        - 年化收益率
        - Sharpe比率
        - 最大回撤
        - 胜率
        - Calmar比率

    Example:
        >>> backtester = TradingStrategyBacktest()
        >>> results = backtester.run(data, sentiment_col='sentiment_score')
        >>> backtester.plot_cumulative_returns()
    """

    def __init__(self, threshold_high: float = 0.3, threshold_low: float = -0.3):
        """
        初始化回测器

        Args:
            threshold_high: 做多阈值（情感 > threshold_high 时做多）
            threshold_low: 做空阈值（情感 < threshold_low 时做空）
        """
        self.threshold_high = threshold_high
        self.threshold_low = threshold_low
        self.logger = setup_logger("TradingStrategy")
        self.results = {}

    def run(
        self,
        data: pd.DataFrame,
        sentiment_col: str = 'sentiment_score',
        return_col: str = 'return_t1',
        by_stock: bool = True
    ) -> Dict:
        """
        运行交易策略回测

        Args:
            data: 数据框（需包含sentiment_col和return_col）
            sentiment_col: 情感分数列名
            return_col: 收益率列名
            by_stock: 是否按股票分别回测

        Returns:
            回测结果字典
        """
        self.logger.info("=" * 60)
        self.logger.info("交易策略回测（经济显著性分析）")
        self.logger.info("=" * 60)

        data = data.copy()

        # 整体回测
        overall_results = self._backtest_strategy(
            data, sentiment_col, return_col, name="Overall"
        )
        self.results['overall'] = overall_results

        # 按股票回测
        if by_stock and 'code' in data.columns:
            stock_results = {}
            for code in data['code'].unique():
                stock_data = data[data['code'] == code]
                name = stock_data['name'].iloc[0] if 'name' in stock_data.columns else str(code)
                result = self._backtest_strategy(
                    stock_data, sentiment_col, return_col, name=name
                )
                stock_results[code] = result

            self.results['by_stock'] = stock_results

        # 生成对比表
        self._generate_comparison_table()

        return self.results

    def _backtest_strategy(
        self,
        data: pd.DataFrame,
        sentiment_col: str,
        return_col: str,
        name: str = "Strategy"
    ) -> Dict:
        """
        回测单个策略

        Args:
            data: 数据框
            sentiment_col: 情感列
            return_col: 收益列
            name: 策略名称

        Returns:
            策略结果字典
        """
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"回测策略: {name}")
        self.logger.info(f"{'='*60}")

        # 清理数据
        data = data[[sentiment_col, return_col]].dropna()
        n = len(data)

        if n < 10:
            self.logger.warning(f"{name}: 样本量不足 (n={n})")
            return {}

        # === 策略1: 多空策略 (Long-Short) ===
        data['signal'] = 0
        data.loc[data[sentiment_col] > self.threshold_high, 'signal'] = 1  # 做多
        data.loc[data[sentiment_col] < self.threshold_low, 'signal'] = -1  # 做空

        data['strategy_ls_return'] = data['signal'] * data[return_col]

        # === 策略2: 仅做多策略 (Long-Only) ===
        data['signal_long'] = 0
        data.loc[data[sentiment_col] > self.threshold_high, 'signal_long'] = 1  # 做多
        # 其他时间持有现金（收益为0）

        data['strategy_long_return'] = data['signal_long'] * data[return_col]

        # === 基准: 买入持有 (Buy-and-Hold) ===
        data['benchmark_return'] = data[return_col]

        # 计算性能指标
        results = {}

        # 多空策略
        results['long_short'] = self._calculate_performance(
            data['strategy_ls_return'],
            strategy_name="多空策略"
        )

        # 仅做多策略
        results['long_only'] = self._calculate_performance(
            data['strategy_long_return'],
            strategy_name="仅做多策略"
        )

        # 买入持有（使用'benchmark'键名以匹配绘图函数）
        results['benchmark'] = self._calculate_performance(
            data['benchmark_return'],
            strategy_name="买入持有"
        )

        # 交易统计
        results['trading_stats'] = {
            'n_obs': n,
            'n_long': (data['signal'] == 1).sum(),
            'n_short': (data['signal'] == -1).sum(),
            'n_neutral': (data['signal'] == 0).sum(),
            'pct_long': (data['signal'] == 1).mean() * 100,
            'pct_short': (data['signal'] == -1).mean() * 100,
            'pct_neutral': (data['signal'] == 0).mean() * 100
        }

        self.logger.info(f"\n交易统计:")
        self.logger.info(f"  样本量: {results['trading_stats']['n_obs']}")
        self.logger.info(f"  做多天数: {results['trading_stats']['n_long']} ({results['trading_stats']['pct_long']:.1f}%)")
        self.logger.info(f"  做空天数: {results['trading_stats']['n_short']} ({results['trading_stats']['pct_short']:.1f}%)")
        self.logger.info(f"  中性天数: {results['trading_stats']['n_neutral']} ({results['trading_stats']['pct_neutral']:.1f}%)")

        # 保存收益序列用于绘图
        results['returns_series'] = data[['strategy_ls_return', 'strategy_long_return', 'benchmark_return']].copy()

        return results

    def _calculate_performance(
        self,
        returns: pd.Series,
        strategy_name: str = "Strategy"
    ) -> Dict:
        """
        计算策略性能指标

        Args:
            returns: 收益率序列
            strategy_name: 策略名称

        Returns:
            性能指标字典
        """
        # 基础统计
        mean_return = returns.mean()
        std_return = returns.std()
        n = len(returns)

        # 年化指标（假设252个交易日）
        annualized_return = mean_return * 252
        annualized_vol = std_return * np.sqrt(252)

        # Sharpe比率（假设无风险利率为0）
        sharpe_ratio = (annualized_return / annualized_vol) if annualized_vol > 0 else 0

        # 累计收益
        cumulative_returns = (1 + returns).cumprod() - 1
        total_return = cumulative_returns.iloc[-1]

        # 最大回撤
        wealth = (1 + returns).cumprod()
        peak = wealth.cummax()
        drawdown = (wealth - peak) / peak
        max_drawdown = drawdown.min()

        # Calmar比率
        calmar_ratio = (annualized_return / abs(max_drawdown)) if max_drawdown != 0 else 0

        # 胜率
        win_rate = (returns > 0).mean()

        # 盈亏比
        avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
        avg_loss = returns[returns < 0].mean() if (returns < 0).any() else 0
        profit_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else np.inf

        results = {
            'mean_return': mean_return,
            'std_return': std_return,
            'annualized_return': annualized_return,
            'annualized_vol': annualized_vol,
            'sharpe_ratio': sharpe_ratio,
            'total_return': total_return,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'profit_loss_ratio': profit_loss_ratio,
            'n_obs': n,
            # 添加绘图所需的数据
            'cumulative_returns': cumulative_returns,
            'drawdown': drawdown,
            'metrics': {
                'annual_return': annualized_return,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_drawdown,
                'calmar_ratio': calmar_ratio,
                'win_rate': win_rate
            }
        }

        # 打印结果
        self.logger.info(f"\n{strategy_name}:")
        self.logger.info(f"  年化收益率: {annualized_return*100:+.2f}%")
        self.logger.info(f"  年化波动率: {annualized_vol*100:.2f}%")
        self.logger.info(f"  Sharpe比率: {sharpe_ratio:.3f}")
        self.logger.info(f"  最大回撤: {max_drawdown*100:.2f}%")
        self.logger.info(f"  Calmar比率: {calmar_ratio:.3f}")
        self.logger.info(f"  胜率: {win_rate*100:.1f}%")
        self.logger.info(f"  盈亏比: {profit_loss_ratio:.2f}")

        return results

    def _generate_comparison_table(self) -> pd.DataFrame:
        """生成策略对比表"""
        if 'overall' not in self.results:
            return pd.DataFrame()

        rows = []

        # 整体策略
        overall = self.results['overall']
        for strat_name, strat_key in [
            ("多空策略", "long_short"),
            ("仅做多策略", "long_only"),
            ("买入持有", "buy_hold")
        ]:
            if strat_key in overall:
                perf = overall[strat_key]
                rows.append({
                    '策略': strat_name,
                    '年化收益': f"{perf['annualized_return']*100:+.2f}%",
                    'Sharpe': f"{perf['sharpe_ratio']:.3f}",
                    '最大回撤': f"{perf['max_drawdown']*100:.2f}%",
                    '胜率': f"{perf['win_rate']*100:.1f}%"
                })

        comparison_df = pd.DataFrame(rows)

        self.logger.info("\n" + "="*60)
        self.logger.info("策略对比表")
        self.logger.info("="*60)
        self.logger.info("\n" + comparison_df.to_string(index=False))

        self.results['comparison_table'] = comparison_df

        return comparison_df

    def plot_cumulative_returns(
        self,
        stock_code: Optional[str] = None,
        figsize: Tuple[int, int] = None,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        绘制累计收益曲线 (Journal-quality version)

        Args:
            stock_code: 股票代码（None表示整体）
            figsize: 图表尺寸 (如果为 None，使用期刊标准尺寸)
            save_path: 保存路径

        Returns:
            Figure对象
        """
        from src.utils.journal_style import (
            JOURNAL_COLORS, get_figure_size, save_figure
        )

        # 选择数据
        if stock_code is None:
            results = self.results.get('overall', {})
            title = "Overall Trading Strategy Performance"
        else:
            results = self.results.get('by_stock', {}).get(stock_code, {})
            title = f"{stock_code} Trading Strategy Performance"

        if 'returns_series' not in results:
            self.logger.warning("没有收益序列数据")
            return None

        returns_df = results['returns_series']

        # 计算累计收益
        cum_ls = (1 + returns_df['strategy_ls_return']).cumprod() - 1
        cum_long = (1 + returns_df['strategy_long_return']).cumprod() - 1
        cum_bh = (1 + returns_df['benchmark_return']).cumprod() - 1

        # 使用期刊标准尺寸
        if figsize is None:
            figsize = get_figure_size(width='double', aspect_ratio=0.5)

        fig, ax = plt.subplots(figsize=figsize, dpi=150)

        # 使用期刊配色
        ax.plot(cum_ls.values * 100, label='Long-Short', linewidth=1.5, color=JOURNAL_COLORS[0])
        ax.plot(cum_long.values * 100, label='Long-Only', linewidth=1.5, color=JOURNAL_COLORS[2])
        ax.plot(cum_bh.values * 100, label='Buy-Hold', linewidth=1.5, color=JOURNAL_COLORS[6], linestyle='--')

        ax.axhline(y=0, color='black', linestyle=':', linewidth=0.8)
        ax.set_xlabel('Trading Days', fontweight='bold')
        ax.set_ylabel('Cumulative Return (%)', fontweight='bold')
        ax.set_title(title, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3, linestyle=':')

        # 添加性能标注
        if 'long_short' in results:
            perf = results['long_short']
            info_text = (
                f"Annual Return: {perf['annualized_return']*100:+.2f}%\n"
                f"Sharpe: {perf['sharpe_ratio']:.3f}\n"
                f"Max DD: {perf['max_drawdown']*100:.2f}%"
            )
            ax.text(
                0.02, 0.98, info_text,
                transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                         edgecolor='#CCCCCC', alpha=0.9)
            )

        plt.tight_layout()

        if save_path:
            # 使用 300 DPI 保存
            fig.savefig(save_path, dpi=300, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            self.logger.info(f"图表已保存: {save_path}")

        return fig


__all__ = ["TradingStrategyBacktest"]
