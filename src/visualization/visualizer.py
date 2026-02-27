"""
可视化模块 (Visualization Module)

该模块提供金融数据分析的可视化功能。

主要类:
- FinanceVisualizer: 金融数据可视化器
- ReportGenerator: 分析报告生成器

作者: SuZX
"""

import os
import sys
from typing import Dict, List, Optional, Any, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.figure import Figure
from matplotlib.axes import Axes

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseVisualizer, setup_logger
from config import VIS_CONFIG, VisualizationConfig, OUTPUT_DIR

# 导入期刊样式模块
from utils.journal_style import (
    JOURNAL_COLORS,
    SEMANTIC_COLORS,
    TABLE_STYLE_PARAMS,
    create_figure,
    save_figure,
    get_figure_size,
    add_panel_label,
    auto_rotate_labels,
    add_value_labels,
    translate,
    safe_annotate,
    safe_bar_label,
    format_date_axis,
    style_table,
    get_significance_marker,
    expand_ylim_for_labels,
)

# 统一颜色常量引用 (避免硬编码)
COLOR_PRIMARY = JOURNAL_COLORS[0]      # #0077BB - Blue
COLOR_SECONDARY = JOURNAL_COLORS[1]    # #33BBEE - Cyan
COLOR_TERTIARY = JOURNAL_COLORS[2]     # #009988 - Teal
COLOR_ACCENT = JOURNAL_COLORS[3]       # #EE7733 - Orange
COLOR_POSITIVE = SEMANTIC_COLORS['positive']   # Green
COLOR_NEGATIVE = SEMANTIC_COLORS['negative']   # Red
COLOR_NEUTRAL = SEMANTIC_COLORS['neutral']     # Gray
COLOR_HIGHLIGHT = SEMANTIC_COLORS['highlight'] # Orange


class FinanceVisualizer(BaseVisualizer):
    """
    金融数据可视化器

    提供多种图表绘制方法，用于展示分析结果。

    期刊级样式说明:
        本可视化器使用 ``utils/journal_style`` 模块提供的统一样式配置，
        确保所有图表符合学术期刊出版标准：

        **颜色常量** (来自 JOURNAL_COLORS):
            - COLOR_PRIMARY (#0077BB): 主色调，用于主要数据系列
            - COLOR_POSITIVE (绿色): 正向指标（收益上涨、情感正面）
            - COLOR_NEGATIVE (红色): 负向指标（收益下跌、情感负面）
            - COLOR_NEUTRAL (灰色): 中性/不显著

        **辅助函数** (来自 journal_style):
            - ``safe_bar_label(ax, bars, fmt, sig_markers)``: 安全添加柱状图标签，
              自动处理Y轴范围和标签位置，避免溢出
            - ``safe_annotate(ax, text, xy, xytext)``: 安全添加注释，自动检测边界
            - ``expand_ylim_for_labels(ax, top_ratio)``: 扩展Y轴为标签留出空间
            - ``format_date_axis(ax, interval_months)``: 格式化日期轴
            - ``get_significance_marker(p_value)``: 获取显著性星号标记 (*, **, ***)
            - ``style_table(table, header_row)``: 美化表格样式

    Supported Charts:
        - 时间序列图: 股价、情感分数走势 (plot_time_series, plot_dual_axis)
        - 相关性图: 散点图、热力图 (plot_scatter, plot_correlation_heatmap)
        - 分布图: 直方图、箱线图
        - 对比图: 柱状图、模型性能对比 (plot_bar_comparison, plot_model_comparison)
        - 高级图: Granger因果、面板系数、SHAP分析、回归诊断等

    Attributes:
        vis_config (VisualizationConfig): 可视化配置
        logger (logging.Logger): 日志记录器
        figures (Dict): 已生成的图表字典
        current_figure (Figure): 当前活动图表

    Example:
        >>> visualizer = FinanceVisualizer()
        >>> fig = visualizer.plot_time_series(data, "sentiment_score")
        >>> visualizer.save("sentiment_trend.png")  # 自动输出 PNG + PDF
    """

    def __init__(self, vis_config: Optional[VisualizationConfig] = None):
        """
        初始化可视化器

        Args:
            vis_config (Optional[VisualizationConfig]): 可视化配置
        """
        super().__init__()
        self.vis_config = vis_config or VIS_CONFIG
        self.logger = setup_logger("FinanceVisualizer")
        self.figures: Dict[str, Figure] = {}

        # 应用期刊样式
        self._apply_journal_style()

    def _apply_journal_style(self) -> None:
        """
        应用期刊级绘图样式

        使用 journal_style 模块的统一配置，确保所有图表风格一致。
        """
        from utils.journal_style import apply_journal_style
        apply_journal_style(style='default', verbose=False)
        plt.rcParams["axes.unicode_minus"] = False

    def _create_figure(
        self,
        figsize: Optional[Tuple[int, int]] = None,
        title: str = "",
        width: str = 'single'
    ) -> Tuple[Figure, Axes]:
        """
        创建图表画布

        Args:
            figsize (Optional[Tuple[int, int]]): 图表尺寸 (优先使用)
            title (str): 图表标题
            width (str): 期刊宽度预设 ('single', 'double')

        Returns:
            Tuple[Figure, Axes]: (图表对象, 坐标轴对象)
        """
        if figsize is None:
            # 使用期刊标准尺寸
            figsize = get_figure_size(width=width, aspect_ratio='standard')

        fig, ax = plt.subplots(figsize=figsize, dpi=150)

        if title:
            ax.set_title(title, fontweight="bold")

        return fig, ax

    def plot_time_series(
        self,
        data: pd.DataFrame,
        y_col: str,
        date_col: str = "date",
        title: str = "",
        ylabel: str = "",
        color: str = "steelblue"
    ) -> Figure:
        """
        绘制时间序列图

        Args:
            data (pd.DataFrame): 输入数据
            y_col (str): Y轴列名
            date_col (str): 日期列名
            title (str): 图表标题
            ylabel (str): Y轴标签
            color (str): 线条颜色

        Returns:
            Figure: matplotlib图表对象
        """
        fig, ax = self._create_figure(title=title)

        # 绘制折线图
        ax.plot(
            data[date_col],
            data[y_col],
            color=color,
            linewidth=1.5,
            marker="o",
            markersize=3
        )

        # 设置坐标轴
        ax.set_xlabel("Date", fontsize=12)
        ax.set_ylabel(ylabel or y_col, fontsize=12)

        # 格式化日期轴
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.xticks(rotation=45)

        # 添加网格
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        self.current_figure = fig
        return fig

    def plot_dual_axis(
        self,
        data: pd.DataFrame,
        y1_col: str,
        y2_col: str,
        date_col: str = "date",
        title: str = "",
        y1_label: str = "",
        y2_label: str = ""
    ) -> Figure:
        """
        绘制双Y轴时间序列图（期刊版：含成交量、移动平均和相关性指标）

        Args:
            data (pd.DataFrame): 输入数据
            y1_col (str): 左Y轴列名
            y2_col (str): 右Y轴列名
            date_col (str): 日期列名
            title (str): 图表标题
            y1_label (str): 左Y轴标签
            y2_label (str): 右Y轴标签

        Returns:
            Figure: matplotlib图表对象
        """
        fig = plt.figure(figsize=(14, 7), dpi=150)

        # 主图区域 (股价和情感)
        ax1 = fig.add_axes([0.08, 0.35, 0.84, 0.55])

        # 左Y轴 (股价) - 使用期刊配色
        dates = data[date_col]

        # 绘制股价线
        ax1.plot(dates, data[y1_col], color=COLOR_PRIMARY, linewidth=1.5, label=y1_label or y1_col)

        # 如果有移动平均列，也画上
        if "ma_5" in data.columns:
            ax1.plot(dates, data["ma_5"], color=COLOR_ACCENT, linewidth=1, linestyle="--", alpha=0.7, label="MA5")
        if "ma_20" in data.columns:
            ax1.plot(dates, data["ma_20"], color=JOURNAL_COLORS[4], linewidth=1, linestyle="--", alpha=0.7, label="MA20")

        ax1.set_ylabel(y1_label or y1_col, color=COLOR_PRIMARY, fontweight="bold")
        ax1.tick_params(axis="y", labelcolor=COLOR_PRIMARY)
        ax1.set_xlim(dates.min(), dates.max())

        # 右Y轴 (情感分数)
        ax2 = ax1.twinx()

        # 用柱状图展示情感 (正负分色) - 使用期刊配色
        sentiment = data[y2_col].values
        colors_bar = [COLOR_POSITIVE if s > 0 else COLOR_NEGATIVE for s in sentiment]
        ax2.bar(dates, sentiment, color=colors_bar, alpha=0.35, width=1.5, label=y2_label or y2_col)

        ax2.set_ylabel(y2_label or y2_col, color=COLOR_NEUTRAL, fontweight="bold")
        ax2.axhline(y=0, color="black", linewidth=0.8, linestyle=":")
        ax2.set_ylim(-1, 1)

        # 格式化日期轴 - 使用统一函数
        format_date_axis(ax1, interval_months=3, date_format='%Y-%m', rotation=0)

        # 合并图例
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.9)

        ax1.set_title(title, fontweight="bold")
        ax1.grid(True, alpha=0.3, linestyle=":")

        # 下方子图：成交量（如有）
        if "volume" in data.columns:
            ax3 = fig.add_axes([0.08, 0.1, 0.84, 0.2], sharex=ax1)

            # 成交量柱状图，涨跌分色
            if "return" in data.columns:
                vol_colors = [COLOR_NEGATIVE if r < 0 else COLOR_POSITIVE for r in data["return"]]
            else:
                vol_colors = COLOR_NEUTRAL

            ax3.bar(dates, data["volume"] / 1e6, color=vol_colors, alpha=0.5, width=1.5)
            ax3.set_ylabel("Volume\n(Million)")
            ax3.set_xlabel("Date", fontweight="bold")
            ax3.grid(True, alpha=0.3, linestyle=":", axis="y")

            plt.setp(ax1.get_xticklabels(), visible=False)
        else:
            ax1.set_xlabel("Date", fontweight="bold")

        # 计算相关性并显示
        from scipy import stats
        valid_mask = ~(data[y1_col].isna() | data[y2_col].isna())
        if valid_mask.sum() > 10:
            corr, p_val = stats.pearsonr(data.loc[valid_mask, y1_col], data.loc[valid_mask, y2_col])
            sig = get_significance_marker(p_val)
            ax1.text(0.98, 0.98, f"Correlation: {corr:.3f}{sig}\n(p={p_val:.4f})",
                    transform=ax1.transAxes, ha="right", va="top",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#DEE2E6"))

        self.current_figure = fig
        return fig

    def plot_scatter(
        self,
        data: pd.DataFrame,
        x_col: str,
        y_col: str,
        title: str = "",
        xlabel: str = "",
        ylabel: str = "",
        add_regression: bool = True
    ) -> Figure:
        """
        绘制散点图（期刊版：带回归线、置信区间和分组着色）

        Args:
            data (pd.DataFrame): 输入数据
            x_col (str): X轴列名
            y_col (str): Y轴列名
            title (str): 图表标题
            xlabel (str): X轴标签
            ylabel (str): Y轴标签
            add_regression (bool): 是否添加回归线

        Returns:
            Figure: matplotlib图表对象
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # --- 左图: 散点图（带回归线和置信区间）---
        ax1 = axes[0]

        # 获取有效数据
        valid_data = data[[x_col, y_col]].dropna()
        x = valid_data[x_col].values
        y = valid_data[y_col].values

        # 按情感正负着色 - 使用期刊配色
        colors = np.where(x > 0, COLOR_POSITIVE, np.where(x < 0, COLOR_NEGATIVE, COLOR_NEUTRAL))

        ax1.scatter(x, y, c=colors, alpha=0.5, edgecolors="white", linewidth=0.5, s=30)

        # 添加回归线和置信区间
        if add_regression and len(x) > 2:
            from scipy import stats

            # 线性回归
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            x_line = np.linspace(x.min(), x.max(), 100)
            y_pred = slope * x_line + intercept

            # 计算置信区间
            n = len(x)
            x_mean = np.mean(x)
            se = std_err * np.sqrt(1/n + (x_line - x_mean)**2 / np.sum((x - x_mean)**2))
            ci = 1.96 * se

            ax1.plot(x_line, y_pred, color=COLOR_ACCENT, linewidth=2, label=f"Regression Line (β={slope:.4f})")
            ax1.fill_between(x_line, y_pred - ci, y_pred + ci, alpha=0.15, color=COLOR_ACCENT, label="95% CI")

            # 添加统计信息框
            sig_marker = get_significance_marker(p_value)
            stats_text = f"R² = {r_value**2:.4f}\np = {p_value:.4f}{sig_marker}\nn = {n}"
            ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes,
                     verticalalignment="top", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#DEE2E6"))

        ax1.axhline(y=0, color="black", linestyle=":", linewidth=1, alpha=0.7)
        ax1.axvline(x=0, color="black", linestyle=":", linewidth=1, alpha=0.7)
        ax1.set_xlabel(xlabel or x_col, fontweight="bold")
        ax1.set_ylabel(ylabel or y_col, fontweight="bold")
        ax1.set_title("(a) " + (title or "Scatter Plot with Regression"), fontweight="bold")
        ax1.legend(loc="lower right", framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle=":")

        # --- 右图: 分组统计（情感分箱后的收益均值）---
        ax2 = axes[1]

        # 按情感分5组
        try:
            valid_data["sentiment_bin"] = pd.qcut(valid_data[x_col], q=5, labels=["Q1\n(Low)", "Q2", "Q3", "Q4", "Q5\n(High)"])
        except ValueError:
            valid_data["sentiment_bin"] = pd.cut(valid_data[x_col], bins=5, labels=["Q1\n(Low)", "Q2", "Q3", "Q4", "Q5\n(High)"])

        group_means = valid_data.groupby("sentiment_bin", observed=True)[y_col].mean()
        group_stds = valid_data.groupby("sentiment_bin", observed=True)[y_col].std()

        colors_bar = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(group_means)))
        bars = ax2.bar(range(len(group_means)), group_means.values * 100, color=colors_bar,
                       edgecolor="white", linewidth=1.5, alpha=0.8, width=0.6)

        # 误差线
        ax2.errorbar(range(len(group_means)), group_means.values * 100,
                     yerr=group_stds.values * 100, fmt="none", color=COLOR_NEUTRAL, capsize=4, capthick=1.5)

        # 动态Y轴范围：基于数据范围而非从0开始
        y_vals = group_means.values * 100
        y_min_data = min(y_vals)
        y_max_data = max(y_vals)
        y_range = y_max_data - y_min_data if y_max_data != y_min_data else 1.0
        # 留出空间给标签和误差线
        ax2.set_ylim(y_min_data - y_range * 0.4, y_max_data + y_range * 0.5)

        # 使用 safe_bar_label 添加标签
        safe_bar_label(ax2, bars, values=[v * 100 for v in group_means.values], fmt="{:.2f}%", offset_ratio=0.05)

        ax2.axhline(y=0, color="black", linewidth=1)
        ax2.set_xticks(range(len(group_means)))
        ax2.set_xticklabels(group_means.index)
        ax2.set_xlabel("Sentiment Quintile", fontweight="bold")
        ax2.set_ylabel("Average Return (%)", fontweight="bold")
        ax2.set_title("(b) Returns by Sentiment Quintile", fontweight="bold")
        ax2.grid(True, alpha=0.3, linestyle=":", axis="y")

        fig.suptitle("Sentiment-Return Correlation Analysis", fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        self.current_figure = fig
        return fig

    def plot_correlation_heatmap(
        self,
        data: pd.DataFrame,
        columns: List[str],
        title: str = "Correlation Heatmap"
    ) -> Figure:
        """
        绘制相关性热力图

        Args:
            data (pd.DataFrame): 输入数据
            columns (List[str]): 要分析的列名列表
            title (str): 图表标题

        Returns:
            Figure: matplotlib图表对象
        """
        # 计算相关性矩阵
        corr_matrix = data[columns].corr()

        fig, ax = self._create_figure(figsize=(10, 8), title=title)

        # 绘制热力图
        im = ax.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1)

        # 添加颜色条
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Correlation Coefficient", fontsize=12)

        # 设置坐标轴标签
        ax.set_xticks(range(len(columns)))
        ax.set_yticks(range(len(columns)))
        ax.set_xticklabels(columns, rotation=45, ha="right")
        ax.set_yticklabels(columns)

        # 添加数值标注
        for i in range(len(columns)):
            for j in range(len(columns)):
                value = corr_matrix.iloc[i, j]
                color = "white" if abs(value) > 0.5 else "black"
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color)

        plt.tight_layout()

        self.current_figure = fig
        return fig

    def plot_bar_comparison(
        self,
        data: pd.DataFrame,
        x_col: str,
        y_col: str,
        title: str = "",
        xlabel: str = "",
        ylabel: str = "",
        color: str = "steelblue"
    ) -> Figure:
        """
        绘制柱状对比图（期刊版）

        Args:
            data (pd.DataFrame): 输入数据
            x_col (str): X轴列名（类别）
            y_col (str): Y轴列名（数值）
            title (str): 图表标题
            xlabel (str): X轴标签
            ylabel (str): Y轴标签
            color (str): 柱子颜色

        Returns:
            Figure: matplotlib图表对象
        """
        # 使用期刊标准尺寸
        figsize = get_figure_size(width='double', aspect_ratio=0.5)
        fig, ax = plt.subplots(figsize=figsize, dpi=150)

        y_vals = data[y_col].values
        x_vals = data[x_col].values

        # 智能标签处理：保留完整标签，通过旋转避免重叠
        x_labels = [str(x) for x in x_vals]
        max_label_len = max(len(l) for l in x_labels) if x_labels else 0

        # 根据正负值着色 (使用期刊配色)
        colors = [SEMANTIC_COLORS['positive'] if v > 0 else SEMANTIC_COLORS['negative'] for v in y_vals]

        # 绘制柱状图
        bars = ax.bar(range(len(x_vals)), y_vals, color=colors, edgecolor="white",
                      linewidth=1.0, alpha=0.85, width=0.6)

        # 计算Y轴范围
        y_max = max(y_vals) if max(y_vals) > 0 else 0.01
        y_min = min(y_vals) if min(y_vals) < 0 else 0
        y_range = y_max - y_min if y_max != y_min else 0.01
        ax.set_ylim(y_min - y_range * 0.15, y_max + y_range * 0.25)

        # 添加数值标注 (使用相对偏移)
        for i, bar in enumerate(bars):
            height = bar.get_height()
            offset = y_range * 0.03
            y_pos = height + offset if height >= 0 else height - offset
            va = "bottom" if height >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width()/2, y_pos, f"{height:.4f}",
                    ha="center", va=va, fontweight="bold")

        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(x_vals)))

        # 智能标签旋转：长标签或多标签时旋转
        if max_label_len > 6 or len(x_labels) > 5:
            ax.set_xticklabels(x_labels, rotation=45, ha="right")
        else:
            ax.set_xticklabels(x_labels, rotation=0, ha="center")

        ax.set_xlabel(xlabel or x_col, fontweight="bold")
        ax.set_ylabel(ylabel or y_col, fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y", linestyle=":")

        plt.tight_layout()

        self.current_figure = fig
        return fig

    def plot_model_comparison(
        self,
        results: pd.DataFrame,
        metrics: List[str] = None,
        title: str = "Model Performance Comparison"
    ) -> Figure:
        """
        绘制模型性能对比图（期刊版：双分组柱状图）

        Args:
            results (pd.DataFrame): 模型结果数据
            metrics (List[str]): 要展示的指标列表
            title (str): 图表标题

        Returns:
            Figure: matplotlib图表对象
        """
        if metrics is None:
            metrics = ["accuracy", "precision", "recall", "f1", "auc"]

        # 过滤存在的指标
        metrics = [m for m in metrics if m in results.columns]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # --- 左图: 按模型分组的柱状图 ---
        ax1 = axes[0]

        x = np.arange(len(results))
        width = 0.15
        multiplier = 0

        # 使用期刊配色
        metric_colors = {
            "accuracy": JOURNAL_COLORS[0],
            "precision": JOURNAL_COLORS[2],
            "recall": JOURNAL_COLORS[3],
            "f1": JOURNAL_COLORS[4],
            "auc": JOURNAL_COLORS[5]
        }

        for metric in metrics:
            offset = width * multiplier
            color = metric_colors.get(metric, JOURNAL_COLORS[multiplier % len(JOURNAL_COLORS)])
            bars = ax1.bar(x + offset, results[metric], width, label=metric.upper(),
                          color=color, alpha=0.85, edgecolor="white", linewidth=0.5)

            # 找出该指标的最佳值并标注星号 (使用ASCII字符避免字体兼容问题)
            best_idx = results[metric].idxmax()
            for i, bar in enumerate(bars):
                if i == best_idx:
                    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                            "*", ha="center", fontsize=12, fontweight="bold", color=COLOR_HIGHLIGHT)

            multiplier += 1

        ax1.set_xlabel("Model", fontweight="bold")
        ax1.set_ylabel("Score", fontweight="bold")
        ax1.set_xticks(x + width * (len(metrics) - 1) / 2)
        ax1.set_xticklabels(results["model"], rotation=20, ha="right")
        ax1.legend(loc="upper right", ncol=2)
        ax1.set_ylim(0, 1.15)
        ax1.grid(True, alpha=0.3, axis="y", linestyle=":")

        # 找出综合最佳模型
        results["avg_score"] = results[metrics].mean(axis=1)
        best_model = results.loc[results["avg_score"].idxmax(), "model"]
        ax1.set_title(f"(a) By Model (*=Best, Overall: {best_model})", fontweight="bold")

        # --- 右图: 按指标分组的柱状图 ---
        ax2 = axes[1]

        x2 = np.arange(len(metrics))
        width2 = 0.12

        for i, (idx, row) in enumerate(results.iterrows()):
            offset = width2 * i
            values = [row[m] for m in metrics]
            bars = ax2.bar(x2 + offset, values, width2, label=row["model"],
                          color=JOURNAL_COLORS[i % len(JOURNAL_COLORS)], alpha=0.85,
                          edgecolor="white", linewidth=0.5)

        ax2.set_xlabel("Metric", fontweight="bold")
        ax2.set_ylabel("Score", fontweight="bold")
        ax2.set_xticks(x2 + width2 * (len(results) - 1) / 2)
        ax2.set_xticklabels([m.upper() for m in metrics])
        ax2.legend(loc="upper right", ncol=2)
        ax2.set_ylim(0, 1.15)
        ax2.grid(True, alpha=0.3, axis="y", linestyle=":")
        ax2.set_title("(b) By Metric", fontweight="bold")

        fig.suptitle(title, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        self.current_figure = fig
        return fig

    def plot_feature_importance(
        self,
        importance: pd.DataFrame,
        top_n: int = 10,
        title: str = "Feature Importance"
    ) -> Figure:
        """
        绘制特征重要性图（期刊版：含类别区分和累计贡献）

        Args:
            importance (pd.DataFrame): 特征重要性数据
            top_n (int): 展示前N个特征
            title (str): 图表标题

        Returns:
            Figure: matplotlib图表对象
        """
        # 取前N个特征
        top_features = importance.head(top_n).copy()

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # --- 左图: 水平柱状图（按类别着色）---
        ax1 = axes[0]

        y_pos = np.arange(len(top_features))

        # 按特征类别着色 - 使用期刊配色
        tech_features = ["return", "volatility", "ma_5", "ma_10", "ma_20", "rsi", "macd", "macd_signal", "bb_upper", "bb_lower"]
        colors = [COLOR_POSITIVE if f in ["sentiment_score", "news_count"] else COLOR_PRIMARY for f in top_features["feature"]]

        bars = ax1.barh(y_pos, top_features["importance"], color=colors,
                        edgecolor="white", linewidth=1.5, alpha=0.8, height=0.6)

        # 计算X轴范围
        imp_max = top_features["importance"].max()
        ax1.set_xlim(0, imp_max * 1.25)

        # 数值标注
        for bar, val in zip(bars, top_features["importance"]):
            ax1.text(val + imp_max * 0.02, bar.get_y() + bar.get_height()/2,
                    f"{val:.4f}", va="center", fontweight="bold")

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(top_features["feature"])
        ax1.set_xlabel("Importance", fontweight="bold")
        ax1.invert_yaxis()
        ax1.grid(True, alpha=0.3, axis="x", linestyle=":")

        # 图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=COLOR_PRIMARY, edgecolor="white", label="Technical"),
            Patch(facecolor=COLOR_POSITIVE, edgecolor="white", label="Sentiment")
        ]
        ax1.legend(handles=legend_elements, loc="lower right")
        ax1.set_title("(a) Feature Importance Ranking", fontweight="bold")

        # --- 右图: 累计贡献饼图 ---
        ax2 = axes[1]

        # 计算技术因子和情感因子的累计重要性
        tech_imp = sum(top_features[top_features["feature"].isin(tech_features)]["importance"])
        sent_imp = sum(top_features[~top_features["feature"].isin(tech_features)]["importance"])

        if tech_imp + sent_imp > 0:
            sizes = [tech_imp, sent_imp]
            labels = [f"Technical\n({tech_imp:.2%})", f"Sentiment\n({sent_imp:.2%})"]
            colors_pie = [COLOR_PRIMARY, COLOR_POSITIVE]
            explode = (0, 0.05)  # 突出情感因子

            wedges, texts, autotexts = ax2.pie(sizes, explode=explode, labels=labels, colors=colors_pie,
                                                autopct="", startangle=90, wedgeprops=dict(width=0.6, edgecolor="white"),
                                                textprops={'fontweight': 'bold'})

            # 添加中心文字
            ax2.text(0, 0, f"Top {top_n}\nFeatures", ha="center", va="center", fontweight="bold")

        ax2.set_title("(b) Category Contribution", fontweight="bold")

        fig.suptitle(title, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        self.current_figure = fig
        return fig

    def plot_ablation_results(
        self,
        results: pd.DataFrame,
        metric: str = "accuracy",
        title: str = "Ablation Study Results"
    ) -> Figure:
        """
        绘制消融实验结果对比图（期刊版：含增量分析和多指标对比）

        Args:
            results (pd.DataFrame): 消融实验结果
            metric (str): 主要展示的指标
            title (str): 图表标题

        Returns:
            Figure: matplotlib图表对象
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 按特征集分组
        grouped = results.groupby("feature_set").agg({
            "accuracy": "mean",
            "auc": "mean",
            "f1": "mean"
        }).reset_index()

        # 设置顺序 (支持多种命名方式)
        order_map = {
            # 新英文格式
            "Sentiment Only": 0,
            "Technical Only": 1,
            "Tech+Sentiment": 2,
            "Tech+Sent(Sel)": 3,
            # 旧格式兼容
            "tech_only": 1,
            "sentiment_only": 0,
            "full": 2,
        }

        # 根据映射排序
        grouped["order"] = grouped["feature_set"].map(order_map)
        grouped = grouped.dropna(subset=["order"])  # 移除无法映射的行
        grouped = grouped.sort_values("order").reset_index(drop=True)

        # --- 左图: 主指标对比 ---
        ax1 = axes[0]
        colors = [JOURNAL_COLORS[0], JOURNAL_COLORS[2], JOURNAL_COLORS[3]]

        bars = ax1.bar(range(len(grouped)), grouped[metric], color=colors[:len(grouped)],
                       edgecolor="white", linewidth=1.5, alpha=0.8, width=0.6)

        # 使用 expand_ylim_for_labels 扩展Y轴
        expand_ylim_for_labels(ax1, bottom_ratio=0, top_ratio=0.35)

        # 使用 safe_bar_label 添加标签
        safe_bar_label(ax1, bars, fmt="{:.4f}", offset_ratio=0.03)

        # 增量标注
        if len(grouped) >= 2:
            tech_val = grouped[metric].iloc[0]  # 第一个是技术因子
            full_idx = len(grouped) - 1
            full_val = grouped[metric].iloc[full_idx]  # 最后一个是全部特征
            improvement = (full_val - tech_val) * 100

            # 画箭头表示增量
            ax1.annotate("", xy=(full_idx, full_val), xytext=(0, tech_val),
                        arrowprops=dict(arrowstyle="->", color=COLOR_NEGATIVE, lw=1.5, ls="--"))
            mid_x = full_idx / 2
            y_range = ax1.get_ylim()[1] - ax1.get_ylim()[0]
            ax1.text(mid_x, (tech_val + full_val) / 2 + y_range * 0.05, f"+{improvement:.2f}%",
                    ha="center", fontweight="bold", color=COLOR_NEGATIVE,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="wheat", alpha=0.8))

        ax1.set_xticks(range(len(grouped)))
        ax1.set_xticklabels(grouped["feature_set"], rotation=20, ha="right")
        ax1.set_ylabel(metric.upper(), fontweight="bold")
        ax1.grid(True, alpha=0.3, axis="y", linestyle=":")
        ax1.set_title(f"(a) {metric.upper()} Comparison", fontweight="bold")

        # --- 右图: 多指标分组柱状图 ---
        ax2 = axes[1]

        metrics = ["accuracy", "auc", "f1"]
        x = np.arange(len(grouped))
        width = 0.25
        metric_colors = [JOURNAL_COLORS[0], JOURNAL_COLORS[2], JOURNAL_COLORS[3]]

        for i, m in enumerate(metrics):
            offset = width * (i - 1)
            bars = ax2.bar(x + offset, grouped[m], width, label=m.upper(),
                          color=metric_colors[i], alpha=0.8, edgecolor="white", linewidth=0.5)

        ax2.set_xlabel("Feature Set", fontweight="bold")
        ax2.set_ylabel("Score", fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(grouped["feature_set"], rotation=20, ha="right")
        ax2.legend(loc="upper right")
        ax2.set_ylim(0, 1.15)
        ax2.grid(True, alpha=0.3, axis="y", linestyle=":")
        ax2.set_title("(b) Multi-metric Comparison", fontweight="bold")

        fig.suptitle(title, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        self.current_figure = fig
        return fig

    def plot(self, data: pd.DataFrame, chart_type: str = "time_series", **kwargs) -> Figure:
        """
        通用绘图接口（BaseVisualizer实现）

        Args:
            data (pd.DataFrame): 输入数据
            chart_type (str): 图表类型
            **kwargs: 其他参数

        Returns:
            Figure: matplotlib图表对象
        """
        chart_methods = {
            "time_series": self.plot_time_series,
            "dual_axis": self.plot_dual_axis,
            "scatter": self.plot_scatter,
            "heatmap": self.plot_correlation_heatmap,
            "bar": self.plot_bar_comparison,
            "model_comparison": self.plot_model_comparison,
            "feature_importance": self.plot_feature_importance,
            "ablation": self.plot_ablation_results
        }

        if chart_type not in chart_methods:
            raise ValueError(f"Unsupported chart type: {chart_type}")

        return chart_methods[chart_type](data, **kwargs)

    def plot_granger_causality(
        self,
        forward_results: pd.DataFrame,
        reverse_results: pd.DataFrame,
        title: str = "Granger Causality: Forward vs Reverse"
    ) -> Figure:
        """
        绘制Granger因果检验对比图（前向vs反向）

        Args:
            forward_results: 前向检验结果（情感→收益）
            reverse_results: 反向检验结果（收益→情感）
            title: 图表标题

        Returns:
            Figure对象
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

        # 左图：F统计量对比
        ax1 = axes[0]

        # 按股票和滞后期分组取平均
        forward_grouped = forward_results.groupby('lag')['f_stat'].mean()
        reverse_grouped = reverse_results.groupby('lag')['f_stat'].mean()

        lags = forward_grouped.index
        width = 0.35
        x = np.arange(len(lags))

        bars1 = ax1.bar(x - width/2, forward_grouped.values, width,
                       label='Forward (Sent→Ret)', color=COLOR_POSITIVE, alpha=0.8)
        bars2 = ax1.bar(x + width/2, reverse_grouped.values, width,
                       label='Reverse (Ret→Sent)', color=COLOR_NEGATIVE, alpha=0.8)

        ax1.set_xlabel('Lag', fontweight='bold')
        ax1.set_ylabel('F-Statistic', fontweight='bold')
        ax1.set_title('(a) F-Statistic Comparison', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels([f'Lag{int(l)}' for l in lags])
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y', linestyle=':')

        # 右图：显著性比例对比
        ax2 = axes[1]

        forward_sig = forward_results.groupby('lag')['significant'].mean() * 100
        reverse_sig = reverse_results.groupby('lag')['significant'].mean() * 100

        ax2.plot(lags, forward_sig.values, 'o-', linewidth=2.5, markersize=8,
                label='Forward (Sent→Ret)', color=COLOR_POSITIVE)
        ax2.plot(lags, reverse_sig.values, 's-', linewidth=2.5, markersize=8,
                label='Reverse (Ret→Sent)', color=COLOR_NEGATIVE)

        ax2.axhline(y=50, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax2.set_xlabel('Lag', fontweight='bold')
        ax2.set_ylabel('Significance Ratio (%)', fontweight='bold')
        ax2.set_title('(b) Significance Ratio (α=0.1)', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3, linestyle=':')
        ax2.set_ylim([0, 105])

        fig.suptitle(title, fontweight='bold', y=1.02)
        plt.tight_layout()

        self.current_figure = fig
        return fig

    def plot_panel_coefficients(
        self,
        panel_results: pd.DataFrame,
        title: str = "Panel Regression Coefficients"
    ) -> Figure:
        """
        绘制面板回归系数对比图（期刊版：按股票）

        Args:
            panel_results: 面板回归结果，需包含columns: ['stock', 'coefficient', 'p_value']
            title: 图表标题

        Returns:
            Figure对象
        """
        # 使用期刊标准尺寸
        figsize = get_figure_size(width='double', aspect_ratio=0.4)
        fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=150)

        # 左图：系数柱状图
        ax1 = axes[0]

        stocks = panel_results['stock'].values if 'stock' in panel_results else panel_results.index
        coeffs = panel_results['coefficient'].values
        p_values = panel_results['p_value'].values if 'p_value' in panel_results else [np.nan] * len(coeffs)

        # 保留完整股票名，通过旋转避免重叠
        stock_labels = [str(s) for s in stocks]
        max_label_len = max(len(l) for l in stock_labels) if stock_labels else 0

        # 根据显著性着色 (使用期刊配色)
        colors = [COLOR_POSITIVE if (c > 0 and p < 0.05) else
                 COLOR_NEGATIVE if (c < 0 and p < 0.05) else
                 COLOR_NEUTRAL for c, p in zip(coeffs, p_values)]

        bars = ax1.bar(range(len(stocks)), coeffs, color=colors, alpha=0.85,
                       edgecolor='white', linewidth=1.0, width=0.6)

        # 使用 expand_ylim_for_labels 扩展Y轴
        expand_ylim_for_labels(ax1, bottom_ratio=0.15, top_ratio=0.35)

        # 生成显著性标记列表
        sig_markers = [get_significance_marker(p) for p in p_values]

        # 使用 safe_bar_label 添加标签
        safe_bar_label(ax1, bars, fmt="{:.4f}", offset_ratio=0.03, sig_markers=sig_markers, sig_offset_ratio=0.12)

        ax1.axhline(y=0, color='black', linewidth=0.8)
        ax1.set_xticks(range(len(stocks)))

        # 智能标签旋转
        if max_label_len > 6 or len(stock_labels) > 4:
            ax1.set_xticklabels(stock_labels, rotation=45, ha='right')
        else:
            ax1.set_xticklabels(stock_labels, rotation=0, ha='center')

        ax1.set_ylabel('Sentiment Coef', fontweight='bold')
        ax1.set_title('(a) Coefficient by Stock', fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y', linestyle=':')

        # 右图：显著性和效应方向饼图
        ax2 = axes[1]

        sig_counts = {
            'Sig. Positive': sum((c > 0 and p < 0.05) for c, p in zip(coeffs, p_values)),
            'Sig. Negative': sum((c < 0 and p < 0.05) for c, p in zip(coeffs, p_values)),
            'Not Sig.': sum(p >= 0.05 for p in p_values)
        }

        # 过滤掉值为0的项
        sig_counts_filtered = {k: v for k, v in sig_counts.items() if v > 0}

        if sig_counts_filtered:
            colors_pie = {
                'Sig. Positive': COLOR_POSITIVE,
                'Sig. Negative': COLOR_NEGATIVE,
                'Not Sig.': COLOR_NEUTRAL
            }
            pie_colors = [colors_pie[k] for k in sig_counts_filtered.keys()]

            wedges, texts, autotexts = ax2.pie(
                sig_counts_filtered.values(),
                labels=None,  # 不直接添加标签，使用图例
                colors=pie_colors,
                autopct='%1.0f%%',
                startangle=90,
                textprops={'fontweight': 'bold'},
                pctdistance=0.6
            )

            # 使用图例代替标签避免重叠
            ax2.legend(wedges, sig_counts_filtered.keys(), loc='upper right')

        ax2.set_title('(b) Significance Distribution', fontweight='bold')

        fig.suptitle(title, fontweight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        self.current_figure = fig
        return fig

    def plot_event_study_car(
        self,
        event_results: Dict[str, Any],
        title: str = "Event Study: Cumulative Abnormal Returns (CAR)"
    ) -> Figure:
        """
        绘制事件研究CAR图（期刊版）

        Args:
            event_results: 事件研究结果，包含positive_car和negative_car
            title: 图表标题

        Returns:
            Figure对象
        """
        fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

        # 提取利好和利空事件的CAR
        pos_car = event_results.get('positive_car', {})
        neg_car = event_results.get('negative_car', {})

        events = []
        cars = []
        colors = []
        errors = []
        significant = []

        if pos_car:
            events.append('Positive Event')
            cars.append(pos_car.get('car', 0) * 100)
            colors.append('#28A745')
            errors.append(pos_car.get('se', 0) * 100 * 1.96)  # 95% CI
            significant.append(pos_car.get('significant', False))

        if neg_car:
            events.append('Negative Event')
            cars.append(neg_car.get('car', 0) * 100)
            colors.append('#DC3545')
            errors.append(neg_car.get('se', 0) * 100 * 1.96)
            significant.append(neg_car.get('significant', False))

        if not events:
            self.logger.warning("No event data to plot")
            return fig

        # 绘制柱状图
        x = np.arange(len(events))
        bars = ax.bar(x, cars, color=colors, alpha=0.8, edgecolor='white', linewidth=2, width=0.5)

        # 误差棒
        ax.errorbar(x, cars, yerr=errors, fmt='none', ecolor='black',
                   capsize=8, capthick=1.5, linewidth=1.5, alpha=0.7)

        # 计算Y轴范围
        all_vals = [c + e for c, e in zip(cars, errors)] + [c - e for c, e in zip(cars, errors)]
        y_max = max(all_vals) if max(all_vals) > 0 else 1
        y_min = min(all_vals) if min(all_vals) < 0 else -1
        y_range = y_max - y_min
        ax.set_ylim(y_min - y_range * 0.15, y_max + y_range * 0.2)

        # 数值标注（基于数据范围动态计算偏移）
        for i, (bar, car_val, sig, err) in enumerate(zip(bars, cars, significant, errors)):
            height = bar.get_height()
            offset = y_range * 0.03
            if height >= 0:
                y_text = height + err + offset
                va = 'bottom'
            else:
                y_text = height - err - offset
                va = 'top'

            ax.text(bar.get_x() + bar.get_width()/2, y_text,
                   f"{car_val:+.2f}%", ha='center', va=va, fontsize=10, fontweight='bold')

            # 显著性标注
            if sig:
                sig_offset = y_range * 0.06
                if height >= 0:
                    sig_y = height + err + sig_offset
                else:
                    sig_y = height - err - sig_offset
                ax.text(bar.get_x() + bar.get_width()/2, sig_y,
                       '**', ha='center', fontsize=12, color='#F18F01')

        ax.axhline(y=0, color='black', linewidth=1, linestyle='-')
        ax.set_xticks(x)
        ax.set_xticklabels(events, fontsize=10, fontweight='bold')
        ax.set_ylabel('CAR (%)', fontsize=10, fontweight='bold')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y', linestyle=':')
        ax.tick_params(labelsize=9)

        # 添加图注
        textstr = 'Error bars: 95% CI\n** p<0.05'
        ax.text(0.98, 0.02, textstr, transform=ax.transAxes,
               fontsize=8, verticalalignment='bottom', horizontalalignment='right',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        self.current_figure = fig
        return fig

    def plot_coefficient_ci(
        self,
        coef_results: pd.DataFrame,
        title: str = "Regression Coefficient Confidence Intervals"
    ) -> Figure:
        """
        绘制系数置信区间图（Coefficient Plot）

        展示不同模型/子样本下的情感系数点估计和95% CI

        Args:
            coef_results: 系数结果DataFrame，需包含columns:
                - 'group': 分组名称（如：全样本、牛市、熊市等）
                - 'coef': 系数点估计
                - 'ci_lower': 置信区间下限
                - 'ci_upper': 置信区间上限
                - 'significant': 是否显著
            title: 图表标题

        Returns:
            Figure对象
        """
        fig, ax = plt.subplots(figsize=(10, 7), dpi=150)

        n_groups = len(coef_results)
        y_pos = np.arange(n_groups)

        # 根据显著性着色
        colors = ['#28A745' if sig else '#6C757D'
                  for sig in coef_results['significant']]

        # 绘制置信区间（横向误差棒）
        for i, (_, row) in enumerate(coef_results.iterrows()):
            ci_range = [row['ci_lower'], row['ci_upper']]
            color = colors[i]

            # 置信区间线
            ax.plot(ci_range, [i, i], color=color, linewidth=2.5, alpha=0.7)

            # 端点标记
            ax.plot(ci_range, [i, i], 'o', color=color, markersize=6)

            # 点估计（更大的点）
            ax.plot(row['coef'], i, 'D', color=color, markersize=10,
                   markeredgecolor='white', markeredgewidth=1.5)

            # 显著性标注
            if row['significant']:
                ax.text(row['coef'], i + 0.15, '**', ha='center',
                       fontsize=14, color='#F18F01', fontweight='bold')

            # 系数数值标注
            ax.text(row['ci_upper'] + 0.002, i, f"{row['coef']:.4f}",
                   va='center', fontsize=9, color='#343A40')

        # 零线（显著性参考线）
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1.5, alpha=0.5)

        # 设置坐标轴
        ax.set_yticks(y_pos)
        ax.set_yticklabels(coef_results['group'], fontsize=10)
        ax.set_xlabel('Sentiment Coef', fontsize=11, fontweight='bold')
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x', linestyle=':')
        ax.invert_yaxis()  # 第一组在顶部

        # 图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#28A745', label='Significant (p<0.05)'),
            Patch(facecolor='#6C757D', label='Not Sig.'),
            plt.Line2D([0], [0], marker='D', color='w', markerfacecolor='gray',
                      markersize=8, label='Point Estimate'),
            plt.Line2D([0], [0], color='gray', linewidth=2, label='95% CI')
        ]
        ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

        plt.tight_layout()

        self.current_figure = fig
        return fig

    def plot_heterogeneity_analysis(
        self,
        heterogeneity_results: Dict[str, Any],
        title: str = "Heterogeneity Analysis: Stratified Regression Coefficients"
    ) -> Figure:
        """
        绘制异质性分析结果

        Args:
            heterogeneity_results: 异质性分析结果字典
            title: 图表标题

        Returns:
            Figure对象
        """
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)

        def plot_heterogeneity_bars(ax, results_df, title_str, colors_custom=None):
            """通用的异质性柱状图绘制函数"""
            groups = results_df['group'].values
            coeffs = results_df['coefficient'].values
            p_values = results_df['p_value'].values

            # 着色
            if colors_custom is None:
                colors = [COLOR_POSITIVE if (c > 0 and p < 0.05) else
                         COLOR_NEGATIVE if (c < 0 and p < 0.05) else
                         COLOR_NEUTRAL for c, p in zip(coeffs, p_values)]
            else:
                colors = [colors_custom.get(g, COLOR_NEUTRAL) for g in groups]

            bars = ax.bar(range(len(groups)), coeffs, color=colors, alpha=0.7,
                          edgecolor='white', linewidth=1.5, width=0.6)

            # 使用 expand_ylim_for_labels 扩展Y轴
            expand_ylim_for_labels(ax, bottom_ratio=0.35, top_ratio=0.45)

            # 生成显著性标记列表
            sig_markers = [get_significance_marker(p) for p in p_values]

            # 使用 safe_bar_label 添加标签
            safe_bar_label(ax, bars, fmt="{:.4f}", offset_ratio=0.03, sig_markers=sig_markers, sig_offset_ratio=0.12)

            ax.axhline(y=0, color='black', linewidth=1)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels(groups, rotation=0)
            ax.set_ylabel('Sentiment Coef', fontweight='bold')
            ax.set_title(title_str, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y', linestyle=':')

        # 1. 行业异质性
        if 'industry' in heterogeneity_results:
            industry_res = heterogeneity_results['industry']['regression_results']
            plot_heterogeneity_bars(axes[0], industry_res, '(a) By Industry')

        # 2. 市场状态异质性
        if 'market_regime' in heterogeneity_results:
            regime_res = heterogeneity_results['market_regime']['regression_results']
            colors_map = {'Bull': COLOR_POSITIVE, 'Bear': COLOR_NEGATIVE}
            plot_heterogeneity_bars(axes[1], regime_res, '(b) By Market Regime', colors_map)

        # 3. 情感强度异质性
        if 'sentiment_strength' in heterogeneity_results:
            strength_res = heterogeneity_results['sentiment_strength']['regression_results']
            plot_heterogeneity_bars(axes[2], strength_res, '(c) By Sentiment Strength')

        fig.suptitle(title, fontweight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        self.current_figure = fig
        return fig

    def plot_shap_analysis(
        self,
        shap_result: Dict[str, Any],
        title: str = "SHAP Feature Explanation"
    ) -> Figure:
        """
        绘制SHAP分析结果

        Args:
            shap_result: SHAP分析结果，包含shap_values, feature_names等
            title: 图表标题

        Returns:
            Figure对象
        """
        if shap_result is None or 'shap_values' not in shap_result:
            self.logger.warning("SHAP结果为空，无法绘制")
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, 'SHAP analysis unavailable\nPlease install shap library',
                   ha='center', va='center', fontsize=14)
            ax.axis('off')
            self.current_figure = fig
            return fig

        fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

        shap_values = shap_result['shap_values']
        feature_names = shap_result.get('feature_names', [])

        # 1. SHAP特征重要性（平均绝对SHAP值）
        ax1 = axes[0]

        if 'shap_importance' in shap_result and shap_result['shap_importance'] is not None:
            shap_imp = shap_result['shap_importance'].head(10)

            y_pos = np.arange(len(shap_imp))
            colors = ['#28A745' if 'sentiment' in f or 'news' in f else '#2E86AB'
                     for f in shap_imp['feature']]

            bars = ax1.barh(y_pos, shap_imp['mean_abs_shap'], color=colors,
                           alpha=0.8, edgecolor='white', linewidth=2)

            for bar, val in zip(bars, shap_imp['mean_abs_shap']):
                ax1.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                        f"{val:.4f}", va='center', fontsize=9, fontweight='bold')

            ax1.set_yticks(y_pos)
            ax1.set_yticklabels(shap_imp['feature'], fontsize=10)
            ax1.set_xlabel('Mean |SHAP Value|', fontsize=11, fontweight='bold')
            ax1.invert_yaxis()
            ax1.set_title('Feature Importance Ranking', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3, axis='x', linestyle=':')

        # 2. SHAP值分布箱线图（Top 5特征）
        ax2 = axes[1]

        if 'shap_importance' in shap_result and shap_result['shap_importance'] is not None:
            top_features = shap_result['shap_importance'].head(5)['feature'].tolist()

            # 获取这些特征的SHAP值
            feature_indices = [i for i, f in enumerate(feature_names) if f in top_features]

            if feature_indices and len(shap_values.shape) == 2:
                shap_data = [shap_values[:, idx] for idx in feature_indices]
                box_labels = [feature_names[idx] for idx in feature_indices]

                bp = ax2.boxplot(shap_data, labels=box_labels, patch_artist=True, vert=False)

                colors_box = plt.cm.RdYlGn(np.linspace(0.3, 0.7, len(box_labels)))
                for patch, color in zip(bp['boxes'], colors_box):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)

                ax2.axvline(x=0, color='black', linestyle='--', linewidth=1.5)
                ax2.set_xlabel('SHAP Value', fontsize=11, fontweight='bold')
                ax2.set_title('SHAP Distribution (Top 5)', fontsize=12, fontweight='bold')
                ax2.grid(True, alpha=0.3, axis='x', linestyle=':')

        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()

        self.current_figure = fig
        return fig

    def plot_robustness_matrix(
        self,
        robustness_results: Dict[str, Any],
        title: str = "Robustness Check Matrix"
    ) -> Figure:
        """
        绘制稳健性检验矩阵热力图（期刊版）

        Args:
            robustness_results: 稳健性检验结果
            title: 图表标题

        Returns:
            Figure对象
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

        def plot_robustness_bars(ax, test_names, correlations, p_values, subtitle):
            """通用稳健性柱状图绘制"""
            x = np.arange(len(test_names))
            colors = ['#28A745' if (abs(c) > 0 and p < 0.05) else '#6C757D'
                     for c, p in zip(correlations, p_values)]

            bars = ax.bar(x, correlations, color=colors, alpha=0.7,
                          edgecolor='white', linewidth=1.5, width=0.6)

            # 计算Y轴范围
            c_max = max(correlations) if max(correlations) > 0 else 0.01
            c_min = min(correlations) if min(correlations) < 0 else 0
            c_range = c_max - c_min if c_max != c_min else 0.05
            ax.set_ylim(c_min - c_range * 0.2, c_max + c_range * 0.4)

            for i, (bar, p, c) in enumerate(zip(bars, p_values, correlations)):
                height = bar.get_height()
                offset = c_range * 0.05
                y_text = height + offset if height >= 0 else height - offset
                va = 'bottom' if height >= 0 else 'top'
                ax.text(bar.get_x() + bar.get_width()/2, y_text,
                        f"{c:.3f}", ha='center', va=va, fontsize=9, fontweight='bold')

                # 显著性星号
                sig_offset = c_range * 0.15
                if p < 0.01:
                    sig_y = height + sig_offset if height >= 0 else height - sig_offset
                    ax.text(bar.get_x() + bar.get_width()/2, sig_y,
                            '***', ha='center', fontsize=10, color='#F18F01')
                elif p < 0.05:
                    sig_y = height + sig_offset if height >= 0 else height - sig_offset
                    ax.text(bar.get_x() + bar.get_width()/2, sig_y,
                            '**', ha='center', fontsize=10, color='#F18F01')
                elif p < 0.1:
                    sig_y = height + sig_offset if height >= 0 else height - sig_offset
                    ax.text(bar.get_x() + bar.get_width()/2, sig_y,
                            '*', ha='center', fontsize=10, color='#F18F01')

            ax.axhline(y=0, color='black', linewidth=1)
            ax.set_xticks(x)
            ax.set_xticklabels([name.split(':')[0] for name in test_names],
                               rotation=20, ha='right', fontsize=9)
            ax.set_ylabel('Correlation', fontsize=10, fontweight='bold')
            ax.set_title(subtitle, fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y', linestyle=':')
            ax.tick_params(labelsize=9)

        # 1. 替代目标变量矩阵
        if 'alternative_targets' in robustness_results:
            ax1 = axes[0]
            target_res = robustness_results['alternative_targets']['results']
            test_names = target_res['test_name'].values
            correlations = target_res['correlation'].values
            p_values = target_res['p_value'].values
            plot_robustness_bars(ax1, test_names, correlations, p_values, '(a) Alt. Dependent Variables')

        # 2. 替代情感指标矩阵
        if 'alternative_sentiments' in robustness_results:
            ax2 = axes[1]
            sentiment_res = robustness_results['alternative_sentiments']['results']
            test_names = sentiment_res['test_name'].values
            correlations = sentiment_res['correlation'].values
            p_values = sentiment_res['p_value'].values
            plot_robustness_bars(ax2, test_names, correlations, p_values, '(b) Alt. Sentiment Measures')

        # 添加整体一致性信息
        overall_consistency = robustness_results.get('overall_consistency', 0)
        fig.text(0.5, 0.02, f'Overall Consistency: {overall_consistency*100:.1f}%',
                ha='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))

        fig.suptitle(title, fontsize=11, fontweight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0.06, 1, 0.95])

        self.current_figure = fig
        return fig

    def plot_out_of_sample_performance(
        self,
        oos_results: Dict[str, Any],
        title: str = "In-Sample vs Out-of-Sample Performance"
    ) -> Figure:
        """
        绘制样本内外预测表现对比图

        Args:
            oos_results: 样本外预测结果字典，需包含：
                - 'in_sample_acc': 样本内准确率
                - 'out_of_sample': {'accuracy': float, 'f1': float, ...}
                - 'fold_results': List[Dict] (可选，滚动窗口结果)
            title: 图表标题

        Returns:
            Figure对象
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))  # 增大高度
        fig.suptitle(title, fontweight='bold', y=0.995)

        # 子图1: 准确率对比柱状图
        ax1 = axes[0, 0]
        in_sample_acc = oos_results.get('in_sample_acc', 0)
        oos_acc = oos_results.get('out_of_sample', {}).get('accuracy', 0)

        categories = ['In-Sample', 'Out-of-Sample']
        accuracies = [in_sample_acc, oos_acc]
        colors = [COLOR_POSITIVE, COLOR_NEGATIVE]

        bars = ax1.bar(categories, accuracies, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim([0, 1])
        ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random Baseline')
        ax1.grid(True, alpha=0.3, axis='y')
        ax1.legend()

        # 添加数值标签
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{acc:.2%}', ha='center', va='bottom', fontweight='bold')

        # 标注过拟合程度 - 使用专业配色
        overfit = (in_sample_acc - oos_acc) * 100
        ax1.text(0.5, 0.95, f'Overfitting: {overfit:.2f}%',
                transform=ax1.transAxes, ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        ax1.set_title('(a) Accuracy Comparison', fontweight='bold')

        # 子图2: 多指标对比雷达图
        ax2 = axes[0, 1]
        oos_metrics = oos_results.get('out_of_sample', {})
        metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        in_sample_values = [
            in_sample_acc,
            oos_results.get('in_sample_precision', in_sample_acc),
            oos_results.get('in_sample_recall', in_sample_acc),
            oos_results.get('in_sample_f1', in_sample_acc)
        ]
        oos_values = [
            oos_metrics.get('accuracy', 0),
            oos_metrics.get('precision', 0),
            oos_metrics.get('recall', 0),
            oos_metrics.get('f1', 0)
        ]

        x = np.arange(len(metrics_names))
        width = 0.35

        ax2.bar(x - width/2, in_sample_values, width, label='In-Sample',
               color=COLOR_POSITIVE, alpha=0.7)
        ax2.bar(x + width/2, oos_values, width, label='Out-of-Sample',
               color=COLOR_NEGATIVE, alpha=0.7)

        ax2.set_ylabel('Score')
        ax2.set_xticks(x)
        ax2.set_xticklabels(metrics_names, rotation=15, ha='right')
        ax2.set_ylim([0, 1])
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_title('(b) Multi-metric Comparison', fontweight='bold')

        # 子图3: 滚动窗口准确率变化
        ax3 = axes[1, 0]
        fold_results = oos_results.get('fold_results', [])

        if fold_results:
            fold_accs = [f.get('accuracy', 0) for f in fold_results]
            fold_indices = list(range(1, len(fold_accs) + 1))

            ax3.plot(fold_indices, fold_accs, marker='o', color=COLOR_PRIMARY,
                    linewidth=2, markersize=6, label='Window Accuracy')
            ax3.axhline(y=np.mean(fold_accs), color=COLOR_NEGATIVE, linestyle='--',
                       label=f'Mean: {np.mean(fold_accs):.2%}')
            ax3.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)

            ax3.set_xlabel('Window Number')
            ax3.set_ylabel('Accuracy')
            ax3.set_title('(c) Rolling Window Stability', fontweight='bold')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'No rolling window data', ha='center', va='center',
                    transform=ax3.transAxes)
            ax3.axis('off')

        # 子图4: 混淆矩阵对比
        ax4 = axes[1, 1]
        oos_cm = oos_results.get('out_of_sample', {}).get('confusion_matrix', None)

        if oos_cm is not None:
            import seaborn as sns
            sns.heatmap(oos_cm, annot=True, fmt='d', cmap='Blues', ax=ax4,
                       xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'])
            ax4.set_title('(d) OOS Confusion Matrix', fontweight='bold')
            ax4.set_ylabel('True Label')
            ax4.set_xlabel('Predicted Label')
        else:
            # 如果没有混淆矩阵，显示关键指标汇总
            summary_text = (
                f"Out-of-Sample Summary\n\n"
                f"Accuracy: {oos_acc:.2%}\n"
                f"F1 Score: {oos_metrics.get('f1', 0):.2%}\n"
                f"AUC: {oos_metrics.get('auc', 0):.3f}\n"
                f"Sample Size: {oos_results.get('out_of_sample', {}).get('n_samples', 0)}"
            )
            ax4.text(0.5, 0.5, summary_text, ha='center', va='center',
                    transform=ax4.transAxes,
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
            ax4.axis('off')
            ax4.set_title('(d) Summary', fontweight='bold')

        plt.tight_layout()
        self.current_figure = fig
        return fig

    def plot_placebo_distribution(
        self,
        placebo_results: Dict[str, Any],
        title: str = "Placebo Test Distribution"
    ) -> Figure:
        """
        绘制Placebo检验分布图

        Args:
            placebo_results: Placebo检验结果，需包含：
                - 'true_correlation': 真实相关系数
                - 'placebo_correlations': np.ndarray, 置换相关系数数组
                - 'placebo_pvalue': Placebo p值
            title: 图表标题

        Returns:
            Figure对象
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(title, fontsize=14, fontweight='bold')

        true_corr = placebo_results.get('true_correlation', 0)
        placebo_corrs = placebo_results.get('placebo_correlations', np.array([]))
        placebo_pval = placebo_results.get('placebo_pvalue', 1)

        # 子图1: 直方图 + 核密度估计
        ax1 = axes[0]

        # 绘制Placebo分布直方图
        n, bins, patches = ax1.hist(placebo_corrs, bins=50, density=True,
                                     color='lightblue', alpha=0.6, edgecolor='black',
                                     label='Placebo Distribution')

        # 核密度估计
        from scipy import stats
        kde = stats.gaussian_kde(placebo_corrs)
        x_range = np.linspace(placebo_corrs.min(), placebo_corrs.max(), 200)
        ax1.plot(x_range, kde(x_range), 'b-', linewidth=2, label='KDE')

        # 标注真实相关系数
        ax1.axvline(true_corr, color='red', linestyle='--', linewidth=3,
                   label=f'True Correlation = {true_corr:.4f}')

        # 标注95%和99%置信区间
        ci_95 = np.percentile(placebo_corrs, [2.5, 97.5])
        ci_99 = np.percentile(placebo_corrs, [0.5, 99.5])

        ax1.axvspan(ci_95[0], ci_95[1], alpha=0.2, color='yellow', label='95% CI')
        ax1.axvspan(ci_99[0], ci_99[1], alpha=0.1, color='orange', label='99% CI')

        ax1.set_xlabel('Correlation', fontsize=11)
        ax1.set_ylabel('Density', fontsize=11)
        ax1.set_title('Placebo Permutation Distribution', fontsize=12, fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3, axis='y')

        # 添加统计信息
        placebo_mean = placebo_corrs.mean()
        placebo_std = placebo_corrs.std()
        info_text = (
            f'Placebo Mean: {placebo_mean:.4f}\n'
            f'Placebo Std: {placebo_std:.4f}\n'
            f'p-value: {placebo_pval:.4f}'
        )
        ax1.text(0.02, 0.98, info_text, transform=ax1.transAxes,
                verticalalignment='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # 子图2: 累积分布函数(CDF)
        ax2 = axes[1]

        # 绘制Placebo CDF
        sorted_placebo = np.sort(placebo_corrs)
        cdf = np.arange(1, len(sorted_placebo) + 1) / len(sorted_placebo)
        ax2.plot(sorted_placebo, cdf, 'b-', linewidth=2, label='Placebo CDF')

        # 标注真实相关系数的位置
        true_percentile = (placebo_corrs < true_corr).mean() * 100
        ax2.axvline(true_corr, color='red', linestyle='--', linewidth=3,
                   label=f'True Correlation\n({true_percentile:.1f} percentile)')

        # 标注关键阈值
        ax2.axhline(0.95, color='green', linestyle=':', alpha=0.7, label='95% threshold')
        ax2.axhline(0.99, color='orange', linestyle=':', alpha=0.7, label='99% threshold')

        ax2.set_xlabel('Correlation', fontsize=11)
        ax2.set_ylabel('Cumulative Probability', fontsize=11)
        ax2.set_title('CDF', fontsize=12, fontweight='bold')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)

        # 判断显著性
        if placebo_pval < 0.01:
            significance = "✓ Highly Significant (p < 0.01)"
            color = 'green'
        elif placebo_pval < 0.05:
            significance = "✓ Significant (p < 0.05)"
            color = 'orange'
        else:
            significance = "✗ Not Significant (p ≥ 0.05)"
            color = 'red'

        ax2.text(0.02, 0.98, f'Placebo Test:\n{significance}',
                transform=ax2.transAxes, verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.3))

        plt.tight_layout()
        self.current_figure = fig
        return fig

    def plot_trading_strategy_returns(
        self,
        backtest_results: Dict[str, Any],
        title: str = "Trading Strategy Cumulative Returns"
    ) -> Figure:
        """
        绘制交易策略累计收益曲线

        Args:
            backtest_results: 回测结果，需包含：
                - 'long_short': {'cumulative_returns': pd.Series, 'metrics': Dict}
                - 'long_only': {...}
                - 'benchmark': {...}
            title: 图表标题

        Returns:
            Figure对象
        """
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))  # 增大尺寸
        fig.suptitle(title, fontweight='bold', y=0.995)  # 调整标题位置

        # 子图1: 累计收益曲线
        ax1 = axes[0, 0]

        strategies = ['long_short', 'long_only', 'benchmark']
        strategy_names = {'long_short': 'Long-Short', 'long_only': 'Long-Only', 'benchmark': 'Buy-Hold'}
        colors = {'long_short': COLOR_NEGATIVE, 'long_only': COLOR_PRIMARY, 'benchmark': COLOR_NEUTRAL}

        for strategy in strategies:
            if strategy in backtest_results:
                cum_returns = backtest_results[strategy].get('cumulative_returns')
                if cum_returns is not None:
                    ax1.plot(cum_returns.index, cum_returns.values,
                            label=strategy_names[strategy], color=colors[strategy],
                            linewidth=2)

        ax1.set_xlabel('Date')
        ax1.set_ylabel('Cumulative Return')
        ax1.set_title('(a) Strategy Cumulative Returns', fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

        # 格式化日期轴
        format_date_axis(ax1, interval_months=3, date_format='%Y-%m', rotation=45)

        # 子图2: 性能指标对比柱状图
        ax2 = axes[0, 1]

        metrics_to_plot = ['annual_return', 'sharpe_ratio', 'max_drawdown']
        metric_names = {'annual_return': 'Annual Return',
                       'sharpe_ratio': 'Sharpe Ratio',
                       'max_drawdown': 'Max Drawdown'}

        x = np.arange(len(metrics_to_plot))
        width = 0.25

        for i, strategy in enumerate(strategies):
            if strategy in backtest_results:
                metrics = backtest_results[strategy].get('metrics', {})
                values = [metrics.get(m, 0) for m in metrics_to_plot]
                # 最大回撤取绝对值用于显示
                values[2] = abs(values[2])

                ax2.bar(x + i*width, values, width, label=strategy_names[strategy],
                       color=colors[strategy], alpha=0.7)

        ax2.set_ylabel('Value')
        ax2.set_title('(b) Key Performance Metrics', fontweight='bold')
        ax2.set_xticks(x + width)
        ax2.set_xticklabels([metric_names[m] for m in metrics_to_plot])
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3, axis='y')

        # 子图3: 回撤曲线
        ax3 = axes[1, 0]

        for strategy in strategies:
            if strategy in backtest_results:
                drawdown = backtest_results[strategy].get('drawdown')
                if drawdown is not None:
                    ax3.fill_between(drawdown.index, 0, drawdown.values,
                                    color=colors[strategy], alpha=0.4,
                                    label=strategy_names[strategy])
                    ax3.plot(drawdown.index, drawdown.values,
                            color=colors[strategy], linewidth=1)

        ax3.set_xlabel('Date')
        ax3.set_ylabel('Drawdown')
        ax3.set_title('(c) Strategy Drawdown', fontweight='bold')
        ax3.legend(loc='best')
        ax3.grid(True, alpha=0.3)
        format_date_axis(ax3, interval_months=3, date_format='%Y-%m', rotation=45)

        # 子图4: 性能汇总表格
        ax4 = axes[1, 1]
        ax4.axis('off')

        # 构建汇总表格数据 - 使用缩写策略名避免溢出
        strategy_abbrev = {'long_short': 'L-S', 'long_only': 'Long', 'benchmark': 'B&H'}
        table_data = []
        header_row = ['Metric'] + [strategy_abbrev.get(s, s[:4]) for s in strategies if s in backtest_results]
        table_data.append(header_row)

        metric_list = [
            ('annual_return', 'Ann. Ret', '{:.1%}'),
            ('sharpe_ratio', 'Sharpe', '{:.2f}'),
            ('max_drawdown', 'Max DD', '{:.1%}'),
            ('win_rate', 'Win %', '{:.1%}'),
            ('calmar_ratio', 'Calmar', '{:.2f}')
        ]

        for metric_key, metric_name, fmt in metric_list:
            row = [metric_name]
            for strategy in strategies:
                if strategy in backtest_results:
                    metrics = backtest_results[strategy].get('metrics', {})
                    value = metrics.get(metric_key, 0)
                    row.append(fmt.format(value))
            table_data.append(row)

        table = ax4.table(cellText=table_data, cellLoc='center', loc='center',
                         bbox=[0.05, 0.1, 0.9, 0.8])  # 缩小边距

        # 使用统一的表格样式，减小字体
        style_table(table, header_row=0, alt_rows=True)
        table.auto_set_font_size(False)
        table.set_fontsize(8)  # 减小字体避免溢出
        table.scale(1, 1.8)
        ax4.set_title('(d) Performance Summary', fontweight='bold')

        plt.tight_layout()
        self.current_figure = fig
        return fig

    def plot_regression_diagnostics(
        self,
        residuals: np.ndarray,
        fitted_values: np.ndarray,
        title: str = "Regression Diagnostics"
    ) -> Figure:
        """
        绘制回归诊断4合1图

        Args:
            residuals: 残差数组
            fitted_values: 拟合值数组
            title: 图表标题

        Returns:
            Figure对象
        """
        from scipy import stats

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(title, fontsize=14, fontweight='bold')

        # 子图1: 残差 vs 拟合值 (检验异方差)
        ax1 = axes[0, 0]
        ax1.scatter(fitted_values, residuals, alpha=0.5, s=20, color='#3498db')
        ax1.axhline(y=0, color='red', linestyle='--', linewidth=2)

        # 添加局部平滑曲线 (LOWESS)
        try:
            from statsmodels.nonparametric.smoothers_lowess import lowess
            smoothed = lowess(residuals, fitted_values, frac=0.3)
            ax1.plot(smoothed[:, 0], smoothed[:, 1], color='orange',
                    linewidth=2, label='LOWESS Fit')
            ax1.legend()
        except:
            pass

        ax1.set_xlabel('Fitted Values', fontsize=11)
        ax1.set_ylabel('Residuals', fontsize=11)
        ax1.set_title('Residuals vs Fitted\n(Heteroscedasticity Test)', fontsize=11, fontweight='bold')
        ax1.grid(True, alpha=0.3)

        # 子图2: QQ图 (检验正态性)
        ax2 = axes[0, 1]
        stats.probplot(residuals, dist="norm", plot=ax2)
        ax2.get_lines()[0].set_markerfacecolor('#3498db')
        ax2.get_lines()[0].set_markersize(5)
        ax2.get_lines()[0].set_alpha(0.5)
        ax2.get_lines()[1].set_color('red')
        ax2.get_lines()[1].set_linewidth(2)
        ax2.set_title('Q-Q Plot\n(Normality Test)', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # 子图3: 残差直方图 + 正态分布曲线
        ax3 = axes[1, 0]
        n, bins, patches = ax3.hist(residuals, bins=30, density=True,
                                     color='lightblue', alpha=0.7, edgecolor='black',
                                     label='Residual Distribution')

        # 拟合正态分布曲线
        mu, sigma = residuals.mean(), residuals.std()
        x = np.linspace(residuals.min(), residuals.max(), 100)
        ax3.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2,
                label=f'Normal\nμ={mu:.4f}, σ={sigma:.4f}')

        ax3.set_xlabel('Residuals', fontsize=11)
        ax3.set_ylabel('Density', fontsize=11)
        ax3.set_title('Residual Distribution', fontsize=11, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')

        # 子图4: 残差自相关图 (ACF)
        ax4 = axes[1, 1]

        try:
            from statsmodels.graphics.tsaplots import plot_acf
            plot_acf(residuals, lags=20, ax=ax4, alpha=0.05)
            ax4.set_title('Residual ACF\n(Autocorrelation Test)', fontsize=11, fontweight='bold')
            ax4.set_xlabel('Lag Order', fontsize=10)
            ax4.set_ylabel('Autocorrelation', fontsize=10)
        except Exception as e:
            # 如果plot_acf失败，手动计算ACF
            from statsmodels.tsa.stattools import acf
            acf_values = acf(residuals, nlags=20)
            lags = np.arange(len(acf_values))
            ax4.bar(lags, acf_values, color='#3498db', alpha=0.7)
            ax4.axhline(y=0, color='black', linewidth=0.5)

            # 添加置信区间
            conf_interval = 1.96 / np.sqrt(len(residuals))
            ax4.axhline(y=conf_interval, color='red', linestyle='--', linewidth=1)
            ax4.axhline(y=-conf_interval, color='red', linestyle='--', linewidth=1)

            ax4.set_xlabel('Lag Order', fontsize=10)
            ax4.set_ylabel('Autocorrelation', fontsize=10)
            ax4.set_title('Residual ACF\n(Autocorrelation Test)', fontsize=11, fontweight='bold')
            ax4.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        self.current_figure = fig
        return fig

    def save(self, filename: str, output_dir: str = None, formats: list = None) -> str:
        """
        保存当前图表 (支持多格式输出)

        Args:
            filename (str): 文件名 (带或不带扩展名)
            output_dir (str): 输出目录
            formats (list): 输出格式列表，默认 ['pdf', 'png']

        Returns:
            str: 保存路径 (PNG格式)
        """
        if self.current_figure is None:
            raise ValueError("No figure to save")

        output_dir = str(output_dir or OUTPUT_DIR / "figures")
        os.makedirs(output_dir, exist_ok=True)

        # 默认同时输出 PDF (向量) 和 PNG (300 DPI)
        if formats is None:
            formats = ['pdf', 'png']

        # 获取基础文件名 (去除扩展名)
        base_name = filename.rsplit('.', 1)[0] if '.' in filename else filename

        # 使用 journal_style 的 save_figure 函数
        saved_paths = save_figure(
            self.current_figure,
            base_name,
            output_dir,
            formats=formats,
            dpi=300  # 期刊标准 300 DPI
        )

        for path in saved_paths:
            self.logger.info(f"Figure saved: {path}")

        # 返回 PNG 路径
        png_path = os.path.join(output_dir, f"{base_name}.png")
        return png_path if 'png' in formats else saved_paths[0]


class ReportGenerator:
    """
    分析报告生成器

    将分析结果整合为结构化报告。

    Attributes:
        logger (logging.Logger): 日志记录器

    Example:
        >>> generator = ReportGenerator()
        >>> report = generator.generate(analysis_results)
        >>> generator.save("report.md")
    """

    def __init__(self):
        """初始化报告生成器"""
        self.logger = setup_logger("ReportGenerator")
        self.report_content: str = ""

    def generate(
        self,
        correlation_results: Dict = None,
        event_results: Dict = None,
        lag_results: Dict = None,
        ml_results: Dict = None,
        ablation_results: Dict = None
    ) -> str:
        """
        生成分析报告

        Args:
            correlation_results (Dict): 相关性分析结果
            event_results (Dict): 事件研究结果
            lag_results (Dict): 滞后效应结果
            ml_results (Dict): 机器学习结果
            ablation_results (Dict): 消融实验结果

        Returns:
            str: 报告内容（Markdown格式）
        """
        self.logger.info("Generating analysis report...")

        sections = []

        # 报告标题
        sections.append("# 金融文本情感分析研究报告\n")
        sections.append("---\n")

        # 相关性分析
        if correlation_results:
            sections.append(self._format_correlation_section(correlation_results))

        # 事件研究
        if event_results:
            sections.append(self._format_event_section(event_results))

        # 滞后效应
        if lag_results:
            sections.append(self._format_lag_section(lag_results))

        # 机器学习结果
        if ml_results:
            sections.append(self._format_ml_section(ml_results))

        # 消融实验
        if ablation_results:
            sections.append(self._format_ablation_section(ablation_results))

        self.report_content = "\n".join(sections)

        return self.report_content

    def _format_correlation_section(self, results: Dict) -> str:
        """格式化相关性分析部分"""
        section = "## 1. 相关性分析\n\n"

        section += f"**整体相关系数**: {results.get('overall_correlation', 0):.4f}\n\n"
        section += f"**P值**: {results.get('overall_p_value', 1):.4f}\n\n"
        section += f"**样本量**: {results.get('sample_size', 0)}\n\n"

        sig = "Significant" if results.get('is_significant', False) else "Not Significant"
        section += f"**显著性**: {sig} (α=0.05)\n\n"

        return section

    def _format_event_section(self, results: Dict) -> str:
        """格式化事件研究部分"""
        section = "## 2. 事件研究分析\n\n"

        section += f"**利好事件数**: {results.get('positive_count', 0)}\n\n"
        section += f"**利空事件数**: {results.get('negative_count', 0)}\n\n"

        if "positive_return_t1" in results:
            section += f"**利好事件T+1平均收益**: {results['positive_return_t1']*100:+.2f}%\n\n"

        if "negative_return_t1" in results:
            section += f"**利空事件T+1平均收益**: {results['negative_return_t1']*100:+.2f}%\n\n"

        return section

    def _format_lag_section(self, results: Dict) -> str:
        """格式化滞后效应部分"""
        section = "## 3. 滞后效应分析\n\n"

        section += f"**最优滞后期**: T+{results.get('optimal_lag', 1)}\n\n"

        if "lag_effects" in results:
            section += "| 滞后期 | 相关系数 | P值 |\n"
            section += "|--------|----------|-----|\n"

            for _, row in results["lag_effects"].iterrows():
                section += f"| T+{row['lag']} | {row['correlation']:.4f} | {row['p_value']:.4f} |\n"

            section += "\n"

        return section

    def _format_ml_section(self, results: Dict) -> str:
        """格式化机器学习部分"""
        section = "## 4. 机器学习预测\n\n"

        section += f"**最佳模型**: {results.get('best_model', 'N/A')}\n\n"

        if "model_results" in results:
            section += "### 模型性能对比\n\n"
            section += "| 模型 | 准确率 | AUC | F1 |\n"
            section += "|------|--------|-----|----|\n"

            for _, row in results["model_results"].iterrows():
                section += f"| {row['model']} | {row['accuracy']:.4f} | {row['auc']:.4f} | {row['f1']:.4f} |\n"

            section += "\n"

        return section

    def _format_ablation_section(self, results: Dict) -> str:
        """格式化消融实验部分"""
        section = "## 5. 消融实验\n\n"

        if "improvement" in results:
            imp = results["improvement"]
            section += f"**仅技术因子准确率**: {imp.get('tech_accuracy', 0):.4f}\n\n"
            section += f"**技术+情感准确率**: {imp.get('full_accuracy', 0):.4f}\n\n"
            section += f"**情感增量贡献**: {imp.get('improvement', 0):+.2f}%\n\n"

        return section

    def save(self, filename: str, output_dir: str = None) -> str:
        """
        保存报告

        Args:
            filename (str): 文件名
            output_dir (str): 输出目录

        Returns:
            str: 保存路径
        """
        output_dir = output_dir or OUTPUT_DIR / "reports"
        os.makedirs(output_dir, exist_ok=True)

        filepath = os.path.join(output_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(self.report_content)

        self.logger.info(f"Report saved: {filepath}")

        return filepath


# =============================================================================
# 回归诊断可视化（改进：添加残差图和QQ图）
# =============================================================================

def plot_regression_diagnostics(y_true: np.ndarray, y_pred: np.ndarray,
                                title: str = "Regression Diagnostics",
                                save_path: str = None) -> None:
    """
    绘制回归诊断图（四图合一）

    Args:
        y_true: 真实值
        y_pred: 预测值
        title: 图表标题
        save_path: 保存路径（可选）
    """
    import matplotlib.pyplot as plt
    import scipy.stats as stats

    # 计算残差
    residuals = y_true - y_pred
    fitted = y_pred

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    # 1. 残差 vs 拟合值
    ax1 = axes[0, 0]
    ax1.scatter(fitted, residuals, alpha=0.5, s=30, edgecolors='k', linewidths=0.5)
    ax1.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax1.set_xlabel('Fitted Values', fontsize=11)
    ax1.set_ylabel('Residuals', fontsize=11)
    ax1.set_title('Residuals vs Fitted', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # 2. Q-Q图（正态性检验）
    ax2 = axes[0, 1]
    stats.probplot(residuals, dist="norm", plot=ax2)
    ax2.set_title('Q-Q Plot (Normality Test)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # 3. Scale-Location图（同方差性检验）
    ax3 = axes[1, 0]
    standardized_residuals = residuals / np.std(residuals)
    ax3.scatter(fitted, np.sqrt(np.abs(standardized_residuals)), alpha=0.5, s=30,
                edgecolors='k', linewidths=0.5)
    ax3.set_xlabel('Fitted Values', fontsize=11)
    ax3.set_ylabel('√|Standardized Residuals|', fontsize=11)
    ax3.set_title('Scale-Location Plot', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)

    # 4. 残差直方图 + KDE
    ax4 = axes[1, 1]
    ax4.hist(residuals, bins=30, density=True, alpha=0.7, color='skyblue', edgecolor='black')

    # 拟合正态分布
    mu, sigma = residuals.mean(), residuals.std()
    x = np.linspace(residuals.min(), residuals.max(), 100)
    ax4.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label=f'Normal (μ={mu:.3f}, σ={sigma:.3f})')
    ax4.set_xlabel('Residuals', fontsize=11)
    ax4.set_ylabel('Density', fontsize=11)
    ax4.set_title('Residual Distribution', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Regression diagnostics saved: {save_path}")

    plt.close()


# =============================================================================
# 模块导出
# =============================================================================

__all__ = ["FinanceVisualizer", "ReportGenerator", "plot_regression_diagnostics"]
