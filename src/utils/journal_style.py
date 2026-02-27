"""
Journal-Quality Figure Style Configuration

This module provides publication-ready figure styles following
common academic journal standards (Nature, Science, IEEE, Elsevier).

Supports:
- Serif fonts (Times New Roman / DejaVu Serif) for LaTeX compatibility
- Colorblind-friendly palettes
- Automatic label overlap prevention
- Multi-format export (PDF + PNG)

Author: Su Zhixin
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from typing import Dict, Any, Optional, List, Tuple, Union
import numpy as np
import warnings


# =============================================================================
# Journal Standard Color Palettes (Colorblind-friendly)
# =============================================================================

# Primary scientific color palette (based on Paul Tol's palette)
JOURNAL_COLORS = [
    '#0077BB',  # Blue (primary)
    '#EE7733',  # Orange
    '#009988',  # Teal
    '#CC3311',  # Red
    '#33BBEE',  # Cyan
    '#EE3377',  # Magenta
    '#BBBBBB',  # Grey
    '#000000',  # Black
]

# Nature-style color palette
NATURE_COLORS = {
    'blue': '#0077BB',
    'cyan': '#33BBEE',
    'teal': '#009988',
    'orange': '#EE7733',
    'red': '#CC3311',
    'magenta': '#EE3377',
    'grey': '#BBBBBB',
    'black': '#000000',
}

# Semantic colors for financial data
SEMANTIC_COLORS = {
    'positive': '#009988',   # Teal (up/positive)
    'negative': '#CC3311',   # Red (down/negative)
    'neutral': '#BBBBBB',    # Grey
    'highlight': '#EE7733',  # Orange (highlight)
    'primary': '#0077BB',    # Blue (primary)
    'secondary': '#33BBEE',  # Cyan (secondary)
}

# Grayscale palette for print-friendly figures
GRAYSCALE_COLORS = {
    'black': '#000000',
    'dark_gray': '#404040',
    'medium_gray': '#808080',
    'light_gray': '#B0B0B0',
    'very_light': '#D0D0D0',
}


# =============================================================================
# Figure Size Standards
# =============================================================================

# Journal column widths (inches)
FIGURE_WIDTHS = {
    'single': 3.5,      # Single column (~89mm)
    'one_half': 5.25,   # 1.5 column (~133mm)
    'double': 7.0,      # Double column (~178mm)
    'full': 7.5,        # Full page width (~190mm)
}

# Standard aspect ratios
ASPECT_RATIOS = {
    'golden': 0.618,    # Golden ratio
    'standard': 0.75,   # 4:3
    'wide': 0.5,        # 2:1
    'square': 1.0,      # 1:1
}


def get_figure_size(
    width: str = 'single',
    aspect_ratio: Union[str, float] = 'standard',
    height: Optional[float] = None,
    nrows: int = 1,
    ncols: int = 1
) -> Tuple[float, float]:
    """
    Calculate figure size for journal publication.

    Args:
        width: Column width preset ('single', 'one_half', 'double', 'full')
               or float value in inches
        aspect_ratio: Height/width ratio preset or float value
        height: Override height in inches (ignores aspect_ratio if provided)
        nrows: Number of subplot rows (scales height)
        ncols: Number of subplot columns (scales width)

    Returns:
        Tuple of (width, height) in inches
    """
    # Get width
    if isinstance(width, str):
        w = FIGURE_WIDTHS.get(width, 3.5)
    else:
        w = float(width)

    # Get aspect ratio
    if isinstance(aspect_ratio, str):
        ar = ASPECT_RATIOS.get(aspect_ratio, 0.75)
    else:
        ar = float(aspect_ratio)

    # Calculate height
    if height is not None:
        h = height
    else:
        h = w * ar

    # Scale for multiple subplots
    if ncols > 1:
        w = w * ncols * 0.5 + w * 0.5  # Not full linear scaling
    if nrows > 1:
        h = h * nrows * 0.5 + h * 0.5

    return (w, h)


# =============================================================================
# Font Configuration
# =============================================================================

def _get_available_serif_fonts() -> List[str]:
    """Get list of available serif fonts on the system."""
    import matplotlib.font_manager as fm

    available = set(f.name for f in fm.fontManager.ttflist)

    # Priority order for serif fonts
    serif_fonts = [
        'Times New Roman',
        'DejaVu Serif',
        'Liberation Serif',
        'Nimbus Roman',
        'FreeSerif',
        'serif',  # Fallback
    ]

    return [f for f in serif_fonts if f in available or f == 'serif']


def _get_available_sans_fonts() -> List[str]:
    """Get list of available sans-serif fonts (fallback)."""
    import matplotlib.font_manager as fm

    available = set(f.name for f in fm.fontManager.ttflist)

    sans_fonts = [
        'Arial',
        'Helvetica',
        'DejaVu Sans',
        'Liberation Sans',
        'FreeSans',
        'sans-serif',
    ]

    return [f for f in sans_fonts if f in available or f == 'sans-serif']


# =============================================================================
# Journal Style Presets
# =============================================================================

def get_journal_rcparams(style: str = 'default') -> Dict[str, Any]:
    """
    Get journal-quality matplotlib rcParams.

    Args:
        style: Style preset ('default', 'nature', 'ieee', 'elsevier', 'aps')

    Returns:
        Dictionary of matplotlib rcParams
    """
    # Detect available fonts
    serif_fonts = _get_available_serif_fonts()
    sans_fonts = _get_available_sans_fonts()

    # Use serif as primary (matches LaTeX body text)
    primary_font = serif_fonts[0] if serif_fonts else 'serif'

    # Base parameters for all journals
    base_params = {
        # === Font Settings (Serif for LaTeX compatibility) ===
        'font.family': 'serif',
        'font.serif': serif_fonts if serif_fonts else ['DejaVu Serif'],
        'font.sans-serif': sans_fonts if sans_fonts else ['DejaVu Sans'],
        'font.size': 9,
        'mathtext.fontset': 'stix',  # STIX fonts for math (LaTeX-like)

        # === Axes Settings ===
        'axes.linewidth': 0.8,
        'axes.labelsize': 10,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.labelweight': 'normal',
        'axes.labelpad': 4,
        'axes.titlepad': 8,
        'axes.unicode_minus': False,
        'axes.spines.top': False,      # Hide top spine
        'axes.spines.right': False,    # Hide right spine
        'axes.axisbelow': True,        # Grid below data

        # === Tick Settings ===
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 4,
        'ytick.major.size': 4,
        'xtick.minor.size': 2,
        'ytick.minor.size': 2,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.pad': 4,
        'ytick.major.pad': 4,
        'xtick.top': False,
        'ytick.right': False,

        # === Legend Settings ===
        'legend.fontsize': 8,
        'legend.frameon': True,
        'legend.framealpha': 0.9,
        'legend.edgecolor': '0.8',
        'legend.fancybox': False,
        'legend.borderpad': 0.4,
        'legend.labelspacing': 0.3,
        'legend.handlelength': 1.5,
        'legend.handletextpad': 0.5,

        # === Line Settings ===
        'lines.linewidth': 1.5,
        'lines.markersize': 5,
        'lines.markeredgewidth': 0.8,

        # === Figure Settings ===
        'figure.dpi': 150,             # Display DPI
        'figure.figsize': (3.5, 2.625),  # Default single column
        'figure.facecolor': 'white',
        'figure.edgecolor': 'white',
        'figure.autolayout': False,    # Use tight_layout manually

        # === Save Settings ===
        'savefig.dpi': 300,            # Publication DPI
        'savefig.format': 'pdf',
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'savefig.facecolor': 'white',
        'savefig.edgecolor': 'none',

        # === Grid Settings ===
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,
        'grid.linestyle': ':',
        'grid.color': '#CCCCCC',

        # === Patch Settings (for bars, etc.) ===
        'patch.linewidth': 0.8,
        'patch.edgecolor': 'white',

        # === Histogram Settings ===
        'hist.bins': 'auto',
    }

    # Style-specific overrides
    style_overrides = {
        'nature': {
            'font.size': 7,
            'axes.labelsize': 8,
            'axes.titlesize': 9,
            'xtick.labelsize': 7,
            'ytick.labelsize': 7,
            'legend.fontsize': 7,
            'figure.figsize': (3.5, 2.5),
        },
        'ieee': {
            'font.size': 8,
            'axes.labelsize': 9,
            'axes.titlesize': 10,
            'xtick.labelsize': 8,
            'ytick.labelsize': 8,
            'legend.fontsize': 7,
            'figure.figsize': (3.5, 2.4),
        },
        'elsevier': {
            'font.size': 9,
            'axes.labelsize': 10,
            'axes.titlesize': 11,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'legend.fontsize': 8,
            'figure.figsize': (3.5, 2.625),
        },
        'aps': {  # American Physical Society
            'font.size': 8,
            'axes.labelsize': 9,
            'axes.titlesize': 10,
            'xtick.labelsize': 8,
            'ytick.labelsize': 8,
            'legend.fontsize': 7,
            'figure.figsize': (3.4, 2.5),
        },
    }

    params = base_params.copy()
    if style in style_overrides:
        params.update(style_overrides[style])

    return params


# =============================================================================
# Style Application Functions
# =============================================================================

_STYLE_APPLIED = False
_ORIGINAL_RCPARAMS = {}


def apply_journal_style(style: str = 'default', verbose: bool = False) -> None:
    """
    Apply journal-quality style to all subsequent plots.

    This function should be called once at the start of your script.

    Args:
        style: Journal style preset ('default', 'nature', 'ieee', 'elsevier', 'aps')
        verbose: Print font information
    """
    global _STYLE_APPLIED, _ORIGINAL_RCPARAMS

    # Store original params for potential reset
    if not _STYLE_APPLIED:
        _ORIGINAL_RCPARAMS = plt.rcParams.copy()

    # Apply new params
    params = get_journal_rcparams(style)
    plt.rcParams.update(params)

    # Set color cycle
    mpl.rcParams['axes.prop_cycle'] = mpl.cycler(color=JOURNAL_COLORS)

    _STYLE_APPLIED = True

    if verbose:
        print(f"Journal style '{style}' applied:")
        print(f"  Font: {plt.rcParams['font.serif'][0]}")
        print(f"  Display DPI: {plt.rcParams['figure.dpi']}")
        print(f"  Save DPI: {plt.rcParams['savefig.dpi']}")


def reset_style() -> None:
    """Reset matplotlib style to original settings."""
    global _STYLE_APPLIED, _ORIGINAL_RCPARAMS

    if _ORIGINAL_RCPARAMS:
        plt.rcParams.update(_ORIGINAL_RCPARAMS)
        _STYLE_APPLIED = False


# =============================================================================
# Figure Creation Helpers
# =============================================================================

def create_figure(
    width: str = 'single',
    aspect_ratio: Union[str, float] = 'standard',
    nrows: int = 1,
    ncols: int = 1,
    height: Optional[float] = None,
    **kwargs
) -> Tuple[Figure, Union[Axes, np.ndarray]]:
    """
    Create a publication-ready figure with subplots.

    Args:
        width: Column width preset ('single', 'one_half', 'double', 'full')
        aspect_ratio: Height/width ratio preset or float value
        nrows: Number of subplot rows
        ncols: Number of subplot columns
        height: Override height
        **kwargs: Additional arguments for plt.subplots

    Returns:
        Tuple of (figure, axes)
    """
    figsize = get_figure_size(width, aspect_ratio, height, nrows, ncols)

    # Default kwargs
    subplot_kwargs = {
        'figsize': figsize,
        'dpi': plt.rcParams.get('figure.dpi', 150),
        'constrained_layout': False,  # Use tight_layout instead
    }
    subplot_kwargs.update(kwargs)

    fig, axes = plt.subplots(nrows, ncols, **subplot_kwargs)

    return fig, axes


def save_figure(
    fig: Figure,
    filename: str,
    output_dir: str,
    formats: List[str] = None,
    dpi: int = 300,
    close_after: bool = False
) -> List[str]:
    """
    Save figure in multiple formats for journal submission.

    Args:
        fig: Matplotlib figure object
        filename: Base filename (without extension)
        output_dir: Output directory path
        formats: List of formats to save (default: ['pdf', 'png'])
        dpi: Resolution for raster formats
        close_after: Close figure after saving

    Returns:
        List of saved file paths
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    if formats is None:
        formats = ['pdf', 'png']

    saved_paths = []

    for fmt in formats:
        filepath = os.path.join(output_dir, f"{filename}.{fmt}")

        # Use vector DPI=None for vector formats
        save_dpi = dpi if fmt in ['png', 'jpg', 'jpeg', 'tif', 'tiff'] else None

        fig.savefig(
            filepath,
            format=fmt,
            dpi=save_dpi,
            bbox_inches='tight',
            pad_inches=0.05,
            facecolor='white',
            edgecolor='none'
        )
        saved_paths.append(filepath)

    if close_after:
        plt.close(fig)

    return saved_paths


# =============================================================================
# Label and Annotation Helpers
# =============================================================================

def add_panel_label(
    ax: Axes,
    label: str,
    loc: str = 'upper left',
    fontsize: int = 11,
    fontweight: str = 'bold',
    offset: Tuple[float, float] = (-0.12, 1.05)
) -> None:
    """
    Add panel label (A, B, C, etc.) to subplot.

    Args:
        ax: Matplotlib axes object
        label: Panel label text (e.g., '(a)', '(b)', 'A', 'B')
        loc: Location preset ('upper left', 'upper right', etc.)
        fontsize: Label font size
        fontweight: Label font weight
        offset: (x, y) offset in axes coordinates
    """
    loc_offsets = {
        'upper left': (-0.12, 1.05),
        'upper right': (1.02, 1.05),
        'lower left': (-0.12, -0.12),
        'lower right': (1.02, -0.12),
    }

    x, y = loc_offsets.get(loc, offset)

    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight=fontweight,
        va='top' if 'upper' in loc else 'bottom',
        ha='left' if 'left' in loc else 'right'
    )


def auto_rotate_labels(
    ax: Axes,
    axis: str = 'x',
    max_label_length: int = 8,
    rotation: int = 45
) -> None:
    """
    Automatically rotate axis labels if they are too long.

    Args:
        ax: Matplotlib axes object
        axis: Which axis ('x' or 'y')
        max_label_length: Maximum label length before rotation
        rotation: Rotation angle in degrees
    """
    if axis == 'x':
        labels = [t.get_text() for t in ax.get_xticklabels()]
        if any(len(str(l)) > max_label_length for l in labels):
            plt.setp(ax.get_xticklabels(), rotation=rotation, ha='right')
    elif axis == 'y':
        labels = [t.get_text() for t in ax.get_yticklabels()]
        if any(len(str(l)) > max_label_length for l in labels):
            plt.setp(ax.get_yticklabels(), rotation=rotation, ha='right')


def add_value_labels(
    ax: Axes,
    bars,
    fmt: str = '{:.2f}',
    fontsize: int = 8,
    offset_ratio: float = 0.02,
    **kwargs
) -> None:
    """
    Add value labels to bar chart with automatic positioning.

    Args:
        ax: Matplotlib axes object
        bars: Bar container from ax.bar()
        fmt: Format string for values
        fontsize: Label font size
        offset_ratio: Offset as ratio of data range
        **kwargs: Additional text properties
    """
    # Get y-axis limits to calculate offset
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    offset = y_range * offset_ratio

    for bar in bars:
        height = bar.get_height()
        if height >= 0:
            y_pos = height + offset
            va = 'bottom'
        else:
            y_pos = height - offset
            va = 'top'

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            fmt.format(height),
            ha='center',
            va=va,
            fontsize=fontsize,
            **kwargs
        )


def add_significance_markers(
    ax: Axes,
    x: float,
    y: float,
    p_value: float,
    offset: float = 0.02
) -> None:
    """
    Add significance markers (stars) based on p-value.

    Args:
        ax: Matplotlib axes object
        x: X position
        y: Y position (base)
        p_value: P-value for significance
        offset: Offset from y position
    """
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min

    if p_value < 0.001:
        marker = '***'
    elif p_value < 0.01:
        marker = '**'
    elif p_value < 0.05:
        marker = '*'
    elif p_value < 0.1:
        marker = '†'
    else:
        return  # No marker

    ax.text(
        x, y + y_range * offset, marker,
        ha='center', va='bottom',
        fontsize=10, fontweight='bold',
        color=SEMANTIC_COLORS['highlight']
    )


# =============================================================================
# Color Helpers
# =============================================================================

def get_color(name: str) -> str:
    """
    Get color by semantic name.

    Args:
        name: Color name ('positive', 'negative', 'neutral', 'highlight',
              'primary', 'secondary', or index 0-7)

    Returns:
        Hex color string
    """
    if name in SEMANTIC_COLORS:
        return SEMANTIC_COLORS[name]
    elif name in NATURE_COLORS:
        return NATURE_COLORS[name]
    elif isinstance(name, int) and 0 <= name < len(JOURNAL_COLORS):
        return JOURNAL_COLORS[name]
    else:
        return JOURNAL_COLORS[0]  # Default to primary blue


def get_diverging_colors(n: int = 5) -> List[str]:
    """
    Get diverging color palette (negative → neutral → positive).

    Args:
        n: Number of colors (odd number recommended)

    Returns:
        List of hex color strings
    """
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.cm as cm

    # Create custom diverging colormap
    colors = [SEMANTIC_COLORS['negative'], '#FFFFFF', SEMANTIC_COLORS['positive']]
    cmap = LinearSegmentedColormap.from_list('diverging', colors, N=n)

    return [mpl.colors.rgb2hex(cmap(i / (n - 1))) for i in range(n)]


def get_sequential_colors(n: int = 5, base_color: str = 'primary') -> List[str]:
    """
    Get sequential color palette from light to dark.

    Args:
        n: Number of colors
        base_color: Base color name

    Returns:
        List of hex color strings
    """
    base = get_color(base_color)

    # Convert to RGB and create gradient
    import matplotlib.colors as mcolors
    rgb = mcolors.hex2color(base)

    colors = []
    for i in range(n):
        # Interpolate from white to base color
        factor = (i + 1) / n
        r = 1 - factor * (1 - rgb[0])
        g = 1 - factor * (1 - rgb[1])
        b = 1 - factor * (1 - rgb[2])
        colors.append(mcolors.rgb2hex((r, g, b)))

    return colors


# =============================================================================
# English Label Translations
# =============================================================================

LABEL_TRANSLATIONS = {
    # Model names
    '逻辑回归': 'Logistic Regression',
    '随机森林': 'Random Forest',
    '梯度提升': 'Gradient Boosting',
    '支持向量机': 'SVM',

    # Strategy names
    '多空策略': 'Long-Short Strategy',
    '交叉策略': 'Cross Strategy',
    '买入持有': 'Buy-and-Hold',

    # Metrics and labels
    '准确率': 'Accuracy',
    '精确率': 'Precision',
    '召回率': 'Recall',
    '情感分数': 'Sentiment Score',
    '收益率': 'Return',
    '波动率': 'Volatility',
    '成交量': 'Volume',
    '日期': 'Date',
    '股票': 'Stock',
    '相关系数': 'Correlation',
    '样本量': 'Sample Size',
    'p值': 'p-value',

    # Titles
    '模型性能对比': 'Model Performance Comparison',
    '特征重要性': 'Feature Importance',
    '消融实验结果': 'Ablation Study Results',
    '情感-收益相关性分析': 'Sentiment-Return Correlation Analysis',
    '累计收益': 'Cumulative Returns',
    '回归诊断': 'Regression Diagnostics',
    '面板回归系数': 'Panel Regression Coefficients',
    '异质性分析': 'Heterogeneity Analysis',
    '新闻数量对情感效应的调节作用': 'News Volume Moderating Effect on Sentiment',
    '分组相关性对比': 'Group Correlation Comparison',
    '相关性趋势': 'Correlation Trend',
    '各组样本量': 'Sample Size by Group',
    '情感-收益相关系数': 'Sentiment-Return Correlation',
    '趋势线': 'Trend Line',

    # Volume groups
    '低新闻量': 'Low Volume',
    '中新闻量': 'Medium Volume',
    '高新闻量': 'High Volume',
    '平均新闻数': 'Mean News Count',
    '交互效应': 'Interaction Effect',

    # Statistical terms
    '显著': 'Significant',
    '不显著': 'Not Significant',
    '置信区间': 'Confidence Interval',

    # Feature sets
    '仅技术因子': 'Technical Only',
    '仅情感因子': 'Sentiment Only',
    '技术+情感': 'Technical + Sentiment',

    # Market regimes
    '牛市': 'Bull Market',
    '熊市': 'Bear Market',

    # Axis labels
    '年化收益': 'Annual Return',
    '夏普比率': 'Sharpe Ratio',
    '最大回撤': 'Max Drawdown',
    '交易日': 'Trading Days',
    '累计收益率 (%)': 'Cumulative Return (%)',
    '指标': 'Metric',
}


def translate(text: str) -> str:
    """
    Translate Chinese label to English.

    Args:
        text: Original text (may be Chinese or English)

    Returns:
        English translation if available, otherwise original text
    """
    return LABEL_TRANSLATIONS.get(text, text)


def translate_all(text: str) -> str:
    """
    Replace all Chinese labels in a text string with English.

    Args:
        text: Text containing potential Chinese labels

    Returns:
        Text with Chinese labels replaced by English
    """
    result = text
    for zh, en in LABEL_TRANSLATIONS.items():
        result = result.replace(zh, en)
    return result


# =============================================================================
# Initialization Function
# =============================================================================

def init_style(style: str = 'default', verbose: bool = True) -> None:
    """
    Initialize journal-quality plotting style.

    Call this at the start of your script.

    Args:
        style: Journal style preset ('default', 'nature', 'ieee', 'elsevier', 'aps')
        verbose: Print style information
    """
    apply_journal_style(style, verbose=verbose)

    if verbose:
        print("Journal style initialized successfully.")
        print(f"  Primary font: {plt.rcParams['font.serif'][0]}")
        print(f"  Save formats: PDF (vector) + PNG ({plt.rcParams['savefig.dpi']} DPI)")


# =============================================================================
# Unified Annotation Parameters (Journal Standard)
# =============================================================================

# Standard text annotation parameters
TEXT_ANNOTATE_PARAMS = {
    'fontsize': 9,
    'fontweight': 'bold',
    'ha': 'center',
    'va': 'bottom',
}

# Bar chart label parameters
BAR_LABEL_PARAMS = {
    'fontsize': 9,
    'fontweight': 'bold',
    'ha': 'center',
}

# Significance marker parameters
SIG_MARKER_PARAMS = {
    'fontsize': 10,
    'fontweight': 'bold',
    'ha': 'center',
    'color': '#EE7733',  # Orange from JOURNAL_COLORS
}

# Table style parameters
TABLE_STYLE_PARAMS = {
    'header_color': '#0077BB',  # Primary blue
    'header_text_color': 'white',
    'alt_row_color': '#F5F5F5',
    'fontsize': 9,
}


def safe_annotate(
    ax: Axes,
    text: str,
    x: float,
    y: float,
    offset_ratio: float = 0.05,
    prefer_direction: str = 'auto',
    **kwargs
) -> None:
    """
    Safely add text annotation with automatic boundary detection.

    Prevents text from going outside the axes limits by adjusting position.

    Args:
        ax: Matplotlib axes object
        text: Text to annotate
        x: X position in data coordinates
        y: Y position in data coordinates
        offset_ratio: Offset as ratio of data range
        prefer_direction: 'up', 'down', 'auto' (default: auto based on y value)
        **kwargs: Additional text properties
    """
    # Get axes limits
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    x_range = x_max - x_min

    # Calculate offset
    offset = y_range * offset_ratio

    # Determine direction
    if prefer_direction == 'auto':
        # If y is in upper 30%, place below; otherwise above
        if y > y_min + 0.7 * y_range:
            direction = 'down'
        else:
            direction = 'up'
    else:
        direction = prefer_direction

    # Apply offset
    if direction == 'up':
        y_text = y + offset
        va = 'bottom'
    else:
        y_text = y - offset
        va = 'top'

    # Boundary check for y
    if y_text > y_max - 0.05 * y_range:
        y_text = y - offset
        va = 'top'
    elif y_text < y_min + 0.05 * y_range:
        y_text = y + offset
        va = 'bottom'

    # Default params
    params = TEXT_ANNOTATE_PARAMS.copy()
    params['va'] = va
    params.update(kwargs)

    ax.text(x, y_text, text, **params)


def safe_bar_label(
    ax: Axes,
    bars,
    values: list = None,
    fmt: str = '{:.4f}',
    offset_ratio: float = 0.03,
    sig_markers: list = None,
    sig_offset_ratio: float = 0.08,
    **kwargs
) -> None:
    """
    Safely add labels to bar chart with automatic positioning.

    Handles both positive and negative bars, prevents overlap with significance markers.

    Args:
        ax: Matplotlib axes object
        bars: Bar container from ax.bar()
        values: Values to display (if None, uses bar heights)
        fmt: Format string for values
        offset_ratio: Offset as ratio of data range for value labels
        sig_markers: List of significance markers (e.g., ['***', '**', '', '*'])
        sig_offset_ratio: Offset ratio for significance markers
        **kwargs: Additional text properties
    """
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min if y_max != y_min else 1.0
    offset = y_range * offset_ratio
    sig_offset = y_range * sig_offset_ratio

    params = BAR_LABEL_PARAMS.copy()
    params.update(kwargs)

    for i, bar in enumerate(bars):
        height = bar.get_height()
        val = values[i] if values is not None else height

        # Position based on bar direction
        if height >= 0:
            y_text = height + offset
            va = 'bottom'
        else:
            y_text = height - offset
            va = 'top'

        # Value label
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_text,
            fmt.format(val),
            va=va,
            **params
        )

        # Significance marker (if provided)
        if sig_markers is not None and i < len(sig_markers) and sig_markers[i]:
            if height >= 0:
                sig_y = height + sig_offset
            else:
                sig_y = height - sig_offset

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                sig_y,
                sig_markers[i],
                **SIG_MARKER_PARAMS
            )


def format_date_axis(
    ax: Axes,
    interval_months: int = 6,
    date_format: str = '%Y-%m',
    rotation: int = 0
) -> None:
    """
    Format date axis with journal-standard settings.

    Args:
        ax: Matplotlib axes object
        interval_months: Interval between major ticks in months
        date_format: strftime format string
        rotation: Label rotation angle
    """
    import matplotlib.dates as mdates

    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval_months))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=rotation, ha='center' if rotation == 0 else 'right')


def style_table(
    table,
    header_row: int = 0,
    alt_rows: bool = True
) -> None:
    """
    Apply journal-standard styling to matplotlib table.

    Args:
        table: Matplotlib table object
        header_row: Row index of header (default: 0)
        alt_rows: Whether to use alternating row colors
    """
    table.auto_set_font_size(False)
    table.set_fontsize(TABLE_STYLE_PARAMS['fontsize'])

    # Get number of columns from the first row
    n_cols = len([cell for cell in table.get_celld().keys() if cell[0] == 0])
    n_rows = len([cell for cell in table.get_celld().keys() if cell[1] == 0])

    # Style header
    for j in range(n_cols):
        if (header_row, j) in table.get_celld():
            cell = table[(header_row, j)]
            cell.set_facecolor(TABLE_STYLE_PARAMS['header_color'])
            cell.set_text_props(weight='bold', color=TABLE_STYLE_PARAMS['header_text_color'])

    # Alternating row colors
    if alt_rows:
        for i in range(header_row + 1, n_rows):
            for j in range(n_cols):
                if (i, j) in table.get_celld():
                    if i % 2 == 0:
                        table[(i, j)].set_facecolor(TABLE_STYLE_PARAMS['alt_row_color'])


def get_significance_marker(p_value: float) -> str:
    """
    Get significance marker based on p-value.

    Uses standard ASCII characters to avoid font compatibility issues.

    Args:
        p_value: P-value

    Returns:
        Significance marker string ('***', '**', '*', '+', or '')
    """
    if p_value < 0.001:
        return '***'
    elif p_value < 0.01:
        return '**'
    elif p_value < 0.05:
        return '*'
    elif p_value < 0.1:
        return '+'  # Use '+' instead of dagger for better font compatibility
    else:
        return ''


def expand_ylim_for_labels(
    ax: Axes,
    bottom_ratio: float = 0.15,
    top_ratio: float = 0.25
) -> None:
    """
    Expand y-axis limits to make room for labels.

    Args:
        ax: Matplotlib axes object
        bottom_ratio: Extra space at bottom as ratio of data range
        top_ratio: Extra space at top as ratio of data range
    """
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min if y_max != y_min else 1.0

    new_min = y_min - y_range * bottom_ratio if y_min < 0 else y_min
    new_max = y_max + y_range * top_ratio

    ax.set_ylim(new_min, new_max)


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # Color palettes
    'JOURNAL_COLORS',
    'NATURE_COLORS',
    'SEMANTIC_COLORS',
    'GRAYSCALE_COLORS',

    # Size constants
    'FIGURE_WIDTHS',
    'ASPECT_RATIOS',

    # Annotation parameters
    'TEXT_ANNOTATE_PARAMS',
    'BAR_LABEL_PARAMS',
    'SIG_MARKER_PARAMS',
    'TABLE_STYLE_PARAMS',

    # Translation
    'LABEL_TRANSLATIONS',
    'translate',
    'translate_all',

    # Style functions
    'get_journal_rcparams',
    'apply_journal_style',
    'reset_style',
    'init_style',

    # Figure helpers
    'get_figure_size',
    'create_figure',
    'save_figure',

    # Annotation helpers
    'add_panel_label',
    'auto_rotate_labels',
    'add_value_labels',
    'add_significance_markers',
    'safe_annotate',
    'safe_bar_label',
    'format_date_axis',
    'style_table',
    'get_significance_marker',
    'expand_ylim_for_labels',

    # Color helpers
    'get_color',
    'get_diverging_colors',
    'get_sequential_colors',
]
