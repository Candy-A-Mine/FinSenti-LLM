"""
特征工程模块 (Feature Engineering Module)

该模块负责计算股票的技术指标因子，包括：
- 移动平均线 (MA)
- 相对强弱指标 (RSI)
- MACD指标
- 布林带 (Bollinger Bands)
- 波动率指标

主要类:
- FactorCalculator: 技术因子计算器

作者: SuZX
"""

import os
import sys
from typing import List, Optional

import pandas as pd
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseProcessor, setup_logger
from config import FACTOR_CONFIG, FactorConfig


class FactorCalculator(BaseProcessor):
    """
    技术因子计算器

    该类负责计算股票的各类技术指标，作为机器学习模型的特征输入。
    支持的技术指标包括趋势类、动量类、波动类等多种类型。

    Attributes:
        factor_config (FactorConfig): 因子计算配置参数
        logger (logging.Logger): 日志记录器

    Calculated Factors:
        - MA5, MA10, MA20: 移动平均线
        - RSI: 相对强弱指标
        - MACD, MACD_signal, MACD_hist: MACD指标
        - BB_upper, BB_lower, BB_width: 布林带
        - volatility: 波动率
        - volume_change: 成交量变化率
        - price_volume_corr: 价量相关性

    Example:
        >>> calculator = FactorCalculator()
        >>> df_stock = pd.read_csv("dataset/raw/stock_data.csv")
        >>> df_factors = calculator.process(df_stock)
        >>> calculator.save("dataset/processed/factors.csv")
    """

    def __init__(self, factor_config: Optional[FactorConfig] = None):
        """
        初始化因子计算器

        Args:
            factor_config (Optional[FactorConfig]): 因子配置参数，
                默认使用全局配置 FACTOR_CONFIG
        """
        super().__init__()
        self.factor_config = factor_config or FACTOR_CONFIG
        self.logger = setup_logger("FactorCalculator")

    def _calc_moving_average(
        self,
        series: pd.Series,
        window: int
    ) -> pd.Series:
        """
        计算简单移动平均线

        移动平均线是最基础的趋势跟踪指标，用于平滑价格波动，
        识别趋势方向。

        Args:
            series (pd.Series): 价格序列
            window (int): 窗口期长度

        Returns:
            pd.Series: 移动平均值序列

        Formula:
            MA(n) = (P1 + P2 + ... + Pn) / n
        """
        return series.rolling(window=window, min_periods=1).mean()

    def _calc_rsi(
        self,
        series: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """
        计算相对强弱指标 (RSI)

        RSI是动量振荡指标，用于衡量价格变动的速度和幅度，
        判断超买超卖状态。

        Args:
            series (pd.Series): 价格序列
            period (int): 计算周期，默认14日

        Returns:
            pd.Series: RSI值序列，范围0-100

        Formula:
            RSI = 100 - (100 / (1 + RS))
            RS = 平均上涨幅度 / 平均下跌幅度
        """
        # 计算价格变动
        delta = series.diff()

        # 分离上涨和下跌
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)

        # 计算平均涨跌幅
        avg_gain = gain.rolling(window=period, min_periods=1).mean()
        avg_loss = loss.rolling(window=period, min_periods=1).mean()

        # 计算RSI，避免除零
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def _calc_macd(
        self,
        series: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> tuple:
        """
        计算MACD指标

        MACD是趋势跟踪动量指标，由DIF线、DEA线和MACD柱组成，
        用于判断趋势方向和强度。

        Args:
            series (pd.Series): 价格序列
            fast (int): 快线周期，默认12
            slow (int): 慢线周期，默认26
            signal (int): 信号线周期，默认9

        Returns:
            tuple: (DIF, DEA, MACD柱) 三个Series

        Formula:
            DIF = EMA(12) - EMA(26)
            DEA = EMA(DIF, 9)
            MACD = 2 * (DIF - DEA)
        """
        # 计算指数移动平均
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()

        # 计算MACD各组成部分
        dif = ema_fast - ema_slow
        dea = dif.ewm(span=signal, adjust=False).mean()
        macd_hist = 2 * (dif - dea)

        return dif, dea, macd_hist

    def _calc_bollinger_bands(
        self,
        series: pd.Series,
        period: int = 20,
        std_dev: float = 2.0
    ) -> tuple:
        """
        计算布林带指标

        布林带由中轨、上轨、下轨组成，用于衡量价格波动区间，
        识别超买超卖和突破信号。

        Args:
            series (pd.Series): 价格序列
            period (int): 计算周期，默认20
            std_dev (float): 标准差倍数，默认2.0

        Returns:
            tuple: (上轨, 下轨, 带宽) 三个Series

        Formula:
            中轨 = MA(n)
            上轨 = 中轨 + k * σ
            下轨 = 中轨 - k * σ
            带宽 = (上轨 - 下轨) / 中轨
        """
        # 计算中轨和标准差
        middle = series.rolling(window=period, min_periods=1).mean()
        std = series.rolling(window=period, min_periods=1).std()

        # 计算上下轨
        upper = middle + std_dev * std
        lower = middle - std_dev * std

        # 计算带宽（避免除零）
        width = (upper - lower) / (middle + 1e-10)

        return upper, lower, width

    def _calc_volatility(
        self,
        series: pd.Series,
        window: int = 20
    ) -> pd.Series:
        """
        计算历史波动率

        波动率是衡量价格变动剧烈程度的指标，用于风险评估。

        Args:
            series (pd.Series): 价格序列
            window (int): 计算窗口，默认20日

        Returns:
            pd.Series: 波动率序列

        Formula:
            波动率 = 收益率的滚动标准差
        """
        # 计算收益率
        returns = series.pct_change()

        # 计算滚动标准差作为波动率
        volatility = returns.rolling(window=window, min_periods=1).std()

        return volatility

    def _process_single_stock(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算单只股票的所有技术因子

        对单只股票的历史数据计算全部技术指标。

        Args:
            df (pd.DataFrame): 单只股票的行情数据，
                必须包含 'close', 'volume' 列

        Returns:
            pd.DataFrame: 添加了技术因子的数据
        """
        df = df.copy()
        close = df["close"]
        volume = df["volume"]

        # 0. 收益率（日收益）
        df["return"] = close.pct_change()

        # 1. 移动平均线
        for window in self.factor_config.ma_windows:
            df[f"MA{window}"] = self._calc_moving_average(close, window)

        # 2. RSI指标
        df["RSI"] = self._calc_rsi(close, self.factor_config.rsi_period)

        # 3. MACD指标
        macd, signal, hist = self._calc_macd(
            close,
            self.factor_config.macd_fast,
            self.factor_config.macd_slow,
            self.factor_config.macd_signal
        )
        df["MACD"] = macd
        df["MACD_signal"] = signal
        df["MACD_hist"] = hist

        # 4. 布林带
        bb_upper, bb_lower, bb_width = self._calc_bollinger_bands(
            close,
            self.factor_config.bb_period,
            self.factor_config.bb_std
        )
        df["BB_upper"] = bb_upper
        df["BB_lower"] = bb_lower
        df["BB_width"] = bb_width

        # 5. 波动率
        df["volatility"] = self._calc_volatility(
            close,
            self.factor_config.volatility_window
        )

        # 6. 成交量变化率
        df["volume_change"] = volume.pct_change()

        # 7. 价量相关性（滚动）
        df["price_volume_corr"] = (
            close.rolling(window=20, min_periods=5)
            .corr(volume)
        )

        return df

    def process(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        批量计算所有股票的技术因子

        对输入数据中的每只股票分别计算技术指标。

        Args:
            data (pd.DataFrame): 股票行情数据，必须包含 'code' 列

        Returns:
            pd.DataFrame: 添加了技术因子的完整数据

        Note:
            - 输入数据必须包含 'code', 'close', 'volume' 列
            - 输出数据会移除包含NaN的行
        """
        self.logger.info("=" * 60)
        self.logger.info("开始计算技术因子")
        self.logger.info(f"输入数据: {len(data)} 条")
        self.logger.info("=" * 60)

        self._input_data = data

        # 按股票分组计算
        all_factors: List[pd.DataFrame] = []

        for code in data["code"].unique():
            stock_data = data[data["code"] == code].copy()
            stock_data = stock_data.sort_values("date")

            self.logger.info(
                f"计算 [{code}] {stock_data['name'].iloc[0]} 的技术因子..."
            )

            # 计算因子
            stock_factors = self._process_single_stock(stock_data)
            all_factors.append(stock_factors)

        # 合并结果
        self._output_data = pd.concat(all_factors, ignore_index=True)

        # 移除NaN（因为部分指标需要历史数据）
        original_len = len(self._output_data)
        self._output_data = self._output_data.dropna()

        self.logger.info("-" * 60)
        self.logger.info(
            f"因子计算完成! 有效数据: {len(self._output_data)} 条 "
            f"(移除 {original_len - len(self._output_data)} 条无效数据)"
        )

        return self._output_data

    def get_factor_names(self) -> List[str]:
        """
        获取所有计算的因子名称列表

        Returns:
            List[str]: 因子名称列表
        """
        base_factors = ["RSI", "MACD", "MACD_signal", "MACD_hist",
                       "BB_upper", "BB_lower", "BB_width",
                       "volatility", "volume_change", "price_volume_corr"]

        ma_factors = [f"MA{w}" for w in self.factor_config.ma_windows]

        return ma_factors + base_factors


# =============================================================================
# 模块初始化
# =============================================================================

__all__ = ["FactorCalculator"]
