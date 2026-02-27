"""
数据采集模块 (Data Collection Module)

该模块负责从外部数据源采集股票行情和新闻数据。

主要类:
- StockCollector: 股票行情数据采集器
- NewsCollector: 新闻数据采集器
- DataCollectorFactory: 数据采集器工厂类

依赖:
- akshare: A股数据接口库
- pandas: 数据处理库

作者: SuZX
"""

import os
import sys
import time
from typing import Dict, List, Optional
from datetime import datetime, timedelta

import pandas as pd
import akshare as ak

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseCollector, setup_logger
from config import (
    STOCK_POOL, StockInfo, FETCH_CONFIG, FetchConfig,
    RAW_DATA_DIR, US_STOCK_DATA_DIR
)


class StockCollector(BaseCollector):
    """
    股票行情数据采集器

    从AKShare接口采集A股股票的历史行情数据，包括：
    - 开盘价、收盘价、最高价、最低价
    - 成交量、成交额
    - 涨跌幅、换手率

    Attributes:
        stock_pool (Dict[str, StockInfo]): 股票池配置
        fetch_config (FetchConfig): 采集配置参数
        logger (logging.Logger): 日志记录器

    Example:
        >>> collector = StockCollector()
        >>> df = collector.collect()
        >>> collector.save("dataset/raw/stock_data.csv")
    """

    def __init__(
        self,
        stock_pool: Optional[Dict[str, StockInfo]] = None,
        fetch_config: Optional[FetchConfig] = None
    ):
        """
        初始化股票行情采集器

        Args:
            stock_pool (Optional[Dict[str, StockInfo]]): 股票池配置，
                默认使用全局配置 STOCK_POOL
            fetch_config (Optional[FetchConfig]): 采集配置，
                默认使用全局配置 FETCH_CONFIG
        """
        super().__init__()
        self.stock_pool = stock_pool or STOCK_POOL
        self.fetch_config = fetch_config or FETCH_CONFIG
        self.logger = setup_logger("StockCollector")

    def _fetch_single_stock(
        self,
        code: str,
        name: str,
        start_date: str,
        end_date: str
    ) -> Optional[pd.DataFrame]:
        """
        采集单只股票的行情数据

        使用AKShare的stock_zh_a_hist接口获取股票历史数据，
        支持自动重试机制以应对网络异常。

        Args:
            code (str): 股票代码，如 "600519"
            name (str): 股票名称，如 "贵州茅台"
            start_date (str): 开始日期，格式 "YYYYMMDD"
            end_date (str): 结束日期，格式 "YYYYMMDD"

        Returns:
            Optional[pd.DataFrame]: 采集到的数据，失败返回None

        Note:
            - 会自动进行最多 fetch_config.retry_times 次重试
            - 每次重试间隔 fetch_config.retry_delay 秒
        """
        self.logger.info(f"正在采集 [{code}] {name} 的行情数据...")

        # 重试机制
        for attempt in range(self.fetch_config.retry_times):
            try:
                # 调用AKShare接口
                df = ak.stock_zh_a_hist(
                    symbol=code,
                    period="daily",
                    start_date=start_date,
                    end_date=end_date,
                    adjust="qfq"  # 前复权
                )

                # 检查数据有效性
                if df is None or df.empty:
                    self.logger.warning(f"[{code}] {name}: 未获取到数据")
                    return None

                # 重命名列为英文
                column_mapping = {
                    "日期": "date",
                    "开盘": "open",
                    "收盘": "close",
                    "最高": "high",
                    "最低": "low",
                    "成交量": "volume",
                    "成交额": "amount",
                    "振幅": "amplitude",
                    "涨跌幅": "pct_change",
                    "涨跌额": "change",
                    "换手率": "turnover"
                }
                df = df.rename(columns=column_mapping)

                # 添加股票标识
                df["code"] = code
                df["name"] = name

                self.logger.info(
                    f"[{code}] {name}: 成功采集 {len(df)} 条记录"
                )
                return df

            except Exception as e:
                # 记录错误并重试
                self.logger.warning(
                    f"[{code}] 采集失败 (尝试 {attempt + 1}/{self.fetch_config.retry_times}): {e}"
                )
                if attempt < self.fetch_config.retry_times - 1:
                    time.sleep(self.fetch_config.retry_delay)

        # 所有重试都失败
        self.logger.error(f"[{code}] {name}: 采集失败，已达最大重试次数")
        return None

    def collect(self) -> pd.DataFrame:
        """
        批量采集所有股票的行情数据

        遍历股票池中的所有股票，采集指定时间范围内的历史行情数据，
        并合并为一个完整的DataFrame。

        Returns:
            pd.DataFrame: 包含所有股票行情数据的DataFrame，
                列包括: date, code, name, open, close, high, low,
                volume, amount, pct_change 等

        Raises:
            RuntimeError: 如果所有股票都采集失败
        """
        self.logger.info("=" * 60)
        self.logger.info("开始批量采集股票行情数据")
        self.logger.info(f"股票数量: {len(self.stock_pool)} 只")
        self.logger.info(f"采集天数: {self.fetch_config.days} 天")
        self.logger.info("=" * 60)

        # 计算日期范围
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (
            datetime.now() - timedelta(days=self.fetch_config.days)
        ).strftime("%Y%m%d")

        # 采集所有股票数据
        all_data: List[pd.DataFrame] = []

        for code, stock_info in self.stock_pool.items():
            df = self._fetch_single_stock(
                code=code,
                name=stock_info.name,
                start_date=start_date,
                end_date=end_date
            )

            if df is not None:
                all_data.append(df)

            # 请求间隔，避免被封
            time.sleep(self.fetch_config.retry_delay)

        # 合并数据
        if not all_data:
            raise RuntimeError("所有股票数据采集失败")

        self._data = pd.concat(all_data, ignore_index=True)
        self._data = self._data.sort_values(["code", "date"])

        self.logger.info("-" * 60)
        self.logger.info(f"采集完成! 总计 {len(self._data)} 条记录")

        return self._data


class NewsCollector(BaseCollector):
    """
    新闻数据采集器

    从AKShare接口采集股票相关的新闻数据，用于后续的情感分析。

    Attributes:
        stock_pool (Dict[str, StockInfo]): 股票池配置
        fetch_config (FetchConfig): 采集配置参数
        logger (logging.Logger): 日志记录器

    Example:
        >>> collector = NewsCollector()
        >>> df = collector.collect()
        >>> collector.save("dataset/raw/news_data.csv")
    """

    def __init__(
        self,
        stock_pool: Optional[Dict[str, StockInfo]] = None,
        fetch_config: Optional[FetchConfig] = None
    ):
        """
        初始化新闻数据采集器

        Args:
            stock_pool (Optional[Dict[str, StockInfo]]): 股票池配置
            fetch_config (Optional[FetchConfig]): 采集配置
        """
        super().__init__()
        self.stock_pool = stock_pool or STOCK_POOL
        self.fetch_config = fetch_config or FETCH_CONFIG
        self.logger = setup_logger("NewsCollector")

    def _fetch_single_stock_news(
        self,
        code: str,
        name: str
    ) -> Optional[pd.DataFrame]:
        """
        采集单只股票的新闻数据

        使用AKShare的stock_news_em接口获取股票相关新闻。

        Args:
            code (str): 股票代码
            name (str): 股票名称

        Returns:
            Optional[pd.DataFrame]: 新闻数据，失败返回None
        """
        self.logger.info(f"正在采集 [{code}] {name} 的新闻数据...")

        for attempt in range(self.fetch_config.retry_times):
            try:
                # 调用AKShare接口
                df = ak.stock_news_em(symbol=code)

                if df is None or df.empty:
                    self.logger.warning(f"[{code}] {name}: 未获取到新闻")
                    return None

                # 重命名列
                column_mapping = {
                    "关键词": "keyword",
                    "新闻标题": "title",
                    "新闻内容": "content",
                    "发布时间": "publish_time",
                    "文章来源": "source",
                    "新闻链接": "url"
                }
                df = df.rename(columns=column_mapping)

                # 添加股票标识
                df["code"] = code
                df["name"] = name

                # 提取日期
                df["date"] = pd.to_datetime(
                    df["publish_time"]
                ).dt.strftime("%Y-%m-%d")

                self.logger.info(
                    f"[{code}] {name}: 成功采集 {len(df)} 条新闻"
                )
                return df

            except Exception as e:
                self.logger.warning(
                    f"[{code}] 采集失败 (尝试 {attempt + 1}/{self.fetch_config.retry_times}): {e}"
                )
                if attempt < self.fetch_config.retry_times - 1:
                    time.sleep(self.fetch_config.retry_delay)

        self.logger.error(f"[{code}] {name}: 新闻采集失败")
        return None

    def collect(self) -> pd.DataFrame:
        """
        批量采集所有股票的新闻数据

        Returns:
            pd.DataFrame: 包含所有新闻数据的DataFrame
        """
        self.logger.info("=" * 60)
        self.logger.info("开始批量采集新闻数据")
        self.logger.info(f"股票数量: {len(self.stock_pool)} 只")
        self.logger.info("=" * 60)

        all_news: List[pd.DataFrame] = []

        for code, stock_info in self.stock_pool.items():
            df = self._fetch_single_stock_news(code, stock_info.name)

            if df is not None:
                all_news.append(df)

            time.sleep(self.fetch_config.retry_delay)

        if not all_news:
            raise RuntimeError("所有新闻数据采集失败")

        self._data = pd.concat(all_news, ignore_index=True)
        self._data = self._data.sort_values(
            ["publish_time"],
            ascending=False
        )

        self.logger.info("-" * 60)
        self.logger.info(f"采集完成! 总计 {len(self._data)} 条新闻")

        return self._data


class DataCollectorFactory:
    """
    数据采集器工厂类

    使用工厂模式创建不同类型的数据采集器，简化采集器的实例化过程。

    支持的采集器类型:
    - "stock": A股股票行情采集器
    - "news": A股新闻数据采集器
    - "us_stock": 美股股价加载器
    - "us_news": 美股新闻加载器

    Example:
        >>> factory = DataCollectorFactory()
        >>> stock_collector = factory.create("stock")
        >>> news_collector = factory.create("news")
        >>> us_stock_loader = factory.create("us_stock", stock_code="NVDA")
    """

    # 注册的采集器类型映射
    _collectors = {
        "stock": StockCollector,
        "news": NewsCollector
    }

    # 延迟导入美股加载器（避免循环导入）
    _us_loaders_registered = False

    @classmethod
    def _register_us_loaders(cls):
        """延迟注册美股加载器"""
        if not cls._us_loaders_registered:
            from .us_stock_loader import USStockLoader, USNewsLoader
            cls._collectors["us_stock"] = USStockLoader
            cls._collectors["us_news"] = USNewsLoader
            cls._us_loaders_registered = True

    @classmethod
    def create(
        cls,
        collector_type: str,
        **kwargs
    ) -> BaseCollector:
        """
        创建数据采集器实例

        根据指定的类型创建对应的采集器对象。

        Args:
            collector_type (str): 采集器类型，可选 "stock", "news", "us_stock", "us_news"
            **kwargs: 传递给采集器构造函数的额外参数

        Returns:
            BaseCollector: 创建的采集器实例

        Raises:
            ValueError: 如果指定的类型不存在
        """
        # 确保美股加载器已注册
        cls._register_us_loaders()

        if collector_type not in cls._collectors:
            raise ValueError(
                f"未知的采集器类型: {collector_type}. "
                f"可用类型: {list(cls._collectors.keys())}"
            )

        return cls._collectors[collector_type](**kwargs)

    @classmethod
    def register(cls, name: str, collector_class: type) -> None:
        """
        注册新的采集器类型

        允许动态添加新的采集器类型到工厂。

        Args:
            name (str): 采集器类型名称
            collector_class (type): 采集器类
        """
        cls._collectors[name] = collector_class


# =============================================================================
# 模块初始化文件内容
# =============================================================================

__all__ = [
    "StockCollector",
    "NewsCollector",
    "DataCollectorFactory"
]
