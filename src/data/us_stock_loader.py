"""
美股数据加载器 (US Stock Data Loader)

从FNSPID数据集加载美股股价和新闻数据。
数据来源: https://github.com/Zdong104/FNSPID_Financial_News_Dataset

作者: SuZX
"""

import os
import sys
import zipfile
import tempfile
from typing import Optional, List
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseCollector, setup_logger
from config import (
    STOCK_POOL, StockInfo, US_STOCK_DATA_DIR, DEFAULT_STOCKS
)


class FNSPIDDownloader:
    """
    FNSPID数据集下载器

    从HuggingFace下载FNSPID数据集中特定股票的数据。

    数据源:
        - 股价: https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_price/full_history.zip
        - 新闻: https://huggingface.co/datasets/Zihan1004/FNSPID (需要datasets库)
    """

    PRICE_URL = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_price/full_history.zip"

    def __init__(self):
        self.logger = setup_logger("FNSPIDDownloader")
        self.data_dir = US_STOCK_DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download_stock_data(
        self,
        symbols: List[str],
        start_date: str = "2020-01-01",
        end_date: str = "2023-12-31"
    ) -> None:
        """
        下载指定股票的数据

        Args:
            symbols: 股票代码列表，如 ["AAPL", "WFC"]
            start_date: 开始日期
            end_date: 结束日期
        """
        symbols = [s.upper() for s in symbols]

        # 检查哪些股票需要下载
        to_download_price = []
        to_download_news = []

        for symbol in symbols:
            price_file = self.data_dir / f"{symbol}_price.csv"
            news_file = self.data_dir / f"{symbol}_news.csv"

            if not price_file.exists():
                to_download_price.append(symbol)
            if not news_file.exists():
                to_download_news.append(symbol)

        if to_download_price:
            self._download_price_data(to_download_price, start_date, end_date)

        if to_download_news:
            self._download_news_data(to_download_news, start_date, end_date)

        self.logger.info(f"数据下载完成，共 {len(symbols)} 只股票")

    def _download_price_data(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str
    ) -> None:
        """下载股价数据"""
        self.logger.info(f"正在下载股价数据: {symbols}")

        # 下载完整的股价zip文件
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "full_history.zip"

            self.logger.info("下载股价数据包 (约500MB，请耐心等待)...")
            response = requests.get(self.PRICE_URL, stream=True)
            total_size = int(response.headers.get('content-length', 0))

            with open(zip_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc="下载进度") as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))

            # 解压并筛选
            self.logger.info("解压并筛选股票数据...")
            with zipfile.ZipFile(zip_path, 'r') as zf:
                for symbol in symbols:
                    # 尝试找到对应股票的文件
                    for name in zf.namelist():
                        if symbol in name and name.endswith('.csv'):
                            with zf.open(name) as f:
                                df = pd.read_csv(f)
                                # 标准化处理
                                df = self._process_price_data(df, symbol, start_date, end_date)
                                if len(df) > 0:
                                    output_path = self.data_dir / f"{symbol}_price.csv"
                                    df.to_csv(output_path, index=False)
                                    self.logger.info(f"保存 {symbol} 股价数据: {len(df)} 条")
                            break

    def _download_news_data(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str
    ) -> None:
        """下载新闻数据 (直接下载CSV并筛选)"""
        self.logger.info(f"正在下载新闻数据: {symbols}")

        # 下载外部新闻CSV
        news_url = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/All_external.csv"

        try:
            self.logger.info("下载新闻数据文件 (约5.7GB，请耐心等待)...")

            # 分块读取大文件
            chunk_size = 100000
            all_news = []

            for chunk in tqdm(pd.read_csv(news_url, chunksize=chunk_size, on_bad_lines='skip'),
                             desc="读取新闻数据"):
                # 筛选目标股票
                if 'Stock_symbol' in chunk.columns:
                    for symbol in symbols:
                        symbol_news = chunk[chunk['Stock_symbol'] == symbol]
                        if len(symbol_news) > 0:
                            all_news.append(symbol_news)

            if not all_news:
                self.logger.warning("未找到目标股票的新闻数据")
                return

            # 合并所有新闻
            df = pd.concat(all_news, ignore_index=True)
            self.logger.info(f"共找到 {len(df)} 条新闻")

            # 按股票保存
            for symbol in symbols:
                stock_news = df[df['Stock_symbol'] == symbol].copy()

                if len(stock_news) == 0:
                    self.logger.warning(f"未找到 {symbol} 的新闻数据")
                    continue

                # 处理新闻数据
                stock_news = self._process_news_data(stock_news, symbol, start_date, end_date)

                if len(stock_news) > 0:
                    output_path = self.data_dir / f"{symbol}_news.csv"
                    stock_news.to_csv(output_path, index=False)
                    self.logger.info(f"保存 {symbol} 新闻数据: {len(stock_news)} 条")

        except Exception as e:
            self.logger.error(f"下载新闻数据失败: {e}")
            self.logger.info("提示: 可以手动从HuggingFace下载新闻数据")
            self.logger.info("URL: https://huggingface.co/datasets/Zihan1004/FNSPID/tree/main/Stock_news")

    def _process_price_data(
        self,
        df: pd.DataFrame,
        symbol: str,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """处理股价数据格式"""
        # 标准化列名
        df.columns = [c.lower().replace(' ', '_') for c in df.columns]

        # 确保有date列
        if 'date' not in df.columns:
            return pd.DataFrame()

        df['date'] = pd.to_datetime(df['date'])

        # 筛选日期范围
        df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]

        # 确保有必要的列
        required_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in df.columns:
                return pd.DataFrame()

        # 添加adj close如果没有
        if 'adj_close' not in df.columns:
            df['adj_close'] = df['close']

        # 按日期排序
        df = df.sort_values('date', ascending=False).reset_index(drop=True)

        return df[['date', 'open', 'high', 'low', 'close', 'adj_close', 'volume']]

    def _process_news_data(
        self,
        df: pd.DataFrame,
        symbol: str,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """处理新闻数据格式"""
        # 重命名列以匹配现有格式
        column_map = {
            'Date': 'date',
            'Article_title': 'title',
            'Stock_symbol': 'symbol',
            'Url': 'url',
            'Publisher': 'publisher',
            'Author': 'author',
            'Article': 'content',
            'Lsa_summary': 'content',  # 如果没有content，用摘要
        }

        df = df.rename(columns=column_map)

        # 处理日期
        df['date'] = pd.to_datetime(df['date'].str.replace(' UTC', ''), errors='coerce')
        df = df.dropna(subset=['date'])

        # 筛选日期范围
        df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]

        # 如果content为空，尝试用摘要填充
        if 'content' in df.columns:
            for summary_col in ['Lexrank_summary', 'Textrank_summary', 'Luhn_summary']:
                if summary_col in df.columns:
                    df['content'] = df['content'].fillna(df[summary_col])

        # 选择需要的列
        output_cols = ['date', 'title', 'symbol', 'url', 'publisher', 'author', 'content']
        available_cols = [c for c in output_cols if c in df.columns]

        df = df[available_cols].copy()
        df = df.sort_values('date', ascending=False).reset_index(drop=True)

        return df


class USStockLoader(BaseCollector):
    """
    美股股价数据加载器

    从本地CSV文件加载FNSPID数据集中的股价数据。

    Attributes:
        stock_code (str): 股票代码，如 "NVDA"
        logger (logging.Logger): 日志记录器

    Example:
        >>> loader = USStockLoader("NVDA")
        >>> df = loader.collect()
        >>> print(df.head())
    """

    def __init__(self, stock_code: str = "NVDA"):
        """
        初始化美股股价加载器

        Args:
            stock_code (str): 股票代码，默认 "NVDA"
        """
        super().__init__()
        self.stock_code = stock_code.upper()
        self.logger = setup_logger("USStockLoader")

    def collect(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        加载股价数据

        Args:
            start_date (Optional[str]): 开始日期，格式 "YYYY-MM-DD"
            end_date (Optional[str]): 结束日期，格式 "YYYY-MM-DD"

        Returns:
            pd.DataFrame: 股价数据，包含 date, open, high, low, close, volume 等列
        """
        file_path = US_STOCK_DATA_DIR / f"{self.stock_code}_price.csv"

        self.logger.info(f"正在加载 {self.stock_code} 股价数据...")

        if not file_path.exists():
            raise FileNotFoundError(f"股价数据文件不存在: {file_path}")

        df = pd.read_csv(file_path)

        # 标准化列名
        df.columns = [c.lower().replace(' ', '_') for c in df.columns]

        # 转换日期
        df['date'] = pd.to_datetime(df['date'])

        # 按日期筛选
        if start_date:
            df = df[df['date'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['date'] <= pd.to_datetime(end_date)]

        # 按日期排序
        df = df.sort_values('date').reset_index(drop=True)

        # 添加股票标识
        df['code'] = self.stock_code
        df['name'] = STOCK_POOL.get(self.stock_code, StockInfo(self.stock_code, self.stock_code, "")).name

        # 重命名 adj_close 为标准格式
        if 'adj_close' in df.columns:
            df = df.rename(columns={'adj_close': 'adj_close'})

        self._data = df
        self.logger.info(f"成功加载 {len(df)} 条股价记录 ({df['date'].min().date()} - {df['date'].max().date()})")

        return self._data


class USNewsLoader(BaseCollector):
    """
    美股新闻数据加载器

    从本地CSV文件加载FNSPID数据集中的新闻数据。

    Attributes:
        stock_code (str): 股票代码，如 "NVDA"
        logger (logging.Logger): 日志记录器

    Example:
        >>> loader = USNewsLoader("NVDA")
        >>> df = loader.collect()
        >>> print(df.head())
    """

    def __init__(self, stock_code: str = "NVDA"):
        """
        初始化美股新闻加载器

        Args:
            stock_code (str): 股票代码，默认 "NVDA"
        """
        super().__init__()
        self.stock_code = stock_code.upper()
        self.logger = setup_logger("USNewsLoader")

    def collect(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        加载新闻数据

        Args:
            start_date (Optional[str]): 开始日期，格式 "YYYY-MM-DD"
            end_date (Optional[str]): 结束日期，格式 "YYYY-MM-DD"

        Returns:
            pd.DataFrame: 新闻数据，包含 date, title, content, url 等列
        """
        file_path = US_STOCK_DATA_DIR / f"{self.stock_code}_news.csv"

        self.logger.info(f"正在加载 {self.stock_code} 新闻数据...")

        if not file_path.exists():
            raise FileNotFoundError(f"新闻数据文件不存在: {file_path}")

        df = pd.read_csv(file_path)

        # 转换日期 (处理 UTC 格式)
        df['date'] = pd.to_datetime(df['date'].str.replace(' UTC', ''), utc=True)
        df['date'] = df['date'].dt.tz_localize(None)  # 移除时区信息

        # 按日期筛选
        if start_date:
            df = df[df['date'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['date'] <= pd.to_datetime(end_date)]

        # 按日期排序
        df = df.sort_values('date', ascending=False).reset_index(drop=True)

        # 添加股票标识
        df['code'] = self.stock_code
        df['name'] = STOCK_POOL.get(self.stock_code, StockInfo(self.stock_code, self.stock_code, "")).name

        # 提取日期部分用于后续匹配
        df['publish_time'] = df['date']
        df['date_str'] = df['date'].dt.strftime('%Y-%m-%d')

        self._data = df
        self.logger.info(f"成功加载 {len(df)} 条新闻 ({df['date'].min().date()} - {df['date'].max().date()})")

        return self._data


__all__ = ["USStockLoader", "USNewsLoader", "FNSPIDDownloader"]
