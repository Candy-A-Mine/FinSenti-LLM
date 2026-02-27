"""
基础类模块 (Base Classes Module)

该模块定义了系统中所有模块的基类，提供统一的接口规范。

主要类:
- BaseCollector: 数据采集器基类
- BaseProcessor: 数据处理器基类
- BaseAnalyzer: 分析器基类
- BaseVisualizer: 可视化器基类

作者: SuZX
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import pandas as pd
import logging
from datetime import datetime


# =============================================================================
# 日志配置
# =============================================================================

def setup_logger(name: str) -> logging.Logger:
    """
    配置并返回日志记录器

    Args:
        name (str): 日志记录器名称，通常使用模块名

    Returns:
        logging.Logger: 配置好的日志记录器实例

    Example:
        >>> logger = setup_logger("data_collector")
        >>> logger.info("开始采集数据")
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # 如果已有处理器则不重复添加
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(name)s - %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


# =============================================================================
# 基类定义
# =============================================================================

class BaseCollector(ABC):
    """
    数据采集器基类

    所有数据采集器的抽象基类，定义了采集器的基本接口。
    子类需要实现 collect() 方法来执行具体的数据采集逻辑。

    Attributes:
        logger (logging.Logger): 日志记录器
        config (Dict): 配置参数字典

    Methods:
        collect(): 抽象方法，执行数据采集
        save(): 保存采集的数据到文件
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        初始化数据采集器

        Args:
            config (Optional[Dict]): 配置参数字典，默认为None
        """
        self.logger = setup_logger(self.__class__.__name__)
        self.config = config or {}
        self._data: Optional[pd.DataFrame] = None

    @abstractmethod
    def collect(self) -> pd.DataFrame:
        """
        执行数据采集

        抽象方法，子类必须实现。用于从数据源采集原始数据。

        Returns:
            pd.DataFrame: 采集到的数据

        Raises:
            NotImplementedError: 如果子类未实现此方法
        """
        raise NotImplementedError("子类必须实现 collect() 方法")

    def save(self, filepath: str, encoding: str = "utf-8-sig") -> None:
        """
        保存数据到CSV文件

        Args:
            filepath (str): 目标文件路径
            encoding (str): 文件编码，默认utf-8-sig以支持Excel打开

        Raises:
            ValueError: 如果没有数据可保存
        """
        if self._data is None or self._data.empty:
            raise ValueError("没有数据可保存，请先执行 collect() 方法")

        self._data.to_csv(filepath, index=False, encoding=encoding)
        self.logger.info(f"数据已保存至: {filepath}")


class BaseProcessor(ABC):
    """
    数据处理器基类

    所有数据处理器的抽象基类，定义了处理器的基本接口。
    子类需要实现 process() 方法来执行具体的数据处理逻辑。

    Attributes:
        logger (logging.Logger): 日志记录器
        config (Dict): 配置参数字典

    Methods:
        process(): 抽象方法，执行数据处理
        load(): 从文件加载数据
        save(): 保存处理后的数据
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        初始化数据处理器

        Args:
            config (Optional[Dict]): 配置参数字典，默认为None
        """
        self.logger = setup_logger(self.__class__.__name__)
        self.config = config or {}
        self._input_data: Optional[pd.DataFrame] = None
        self._output_data: Optional[pd.DataFrame] = None

    @abstractmethod
    def process(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        执行数据处理

        抽象方法，子类必须实现。用于对输入数据进行处理转换。

        Args:
            data (pd.DataFrame): 输入数据

        Returns:
            pd.DataFrame: 处理后的数据

        Raises:
            NotImplementedError: 如果子类未实现此方法
        """
        raise NotImplementedError("子类必须实现 process() 方法")

    def load(self, filepath: str) -> pd.DataFrame:
        """
        从CSV文件加载数据

        Args:
            filepath (str): 数据文件路径

        Returns:
            pd.DataFrame: 加载的数据

        Raises:
            FileNotFoundError: 如果文件不存在
        """
        self._input_data = pd.read_csv(filepath)
        self.logger.info(f"已加载数据: {filepath} ({len(self._input_data)} 条)")
        return self._input_data

    def save(self, filepath: str, encoding: str = "utf-8-sig") -> None:
        """
        保存处理后的数据到CSV文件

        Args:
            filepath (str): 目标文件路径
            encoding (str): 文件编码

        Raises:
            ValueError: 如果没有数据可保存
        """
        if self._output_data is None or self._output_data.empty:
            raise ValueError("没有数据可保存，请先执行 process() 方法")

        self._output_data.to_csv(filepath, index=False, encoding=encoding)
        self.logger.info(f"数据已保存至: {filepath}")


class BaseAnalyzer(ABC):
    """
    数据分析器基类

    所有数据分析器的抽象基类，定义了分析器的基本接口。
    子类需要实现 analyze() 方法来执行具体的分析逻辑。

    Attributes:
        logger (logging.Logger): 日志记录器
        config (Dict): 配置参数字典
        results (Dict): 分析结果字典

    Methods:
        analyze(): 抽象方法，执行数据分析
        get_summary(): 获取分析结果摘要
        save_results(): 保存分析结果
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        初始化数据分析器

        Args:
            config (Optional[Dict]): 配置参数字典，默认为None
        """
        self.logger = setup_logger(self.__class__.__name__)
        self.config = config or {}
        self.results: Dict[str, Any] = {}

    @abstractmethod
    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行数据分析

        抽象方法，子类必须实现。用于对输入数据进行统计分析。

        Args:
            data (pd.DataFrame): 输入数据

        Returns:
            Dict[str, Any]: 分析结果字典

        Raises:
            NotImplementedError: 如果子类未实现此方法
        """
        raise NotImplementedError("子类必须实现 analyze() 方法")

    def get_summary(self) -> str:
        """
        获取分析结果的文本摘要

        Returns:
            str: 分析结果的格式化文本摘要
        """
        if not self.results:
            return "尚未执行分析，请先调用 analyze() 方法"

        summary_lines = [
            f"{'='*60}",
            f"分析结果摘要 - {self.__class__.__name__}",
            f"{'='*60}",
        ]
        for key, value in self.results.items():
            summary_lines.append(f"  {key}: {value}")

        return "\n".join(summary_lines)

    def save_results(self, filepath: str) -> None:
        """
        保存分析结果到CSV文件

        Args:
            filepath (str): 目标文件路径
        """
        if not self.results:
            self.logger.warning("没有结果可保存")
            return

        # 将结果转换为DataFrame保存
        if isinstance(self.results.get("data"), pd.DataFrame):
            self.results["data"].to_csv(filepath, index=False, encoding="utf-8-sig")
        else:
            pd.DataFrame([self.results]).to_csv(filepath, index=False, encoding="utf-8-sig")

        self.logger.info(f"分析结果已保存至: {filepath}")


class BaseVisualizer(ABC):
    """
    可视化器基类

    所有可视化器的抽象基类，定义了可视化的基本接口。
    子类需要实现 plot() 方法来执行具体的绑图逻辑。

    Attributes:
        logger (logging.Logger): 日志记录器
        config (Dict): 配置参数字典
        figure_path (str): 图像保存路径

    Methods:
        plot(): 抽象方法，执行绑图
        save(): 保存图像文件
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        初始化可视化器

        Args:
            config (Optional[Dict]): 配置参数字典，默认为None
        """
        self.logger = setup_logger(self.__class__.__name__)
        self.config = config or {}
        self.figure_path: Optional[str] = None

    @abstractmethod
    def plot(self, data: pd.DataFrame, **kwargs) -> None:
        """
        执行绑图

        抽象方法，子类必须实现。用于生成数据可视化图表。

        Args:
            data (pd.DataFrame): 输入数据
            **kwargs: 其他绑图参数

        Raises:
            NotImplementedError: 如果子类未实现此方法
        """
        raise NotImplementedError("子类必须实现 plot() 方法")

    def save(self, filepath: str, dpi: int = 150) -> None:
        """
        保存图像到文件

        Args:
            filepath (str): 目标文件路径
            dpi (int): 图像分辨率
        """
        import matplotlib.pyplot as plt

        plt.savefig(filepath, dpi=dpi, bbox_inches="tight")
        plt.close()
        self.figure_path = filepath
        self.logger.info(f"图像已保存至: {filepath}")
