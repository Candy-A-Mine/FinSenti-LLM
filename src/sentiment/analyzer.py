"""
情感分析模块 (Sentiment Analysis Module)

该模块负责使用大语言模型对新闻文本进行情感分析。

主要类:
- SentimentAnalyzer: 情感分析器

依赖:
- ollama: 本地LLM服务
- requests: HTTP请求库

作者: SuZX
"""

import os
import sys
import json
import re
import time
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseProcessor, setup_logger
from config import SENTIMENT_CONFIG, SentimentConfig


class SentimentAnalyzer(BaseProcessor):
    """
    情感分析器 (复杂方案)

    使用本地部署的大语言模型（通过Ollama）对新闻文本进行情感分析。
    采用中文few-shot + CoT方案，输出JSON格式结果。

    Attributes:
        sentiment_config (SentimentConfig): 情感分析配置
        logger (logging.Logger): 日志记录器

    Sentiment Score Scale:
        - [0.7, 1.0]: 强烈利好（重大正面事件）
        - [0.3, 0.7): 利好（正面消息）
        - [-0.3, 0.3): 中性（无明显影响）
        - [-0.7, -0.3): 利空（负面消息）
        - [-1.0, -0.7): 强烈利空（重大负面事件）

    Example:
        >>> analyzer = SentimentAnalyzer()
        >>> df_news = pd.read_csv("dataset/raw/news_data.csv")
        >>> df_sentiment = analyzer.process(df_news)
        >>> analyzer.save("dataset/processed/news_sentiment.csv")
    """

    # 摘要最大字符数
    MAX_CONTENT_LENGTH = 300

    # 情感分析提示词模板（英文few-shot + CoT，支持多股票）
    PROMPT_TEMPLATE = """You are a professional financial analyst. Evaluate the impact of this news on {stock_name} ({stock_code}) stock price.

## Scoring Criteria (Be more sensitive, avoid excessive neutral ratings)
- [0.6, 1.0]: Strong Positive - earnings beat, major partnerships, breakthrough products, demand surge
- [0.3, 0.6): Positive - good earnings, new products, analyst upgrades, positive outlook
- [0.1, 0.3): Slight Positive - general positive mention, market optimism, sector tailwinds
- [-0.1, 0.1]: Neutral - ONLY for news with absolutely no relevance to {stock_code}
- [-0.3, -0.1): Slight Negative - minor concerns, market caution, sector headwinds
- [-0.6, -0.3): Negative - earnings miss, competition threats, downgrade, negative outlook
- [-1.0, -0.6): Strong Negative - major losses, regulatory penalties, executive issues

IMPORTANT RULES:
1. News mentioning {stock_code} directly should NOT be neutral unless truly ambiguous
2. {industry_context}
3. Competitor news usually slightly negative for {stock_code}
4. Macro news (Fed, rates) should get slight scores based on impact direction
5. Only use neutral [-0.1, 0.1] for completely irrelevant news

## News to Analyze

Title: {{title}}
Summary: {{content}}

Output JSON only (format: {{"score": float, "reason": "brief explanation", "confidence": float}}):"""

    # 各行业的上下文提示
    INDUSTRY_CONTEXT = {
        "Semiconductors": "AI/chip/semiconductor news affects {stock_code} - give appropriate positive/negative score",
        "Technology": "Technology sector news and innovation affects {stock_code} - give appropriate score",
        "Financial Services": "Banking/finance/interest rate news affects {stock_code} - give appropriate score",
        "Energy": "Oil price, energy policy, and ESG news affects {stock_code} - give appropriate score",
    }

    def __init__(self, sentiment_config: Optional[SentimentConfig] = None, stock_code: str = "NVDA"):
        """
        初始化情感分析器

        Args:
            sentiment_config (Optional[SentimentConfig]): 情感分析配置，
                默认使用全局配置 SENTIMENT_CONFIG
            stock_code (str): 股票代码，默认"NVDA"
        """
        super().__init__()
        self.sentiment_config = sentiment_config or SENTIMENT_CONFIG
        self.stock_code = stock_code.upper()
        self.logger = setup_logger("SentimentAnalyzer")

        # 从配置获取股票信息
        from config import STOCK_POOL
        stock_info = STOCK_POOL.get(self.stock_code)
        if stock_info:
            self.stock_name = stock_info.name
            self.industry = stock_info.industry
        else:
            self.stock_name = self.stock_code
            self.industry = "Technology"

        # 构建当前股票的prompt模板
        industry_context = self.INDUSTRY_CONTEXT.get(
            self.industry,
            f"Sector-specific news affects {self.stock_code} - give appropriate score"
        ).format(stock_code=self.stock_code)

        self.prompt_template = self.PROMPT_TEMPLATE.format(
            stock_name=self.stock_name,
            stock_code=self.stock_code,
            industry_context=industry_context
        )

        # 禁用所有代理（Ollama 是本地服务）
        for key in ["http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
            os.environ.pop(key, None)
        os.environ["NO_PROXY"] = "*"

        # 创建 Session 复用 HTTP 连接
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=32,
            pool_maxsize=32,
            max_retries=3
        )
        self.session.mount("http://", adapter)

    def _check_ollama_service(self) -> bool:
        """
        检查Ollama服务是否可用

        向Ollama API发送测试请求，验证服务状态。

        Returns:
            bool: 服务可用返回True，否则返回False
        """
        try:
            response = requests.get(
                "http://localhost:11434/api/tags",
                timeout=5,
                proxies={"http": None, "https": None}  # 禁用代理
            )
            return response.status_code == 200
        except requests.RequestException:
            return False

    def _rule_based_sentiment(self, title: str, content: str) -> float:
        """
        基于规则的情感分析（备用方案）

        当LLM服务不可用时，使用关键词规则进行简单情感分析。

        Args:
            title (str): 新闻标题
            content (str): 新闻内容

        Returns:
            float: 情感分数
        """
        text = (title + " " + (content or "")).lower()

        # 正面关键词
        positive_words = [
            "上涨", "大涨", "涨停", "利好", "突破", "创新高", "增长",
            "盈利", "分红", "回购", "增持", "业绩预增", "超预期",
            "合作", "中标", "获批", "订单", "扩产", "产能"
        ]

        # 负面关键词
        negative_words = [
            "下跌", "大跌", "跌停", "利空", "下滑", "创新低", "亏损",
            "减持", "质押", "违规", "处罚", "下调", "低于预期",
            "诉讼", "风险", "警示", "退市", "暴雷", "爆仓"
        ]

        # 计算分数
        pos_count = sum(1 for w in positive_words if w in text)
        neg_count = sum(1 for w in negative_words if w in text)

        if pos_count + neg_count == 0:
            return 0.0

        score = (pos_count - neg_count) / (pos_count + neg_count)
        return max(-1.0, min(1.0, score))

    def _truncate_content(self, content: str, title: str = "") -> str:
        """
        截断内容到最大长度，空内容时使用标题代替

        Args:
            content (str): 原始内容
            title (str): 新闻标题（备用）

        Returns:
            str: 截断后的内容
        """
        import pandas as pd

        # 处理空内容：用标题代替
        if pd.isna(content) or not str(content).strip():
            if title and str(title).strip():
                return f"[仅标题] {str(title).strip()}"
            return "无"

        content = str(content).strip()
        if len(content) > self.MAX_CONTENT_LENGTH:
            return content[:self.MAX_CONTENT_LENGTH] + "..."
        return content if content else "无"

    def _call_llm(self, prompt: str, max_retries: int = 3) -> Optional[str]:
        """
        调用本地LLM模型（带重试机制）

        通过Ollama API发送请求，获取模型响应。
        失败时使用指数退避策略重试。

        Args:
            prompt (str): 输入提示词
            max_retries (int): 最大重试次数，默认3次

        Returns:
            Optional[str]: 模型响应文本，失败返回None
        """
        for attempt in range(max_retries):
            try:
                response = self.session.post(
                    self.sentiment_config.api_url,
                    json={
                        "model": self.sentiment_config.model_name,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": self.sentiment_config.temperature,
                            "num_ctx": 4096,  # 增加上下文长度
                            "num_predict": 150  # 增加输出长度以容纳JSON
                        }
                    },
                    timeout=self.sentiment_config.timeout
                )

                if response.status_code == 200:
                    result = response.json()
                    return result.get("response", "").strip()
                else:
                    self.logger.warning(f"LLM请求失败: HTTP {response.status_code} (尝试 {attempt+1}/{max_retries})")
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)  # 指数退避: 1s, 2s, 4s
                        continue

            except requests.RequestException as e:
                self.logger.warning(f"LLM请求异常: {e} (尝试 {attempt+1}/{max_retries})")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # 指数退避
                    continue

        # 所有重试失败
        self.logger.error(f"LLM调用失败，已重试{max_retries}次")
        return None

    def _parse_sentiment_score(self, response: str) -> Tuple[float, str, float]:
        """
        解析LLM响应中的情感分数（JSON格式）

        从模型响应文本中提取JSON数据，包含分数、理由和置信度。

        Args:
            response (str): LLM响应文本

        Returns:
            Tuple[float, str, float]: (情感分数, 理由, 置信度)

        Note:
            - 如果无法解析JSON，尝试提取数字作为分数
            - 超出范围的值会被裁剪到 [-1.0, 1.0]
        """
        try:
            # 尝试从响应中提取JSON
            json_match = re.search(r'\{[^}]+\}', response)
            if json_match:
                json_str = json_match.group()
                data = json.loads(json_str)
                score = float(data.get("score", 0.0))
                reason = data.get("reason", "")
                confidence = float(data.get("confidence", 0.5))

                # 确保分数在有效范围内
                score = max(-1.0, min(1.0, score))
                confidence = max(0.0, min(1.0, confidence))

                return score, reason, confidence

        except (json.JSONDecodeError, ValueError) as e:
            pass

        # 备用方案：尝试从文本中提取数字
        try:
            numbers = re.findall(r"-?\d+\.?\d*", response)
            if numbers:
                score = float(numbers[0])
                score = max(-1.0, min(1.0, score))
                return score, "解析失败，使用数字提取", 0.3
        except ValueError:
            pass

        # 无法解析时返回中性
        self.logger.warning(f"无法解析情感分数: {response[:100]}...")
        return 0.0, "解析失败", 0.0

    def analyze_single(self, title: str, content: str = "") -> Tuple[float, str, float]:
        """
        分析单条新闻的情感

        Args:
            title (str): 新闻标题
            content (str): 新闻内容摘要

        Returns:
            Tuple[float, str, float]: (情感分数, 理由, 置信度)
        """
        # 截断内容（空内容时用标题代替）
        truncated_content = self._truncate_content(content, title)

        # 构建提示词（使用动态生成的模板）
        prompt = self.prompt_template.format(
            title=title,
            content=truncated_content
        )

        # 调用LLM
        response = self._call_llm(prompt)

        if response is None:
            return 0.0, "LLM调用失败", 0.0

        # 解析JSON结果
        score, reason, confidence = self._parse_sentiment_score(response)

        return score, reason, confidence

    def process(self, data: pd.DataFrame, max_workers: int = 8) -> pd.DataFrame:
        """
        批量分析新闻情感（并发版本）

        使用线程池并发调用LLM，处理速度约2条/秒（复杂方案）。

        Args:
            data (pd.DataFrame): 新闻数据，必须包含 'title' 列，
                可选包含 'content' 列
            max_workers (int): 并发线程数，默认8（复杂方案降低并发）

        Returns:
            pd.DataFrame: 添加了 'sentiment_score', 'sentiment_reason',
                'sentiment_confidence' 列的数据

        Raises:
            RuntimeError: 如果Ollama服务不可用
        """
        self.logger.info("=" * 60)
        self.logger.info(f"开始情感分析 (复杂方案: few-shot + CoT)")
        self.logger.info(f"目标股票: {self.stock_name} ({self.stock_code})")
        self.logger.info(f"行业: {self.industry}")
        self.logger.info(f"待分析新闻: {len(data)} 条")
        self.logger.info(f"并发线程数: {max_workers}")
        self.logger.info(f"预计耗时: {len(data) / 2 / 60:.1f} 分钟")
        self.logger.info("=" * 60)

        # 检查服务状态
        if not self._check_ollama_service():
            raise RuntimeError(
                "Ollama服务不可用，请确保已启动 ollama serve"
            )

        self._input_data = data.copy()

        # 准备任务列表
        tasks = []
        for idx, row in data.iterrows():
            tasks.append((idx, row.get("title", ""), row.get("content", "")))

        # 结果字典 {idx: (score, reason, confidence)}
        results = {}

        # 并发处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_idx = {
                executor.submit(self.analyze_single, title, content): idx
                for idx, title, content in tasks
            }

            # 使用tqdm显示进度
            with tqdm(total=len(tasks), desc="情感分析(复杂)", unit="条") as pbar:
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        result = future.result()
                        results[idx] = result
                    except Exception as e:
                        self.logger.warning(f"任务 {idx} 失败: {e}")
                        results[idx] = (0.0, "处理失败", 0.0)
                    pbar.update(1)

        # 按原始顺序排列结果
        scores = []
        reasons = []
        confidences = []
        for idx, _, _ in tasks:
            score, reason, confidence = results[idx]
            scores.append(score)
            reasons.append(reason)
            confidences.append(confidence)

        # 添加新列
        self._output_data = data.copy()
        self._output_data["sentiment_score"] = scores
        self._output_data["sentiment_reason"] = reasons
        self._output_data["sentiment_confidence"] = confidences

        # 统计信息
        self._log_statistics()

        return self._output_data

    def _log_statistics(self) -> None:
        """
        记录情感分析统计信息
        """
        if self._output_data is None:
            return

        scores = self._output_data["sentiment_score"]
        confidences = self._output_data.get("sentiment_confidence", pd.Series([0.5] * len(scores)))

        self.logger.info("-" * 60)
        self.logger.info("情感分析统计 (复杂方案):")
        self.logger.info(f"  平均分数: {scores.mean():.4f}")
        self.logger.info(f"  标准差: {scores.std():.4f}")
        self.logger.info(f"  最大值: {scores.max():.4f}")
        self.logger.info(f"  最小值: {scores.min():.4f}")
        self.logger.info(f"  平均置信度: {confidences.mean():.4f}")

        # 分类统计（使用更细的区间）
        strong_positive = (scores >= 0.7).sum()
        positive = ((scores >= 0.3) & (scores < 0.7)).sum()
        neutral = ((scores > -0.3) & (scores < 0.3)).sum()
        negative = ((scores <= -0.3) & (scores > -0.7)).sum()
        strong_negative = (scores <= -0.7).sum()

        total = len(scores)
        self.logger.info(f"  强烈利好: {strong_positive} 条 ({strong_positive/total*100:.1f}%)")
        self.logger.info(f"  利好: {positive} 条 ({positive/total*100:.1f}%)")
        self.logger.info(f"  中性: {neutral} 条 ({neutral/total*100:.1f}%)")
        self.logger.info(f"  利空: {negative} 条 ({negative/total*100:.1f}%)")
        self.logger.info(f"  强烈利空: {strong_negative} 条 ({strong_negative/total*100:.1f}%)")

        # 非中性比例
        non_neutral = total - neutral
        self.logger.info(f"  非中性比例: {non_neutral/total*100:.1f}%")

    def get_sentiment_label(self, score: float) -> str:
        """
        将情感分数转换为文字标签

        Args:
            score (float): 情感分数

        Returns:
            str: 情感标签
        """
        if score >= 0.7:
            return "强烈利好"
        elif score >= 0.3:
            return "利好"
        elif score > -0.3:
            return "中性"
        elif score > -0.7:
            return "利空"
        else:
            return "强烈利空"


# =============================================================================
# 模块导出
# =============================================================================

__all__ = ["SentimentAnalyzer"]
