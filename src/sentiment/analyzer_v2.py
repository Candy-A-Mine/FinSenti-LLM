"""
情感分析模块 V2 - 高精度版本

优化点:
1. 使用 llama3.1:8b 模型
2. Few-shot prompting 提供对齐示例
3. Chain-of-Thought 输出分析理由
4. 使用标题+摘要双输入
5. JSON结构化输出 (分数+理由+置信度)

预期: 准确率+15-20%, 速度下降~16x

作者: SuZX
"""

import os
import sys
import json
import re
import time
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseProcessor, setup_logger
from config import SENTIMENT_CONFIG


class SentimentAnalyzerV2(BaseProcessor):
    """
    高精度情感分析器 V2

    使用 llama3.1:8b + few-shot + CoT 实现更准确的金融情感分析

    改进点 (v2.1):
    - 动态传入股票信息，不再硬编码
    - 为不同行业提供针对性 Few-shot 示例
    - 优化评分引导，减少中性偏向
    """

    # 行业特定的 Few-shot 示例 (平衡版：4个关键示例，覆盖全范围)
    INDUSTRY_EXAMPLES = {
        "Semiconductors": '''1. +0.6 利好: "{symbol} Revenue Beats, AI Demand Strong" → 营收超预期
2. +0.25 轻微利好: "Analysts Upgrade {symbol}" → 分析师看涨
3. -0.25 轻微利空: "{symbol} Faces Competition" → 竞争加剧
4. -0.5 利空: "{symbol} Antitrust Investigation" → 监管调查''',

        "Technology": '''1. +0.55 利好: "{symbol} iPhone Sales Beat Expectations" → 销量超预期
2. +0.25 轻微利好: "{symbol} Services Revenue Growth" → 服务业务增长
3. -0.25 轻微利空: "China Market Concerns for {symbol}" → 市场担忧
4. -0.5 利空: "{symbol} Supply Chain Disruption" → 供应链问题''',

        "Financial Services": '''1. +0.6 利好: "{symbol} Earnings Beat, Dividend Raised" → 盈利超预期+提高股息
2. +0.25 轻微利好: "{symbol} Digital Banking Growth" → 数字化业务增长
3. -0.25 轻微利空: "Interest Rate Pressures {symbol}" → 利率压力
4. -0.55 利空: "{symbol} Regulatory Fine" → 监管罚款''',

        "Energy": '''1. +0.55 利好: "{symbol} Profits Rise on Oil Prices" → 油价上涨利好
2. +0.25 轻微利好: "{symbol} New Oil Discovery" → 新发现储量
3. -0.25 轻微利空: "OPEC Uncertainty Affects {symbol}" → 政策不确定性
4. -0.55 利空: "{symbol} Environmental Lawsuit" → 环保诉讼''',
    }

    # 通用 Prompt 模板 (平衡版：简洁但完整)
    PROMPT_TEMPLATE = '''分析这条新闻对 {company_name} ({symbol}) 股价的影响。

评分规则：
- 大多数金融新闻都有倾向性，提及{symbol}或其行业就应给非0分
- 0分仅限完全无关的新闻
- 正面提及至少+0.2，负面提及至少-0.2

评分：+0.7~1重大利好 | +0.4~0.7利好 | +0.2~0.4轻微利好 | -0.2~0.2中性 | -0.4~-0.2轻微利空 | -0.7~-0.4利空 | -1~-0.7重大利空

示例({industry})：
{examples}

新闻标题: {title}
新闻内容: {summary}

JSON输出(score/reason/confidence):
```json
'''

    # 行业名称映射 (用于匹配示例)
    INDUSTRY_MAP = {
        "Semiconductors": "Semiconductors",
        "Technology": "Technology",
        "Financial Services": "Financial Services",
        "Finance": "Financial Services",
        "Energy": "Energy",
    }

    def __init__(
        self,
        model_name: str = "llama3.1:8b",
        max_workers: int = 2,
        symbol: str = "NVDA",
        company_name: str = "NVIDIA Corporation",
        industry: str = "Semiconductors"
    ):
        """
        初始化V2分析器

        Args:
            model_name: Ollama模型名称，默认 llama3.1:8b
            max_workers: 并发数，默认2
            symbol: 股票代码，如 "NVDA"
            company_name: 公司名称，如 "NVIDIA Corporation"
            industry: 行业名称，如 "Semiconductors"
        """
        super().__init__()
        self.model_name = model_name
        self.max_workers = max_workers
        self.symbol = symbol
        self.company_name = company_name
        self.industry = industry
        self.api_url = "http://localhost:11434/api/generate"
        self.logger = setup_logger("SentimentV2")

        # 禁用代理
        for key in ["http_proxy", "https_proxy", "all_proxy",
                    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
            os.environ.pop(key, None)
        os.environ["NO_PROXY"] = "*"

        # HTTP连接池
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=16,
            pool_maxsize=16,
            max_retries=3
        )
        self.session.mount("http://", adapter)

    def _extract_summary(self, content: str, max_len: int = 500) -> str:
        """提取摘要，限制长度"""
        if not content or pd.isna(content):
            return "无"
        content = str(content).strip()
        if len(content) <= max_len:
            return content
        return content[:max_len] + "..."

    def _call_llm(self, prompt: str, max_retries: int = 3) -> Optional[str]:
        """
        调用LLM（带重试机制）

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
                    self.api_url,
                    json={
                        "model": self.model_name,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.2,  # 稍高温度，避免过于保守的中性评分
                            "num_ctx": 4096,
                            "num_predict": 150,  # 输出JSON+理由
                        }
                    },
                    timeout=120
                )
                if response.status_code == 200:
                    return response.json().get("response", "").strip()
                else:
                    self.logger.warning(f"LLM请求失败: HTTP {response.status_code} (尝试 {attempt+1}/{max_retries})")
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)  # 指数退避: 1s, 2s, 4s
                        continue

            except Exception as e:
                self.logger.warning(f"LLM调用失败: {e} (尝试 {attempt+1}/{max_retries})")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue

        # 所有重试失败
        self.logger.error(f"LLM调用失败，已重试{max_retries}次")
        return None

    def _parse_response(self, response: str) -> dict:
        """
        解析LLM响应的JSON

        Returns:
            dict: {"score": float, "reason": str, "confidence": float}
        """
        default = {"score": 0.0, "reason": "解析失败", "confidence": 0.5}

        if not response:
            return default

        try:
            # 尝试提取JSON块
            json_match = re.search(r'\{[^{}]*"score"[^{}]*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                # 验证并规范化
                score = float(result.get("score", 0))
                score = max(-1.0, min(1.0, score))
                return {
                    "score": score,
                    "reason": str(result.get("reason", ""))[:200],
                    "confidence": float(result.get("confidence", 0.7))
                }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        # 回退: 尝试提取数字
        numbers = re.findall(r'-?\d+\.?\d*', response)
        if numbers:
            score = float(numbers[0])
            return {
                "score": max(-1.0, min(1.0, score)),
                "reason": "从响应中提取数字",
                "confidence": 0.5
            }

        return default

    def _get_examples(self) -> str:
        """获取当前行业的 Few-shot 示例"""
        # 映射行业名称
        mapped_industry = self.INDUSTRY_MAP.get(self.industry, "Technology")
        examples = self.INDUSTRY_EXAMPLES.get(mapped_industry, self.INDUSTRY_EXAMPLES["Technology"])
        # 替换示例中的 {symbol}
        return examples.format(symbol=self.symbol)

    def analyze_single(self, title: str, content: str = "") -> dict:
        """
        分析单条新闻

        Returns:
            dict: {"score": float, "reason": str, "confidence": float}
        """
        summary = self._extract_summary(content)

        # 构建动态 Prompt
        examples = self._get_examples()
        prompt = self.PROMPT_TEMPLATE.format(
            company_name=self.company_name,
            symbol=self.symbol,
            industry=self.industry,
            examples=examples,
            title=title,
            summary=summary
        )

        response = self._call_llm(prompt)
        return self._parse_response(response)

    def process(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        批量分析新闻情感

        Args:
            data: 必须包含 'title' 列，可选 'content' 列

        Returns:
            DataFrame: 添加 sentiment_score, sentiment_reason, sentiment_confidence 列
        """
        self.logger.info("=" * 60)
        self.logger.info(f"开始情感分析 V2 (高精度模式)")
        self.logger.info(f"目标股票: {self.symbol} ({self.company_name})")
        self.logger.info(f"行业: {self.industry}")
        self.logger.info(f"模型: {self.model_name}")
        self.logger.info(f"待分析: {len(data)} 条")
        self.logger.info(f"并发数: {self.max_workers}")
        self.logger.info("=" * 60)

        self._input_data = data.copy()

        # 准备任务
        tasks = []
        for idx, row in data.iterrows():
            tasks.append((idx, row.get("title", ""), row.get("content", "")))

        results = {}

        # 并发处理
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_idx = {
                executor.submit(self.analyze_single, title, content): idx
                for idx, title, content in tasks
            }

            with tqdm(total=len(tasks), desc="情感分析V2", unit="条") as pbar:
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        results[idx] = future.result()
                    except Exception as e:
                        self.logger.warning(f"任务 {idx} 失败: {e}")
                        results[idx] = {"score": 0.0, "reason": str(e), "confidence": 0.0}
                    pbar.update(1)

        # 整理结果
        self._output_data = data.copy()
        scores = []
        reasons = []
        confidences = []

        for idx, _, _ in tasks:
            r = results[idx]
            scores.append(r["score"])
            reasons.append(r["reason"])
            confidences.append(r["confidence"])

        self._output_data["sentiment_score"] = scores
        self._output_data["sentiment_reason"] = reasons
        self._output_data["sentiment_confidence"] = confidences

        self._log_statistics()
        return self._output_data

    def _log_statistics(self) -> None:
        """记录统计信息"""
        if self._output_data is None:
            return

        scores = self._output_data["sentiment_score"]
        confs = self._output_data["sentiment_confidence"]

        self.logger.info("-" * 60)
        self.logger.info(f"V2 情感分析统计 ({self.symbol}):")
        self.logger.info(f"  平均分数: {scores.mean():.4f}")
        self.logger.info(f"  标准差: {scores.std():.4f}")
        self.logger.info(f"  平均置信度: {confs.mean():.2f}")

        # 分布统计 (与新的评分标准对齐: 中性区间 [-0.15, 0.15])
        bins = [(-1.1, -0.4), (-0.4, -0.15), (-0.15, 0.15), (0.15, 0.4), (0.4, 1.1)]
        labels = ["强负面", "弱负面", "中性", "弱正面", "强正面"]

        for (lo, hi), label in zip(bins, labels):
            count = ((scores > lo) & (scores <= hi)).sum()
            pct = count / len(scores) * 100
            self.logger.info(f"  {label}: {count} 条 ({pct:.1f}%)")


__all__ = ["SentimentAnalyzerV2"]
