"""
多重检验校正模块 (Multiple Testing Correction)

该模块提供多重假设检验的校正方法。

主要方法:
- Bonferroni校正（保守）
- FDR校正（Benjamini-Hochberg，推荐）
- Holm-Bonferroni校正

作者: SuZX
"""

import os
import sys
from typing import Dict, List, Tuple, Optional

import pandas as pd
import numpy as np
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import setup_logger


class MultipleTestingCorrector:
    """
    多重检验校正器

    当进行多次假设检验时，需要校正显著性水平以控制家族错误率（FWER）
    或错误发现率（FDR）。

    Methods:
        collect_pvalues(): 从分析结果中收集所有p值
        correct(): 执行多重检验校正
        report(): 生成校正报告

    Example:
        >>> corrector = MultipleTestingCorrector()
        >>> corrector.collect_pvalues(correlation_results, granger_results, ...)
        >>> corrected = corrector.correct(method='fdr_bh')
        >>> corrector.report()
    """

    def __init__(self, alpha: float = 0.05):
        """
        初始化多重检验校正器

        Args:
            alpha: 显著性水平（默认0.05）
        """
        self.alpha = alpha
        self.logger = setup_logger("MultipleTestingCorrector")
        self.pvalue_records: List[Dict] = []
        self.corrected_results: Optional[pd.DataFrame] = None

    def add_pvalue(
        self,
        test_name: str,
        p_value: float,
        statistic: float = None,
        description: str = ""
    ) -> None:
        """
        添加一个p值记录

        Args:
            test_name: 检验名称（如"NVDA_correlation"）
            p_value: p值
            statistic: 检验统计量（可选）
            description: 描述（可选）
        """
        self.pvalue_records.append({
            'test_name': test_name,
            'p_value': p_value,
            'statistic': statistic,
            'description': description
        })

    def collect_from_dict(self, results: Dict, prefix: str = "") -> None:
        """
        从结果字典中批量收集p值

        Args:
            results: 分析结果字典
            prefix: 前缀（用于标识测试来源）
        """
        # 递归搜索p值
        for key, value in results.items():
            if isinstance(value, dict):
                self.collect_from_dict(value, prefix=f"{prefix}_{key}" if prefix else key)
            elif isinstance(key, str) and ('p_value' in key.lower() or 'pvalue' in key.lower()):
                if isinstance(value, (int, float)) and not np.isnan(value):
                    # 尝试获取对应的统计量
                    stat_key = key.replace('p_value', 'statistic').replace('pvalue', 'statistic')
                    stat = results.get(stat_key, None)

                    test_name = f"{prefix}_{key}" if prefix else key
                    self.add_pvalue(test_name, value, stat, prefix)

    def collect_from_dataframe(self, df: pd.DataFrame, name_col: str, p_col: str) -> None:
        """
        从DataFrame中收集p值

        Args:
            df: 数据框
            name_col: 名称列
            p_col: p值列
        """
        for _, row in df.iterrows():
            self.add_pvalue(
                test_name=str(row[name_col]),
                p_value=float(row[p_col]),
                description=f"From DataFrame"
            )

    def correct(self, method: str = 'fdr_bh') -> pd.DataFrame:
        """
        执行多重检验校正

        Args:
            method: 校正方法
                - 'bonferroni': Bonferroni校正（最保守）
                - 'holm': Holm-Bonferroni校正（较保守）
                - 'fdr_bh': Benjamini-Hochberg FDR校正（推荐，平衡power和控制率）
                - 'fdr_by': Benjamini-Yekutieli FDR校正（更保守的FDR）

        Returns:
            校正后的结果DataFrame
        """
        if not self.pvalue_records:
            self.logger.warning("没有p值可以校正")
            return pd.DataFrame()

        # 提取p值
        df = pd.DataFrame(self.pvalue_records)
        p_values = df['p_value'].values

        # 执行校正
        rejected, p_adjusted, alpha_sidak, alpha_bonf = multipletests(
            p_values,
            alpha=self.alpha,
            method=method
        )

        # 整理结果
        df['p_adjusted'] = p_adjusted
        df['rejected'] = rejected
        df['significant_original'] = df['p_value'] < self.alpha
        df['significant_adjusted'] = rejected

        # 计算星号标记
        def get_stars(p):
            if p < 0.01:
                return '***'
            elif p < 0.05:
                return '**'
            elif p < 0.1:
                return '*'
            else:
                return ''

        df['stars_original'] = df['p_value'].apply(get_stars)
        df['stars_adjusted'] = df['p_adjusted'].apply(get_stars)

        self.corrected_results = df

        # 报告校正结果
        self.logger.info("=" * 60)
        self.logger.info(f"多重检验校正 (方法: {method})")
        self.logger.info("=" * 60)
        self.logger.info(f"总检验次数: {len(p_values)}")
        self.logger.info(f"原始显著数: {(df['p_value'] < self.alpha).sum()} ({(df['p_value'] < self.alpha).mean()*100:.1f}%)")
        self.logger.info(f"校正后显著: {rejected.sum()} ({rejected.mean()*100:.1f}%)")
        self.logger.info(f"假阳性风险降低: {(df['p_value'] < self.alpha).sum() - rejected.sum()} 个检验")

        # 显示变化最大的检验
        df['p_change'] = df['p_adjusted'] - df['p_value']
        df_sorted = df.sort_values('p_change', ascending=False)

        self.logger.info("\n显著性变化最大的检验:")
        self.logger.info("-" * 80)
        for _, row in df_sorted.head(5).iterrows():
            change_mark = "❌ 失去显著性" if row['significant_original'] and not row['significant_adjusted'] else ""
            self.logger.info(
                f"  {row['test_name'][:40]:40s} "
                f"p={row['p_value']:.4f} → {row['p_adjusted']:.4f} {change_mark}"
            )

        return df

    def report(self, output_file: Optional[str] = None) -> str:
        """
        生成校正报告

        Args:
            output_file: 输出文件路径（可选）

        Returns:
            Markdown格式的报告
        """
        if self.corrected_results is None:
            return "请先运行correct()方法"

        df = self.corrected_results

        # 生成Markdown报告
        report = []
        report.append("# 多重检验校正报告\n")
        report.append("## 摘要\n")
        report.append(f"- **总检验次数**: {len(df)}\n")
        report.append(f"- **原始显著检验**: {(df['significant_original']).sum()} ({(df['significant_original']).mean()*100:.1f}%)\n")
        report.append(f"- **校正后显著检验**: {(df['significant_adjusted']).sum()} ({(df['significant_adjusted']).mean()*100:.1f}%)\n")
        report.append(f"- **显著性水平**: α={self.alpha}\n")

        # 分类统计
        report.append("\n## 显著性变化\n")
        keep_sig = ((df['significant_original']) & (df['significant_adjusted'])).sum()
        lose_sig = ((df['significant_original']) & (~df['significant_adjusted'])).sum()
        gain_sig = ((~df['significant_original']) & (df['significant_adjusted'])).sum()

        report.append(f"- ✅ **保持显著**: {keep_sig} 个检验\n")
        report.append(f"- ❌ **失去显著**: {lose_sig} 个检验\n")
        report.append(f"- ➕ **获得显著**: {gain_sig} 个检验\n")

        # 详细结果表
        report.append("\n## 详细结果\n")
        report.append("| 检验名称 | 原始p值 | 校正p值 | 原始显著 | 校正显著 |\n")
        report.append("|----------|---------|---------|----------|----------|\n")

        for _, row in df.iterrows():
            report.append(
                f"| {row['test_name'][:40]} "
                f"| {row['p_value']:.4f}{row['stars_original']:3s} "
                f"| {row['p_adjusted']:.4f}{row['stars_adjusted']:3s} "
                f"| {'✓' if row['significant_original'] else '✗'} "
                f"| {'✓' if row['significant_adjusted'] else '✗'} |\n"
            )

        report_text = "".join(report)

        # 保存文件
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(report_text)
            self.logger.info(f"报告已保存: {output_file}")

        return report_text

    def get_adjusted_pvalue(self, test_name: str) -> Optional[float]:
        """
        获取特定检验的校正后p值

        Args:
            test_name: 检验名称

        Returns:
            校正后的p值，如果未找到返回None
        """
        if self.corrected_results is None:
            return None

        matched = self.corrected_results[self.corrected_results['test_name'] == test_name]
        if len(matched) > 0:
            return float(matched.iloc[0]['p_adjusted'])
        return None


# 便捷函数
def quick_correct(p_values: List[float], method: str = 'fdr_bh', alpha: float = 0.05) -> Tuple:
    """
    快速校正p值

    Args:
        p_values: p值列表
        method: 校正方法
        alpha: 显著性水平

    Returns:
        (rejected, p_adjusted, corrector)
    """
    rejected, p_adjusted, _, _ = multipletests(p_values, alpha=alpha, method=method)
    return rejected, p_adjusted


__all__ = ["MultipleTestingCorrector", "quick_correct"]
