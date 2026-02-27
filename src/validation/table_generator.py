"""
描述性统计和表格生成工具 (Descriptive Statistics & Table Generation)

该模块提供生成学术论文所需的各种统计表格。

主要函数:
- generate_table1(): 生成描述性统计表（Table 1）
- calculate_vif(): 计算VIF多重共线性检验
- generate_correlation_table(): 生成相关性矩阵表
- generate_regression_table(): 生成回归结果表

作者: SuZX
"""

import os
import sys
from typing import Any, Dict, List, Optional

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import setup_logger


logger = setup_logger("TableGenerator")


def generate_table1(data: pd.DataFrame, output_path: Optional[str] = None) -> pd.DataFrame:
    """
    生成描述性统计表（Table 1）

    Args:
        data: 合并数据
        output_path: 输出路径（可选，支持.csv, .tex, .xlsx）

    Returns:
        描述性统计DataFrame
    """
    logger.info("=" * 60)
    logger.info("生成描述性统计表 (Table 1)")
    logger.info("=" * 60)

    stats_list = []

    # 按股票分组统计
    for code in data['code'].unique():
        stock_data = data[data['code'] == code]
        name = stock_data['name'].iloc[0] if 'name' in stock_data.columns else str(code)

        # 计算统计量
        stats = {
            'Stock': name,
            'Code': code,
            'N': len(stock_data),
            'Mean Return (%)': stock_data['return_t1'].mean() * 100,
            'Std Return (%)': stock_data['return_t1'].std() * 100,
            'Mean Sentiment': stock_data['sentiment_score'].mean(),
            'Std Sentiment': stock_data['sentiment_score'].std(),
            'Min Sentiment': stock_data['sentiment_score'].min(),
            'Max Sentiment': stock_data['sentiment_score'].max(),
            'News Count': stock_data['news_count'].sum(),
            '% Positive': (stock_data['sentiment_score'] > 0.1).mean() * 100,
            '% Negative': (stock_data['sentiment_score'] < -0.1).mean() * 100,
            '% Neutral': ((stock_data['sentiment_score'] >= -0.1) & (stock_data['sentiment_score'] <= 0.1)).mean() * 100
        }

        stats_list.append(stats)

        # 打印单个股票统计
        logger.info(f"\n{name} ({code}):")
        logger.info(f"  样本量: {stats['N']}")
        logger.info(f"  平均收益率: {stats['Mean Return (%)']:.4f}%")
        logger.info(f"  收益率标准差: {stats['Std Return (%)']:.4f}%")
        logger.info(f"  平均情感: {stats['Mean Sentiment']:+.4f}")
        logger.info(f"  情感标准差: {stats['Std Sentiment']:.4f}")
        logger.info(f"  新闻数量: {int(stats['News Count'])}")

    # 添加整体统计
    overall_stats = {
        'Stock': 'Overall',
        'Code': 'ALL',
        'N': len(data),
        'Mean Return (%)': data['return_t1'].mean() * 100,
        'Std Return (%)': data['return_t1'].std() * 100,
        'Mean Sentiment': data['sentiment_score'].mean(),
        'Std Sentiment': data['sentiment_score'].std(),
        'Min Sentiment': data['sentiment_score'].min(),
        'Max Sentiment': data['sentiment_score'].max(),
        'News Count': data['news_count'].sum(),
        '% Positive': (data['sentiment_score'] > 0.1).mean() * 100,
        '% Negative': (data['sentiment_score'] < -0.1).mean() * 100,
        '% Neutral': ((data['sentiment_score'] >= -0.1) & (data['sentiment_score'] <= 0.1)).mean() * 100
    }
    stats_list.append(overall_stats)

    # 创建DataFrame
    table1 = pd.DataFrame(stats_list)

    # 保存
    if output_path:
        ext = output_path.split('.')[-1]
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        if ext == 'csv':
            table1.to_csv(output_path, index=False, float_format='%.4f')
        elif ext == 'tex':
            table1.to_latex(output_path, index=False, float_format='%.4f')
        elif ext == 'xlsx':
            table1.to_excel(output_path, index=False)
        else:
            table1.to_csv(output_path, index=False, float_format='%.4f')

        logger.info(f"\nTable 1 已保存: {output_path}")

    logger.info("\n" + "="*60)
    logger.info("描述性统计表预览:")
    logger.info("="*60)
    logger.info("\n" + table1.to_string(index=False))

    return table1


def calculate_vif(data: pd.DataFrame, feature_cols: List[str], threshold: float = 10.0) -> pd.DataFrame:
    """
    计算方差膨胀因子（VIF）

    Args:
        data: 数据框
        feature_cols: 特征列表
        threshold: VIF阈值（默认10.0）

    Returns:
        VIF结果DataFrame
    """
    logger.info("=" * 60)
    logger.info("多重共线性检验 (VIF)")
    logger.info("=" * 60)

    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor

        # 准备数据
        X = data[feature_cols].dropna()

        # 计算VIF
        vif_data = pd.DataFrame()
        vif_data['Feature'] = feature_cols
        vif_data['VIF'] = [variance_inflation_factor(X.values, i) for i in range(len(feature_cols))]

        vif_data = vif_data.sort_values('VIF', ascending=False)

        # 打印结果
        logger.info("\nVIF结果:")
        logger.info("-" * 50)
        for _, row in vif_data.iterrows():
            if row['VIF'] > threshold:
                status = "⚠️ 严重多重共线性"
            elif row['VIF'] > 5:
                status = "⚡ 中度多重共线性"
            else:
                status = "✓ 正常"

            logger.info(f"  {row['Feature']:30s}: {row['VIF']:8.2f} {status}")

        logger.info("\n判断标准:")
        logger.info("  VIF < 5:     无多重共线性")
        logger.info("  5 ≤ VIF < 10: 中度多重共线性（可接受）")
        logger.info("  VIF ≥ 10:    严重多重共线性（需处理）")

        # 警告
        high_vif = vif_data[vif_data['VIF'] > threshold]
        if len(high_vif) > 0:
            logger.warning(f"\n⚠️ {len(high_vif)} 个特征存在严重多重共线性 (VIF>{threshold})")
            logger.warning("建议:")
            logger.warning("  1. 删除高VIF特征")
            logger.warning("  2. 使用主成分分析（PCA）降维")
            logger.warning("  3. 使用正则化回归（Ridge/Lasso）")

        return vif_data

    except Exception as e:
        logger.error(f"VIF计算失败: {e}")
        return pd.DataFrame()


def check_feature_collinearity(data: pd.DataFrame, sentiment_features: List[str]) -> Dict:
    """
    检查情感特征的多重共线性

    Args:
        data: 数据框
        sentiment_features: 情感特征列表

    Returns:
        检查结果字典
    """
    logger.info("\n检查情感特征多重共线性...")

    # 计算VIF
    vif_df = calculate_vif(data, sentiment_features, threshold=10.0)

    # 计算相关性矩阵
    corr_matrix = data[sentiment_features].corr()

    # 找出高相关性对
    high_corr_pairs = []
    for i in range(len(sentiment_features)):
        for j in range(i+1, len(sentiment_features)):
            corr = corr_matrix.iloc[i, j]
            if abs(corr) > 0.8:  # 相关系数>0.8认为高相关
                high_corr_pairs.append({
                    'Feature1': sentiment_features[i],
                    'Feature2': sentiment_features[j],
                    'Correlation': corr
                })

    if high_corr_pairs:
        logger.warning(f"\n发现 {len(high_corr_pairs)} 对高相关特征 (|r|>0.8):")
        for pair in high_corr_pairs:
            logger.warning(f"  {pair['Feature1']:20s} <-> {pair['Feature2']:20s}: r={pair['Correlation']:+.3f}")

    return {
        'vif': vif_df,
        'correlation_matrix': corr_matrix,
        'high_corr_pairs': high_corr_pairs
    }


def generate_summary_stats(data: pd.DataFrame) -> pd.DataFrame:
    """
    生成汇总统计（用于论文）

    Args:
        data: 数据框

    Returns:
        汇总统计DataFrame
    """
    summary = pd.DataFrame({
        'Variable': [
            'Return (T+1)',
            'Sentiment Score',
            'News Count',
            'Volatility',
            'Return (T+0)'
        ],
        'Mean': [
            data['return_t1'].mean(),
            data['sentiment_score'].mean(),
            data['news_count'].mean(),
            data['volatility'].mean() if 'volatility' in data.columns else np.nan,
            data['return'].mean() if 'return' in data.columns else np.nan
        ],
        'Std': [
            data['return_t1'].std(),
            data['sentiment_score'].std(),
            data['news_count'].std(),
            data['volatility'].std() if 'volatility' in data.columns else np.nan,
            data['return'].std() if 'return' in data.columns else np.nan
        ],
        'Min': [
            data['return_t1'].min(),
            data['sentiment_score'].min(),
            data['news_count'].min(),
            data['volatility'].min() if 'volatility' in data.columns else np.nan,
            data['return'].min() if 'return' in data.columns else np.nan
        ],
        'Max': [
            data['return_t1'].max(),
            data['sentiment_score'].max(),
            data['news_count'].max(),
            data['volatility'].max() if 'volatility' in data.columns else np.nan,
            data['return'].max() if 'return' in data.columns else np.nan
        ],
        'N': [
            data['return_t1'].notna().sum(),
            data['sentiment_score'].notna().sum(),
            data['news_count'].notna().sum(),
            data['volatility'].notna().sum() if 'volatility' in data.columns else 0,
            data['return'].notna().sum() if 'return' in data.columns else 0
        ]
    })

    return summary


def generate_correlation_table(data: pd.DataFrame, feature_cols: List[str], output_path: Optional[str] = None) -> pd.DataFrame:
    """
    生成相关性矩阵表（Table 2）

    Args:
        data: 数据框
        feature_cols: 特征列表
        output_path: 输出路径（可选）

    Returns:
        相关性矩阵DataFrame
    """
    logger.info("=" * 60)
    logger.info("生成相关性矩阵表 (Table 2)")
    logger.info("=" * 60)

    # 计算相关性矩阵
    corr_matrix = data[feature_cols].corr()

    # 格式化输出（保留3位小数）
    corr_table = corr_matrix.round(3)

    # 打印
    logger.info("\n相关性矩阵:")
    logger.info("\n" + corr_table.to_string())

    # 保存
    if output_path:
        ext = output_path.split('.')[-1]
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        if ext == 'csv':
            corr_table.to_csv(output_path, float_format='%.3f')
        elif ext == 'tex':
            corr_table.to_latex(output_path, float_format='%.3f')
        elif ext == 'xlsx':
            corr_table.to_excel(output_path)
        else:
            corr_table.to_csv(output_path, float_format='%.3f')

        logger.info(f"\n相关性矩阵表已保存: {output_path}")

    return corr_table


def generate_regression_table(
    results_dict: Dict[str, Any],
    output_path: Optional[str] = None
) -> pd.DataFrame:
    """
    生成回归结果表（Table 3）

    Args:
        results_dict: 回归结果字典，格式:
            {
                "Model 1": {
                    "coefficients": {"sentiment": 0.123, "volatility": -0.045},
                    "std_errors": {"sentiment": 0.023, "volatility": 0.015},
                    "t_stats": {"sentiment": 5.35, "volatility": -3.00},
                    "p_values": {"sentiment": 0.000, "volatility": 0.003},
                    "r_squared": 0.156,
                    "adj_r_squared": 0.153,
                    "n": 1000
                },
                ...
            }
        output_path: 输出路径

    Returns:
        回归结果DataFrame
    """
    logger.info("=" * 60)
    logger.info("生成回归结果表 (Table 3)")
    logger.info("=" * 60)

    rows = []

    for model_name, results in results_dict.items():
        # 提取系数
        for var_name, coef in results.get("coefficients", {}).items():
            se = results.get("std_errors", {}).get(var_name, np.nan)
            t_stat = results.get("t_stats", {}).get(var_name, np.nan)
            p_val = results.get("p_values", {}).get(var_name, np.nan)

            # 格式化显著性星号
            stars = ""
            if p_val < 0.01:
                stars = "***"
            elif p_val < 0.05:
                stars = "**"
            elif p_val < 0.1:
                stars = "*"

            rows.append({
                "Model": model_name,
                "Variable": var_name,
                "Coefficient": f"{coef:.4f}{stars}",
                "Std. Error": f"({se:.4f})",
                "t-statistic": f"{t_stat:.3f}",
                "p-value": f"{p_val:.4f}"
            })

        # 添加模型统计量
        rows.append({
            "Model": model_name,
            "Variable": "R²",
            "Coefficient": f"{results.get('r_squared', np.nan):.4f}",
            "Std. Error": "",
            "t-statistic": "",
            "p-value": ""
        })
        rows.append({
            "Model": model_name,
            "Variable": "Adj. R²",
            "Coefficient": f"{results.get('adj_r_squared', np.nan):.4f}",
            "Std. Error": "",
            "t-statistic": "",
            "p-value": ""
        })
        rows.append({
            "Model": model_name,
            "Variable": "N",
            "Coefficient": f"{results.get('n', 0)}",
            "Std. Error": "",
            "t-statistic": "",
            "p-value": ""
        })

    reg_table = pd.DataFrame(rows)

    # 打印
    logger.info("\n回归结果表:")
    logger.info("\n" + reg_table.to_string(index=False))
    logger.info("\n注: *** p<0.01, ** p<0.05, * p<0.1")

    # 保存
    if output_path:
        ext = output_path.split('.')[-1]
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        if ext == 'csv':
            reg_table.to_csv(output_path, index=False)
        elif ext == 'tex':
            reg_table.to_latex(output_path, index=False)
        elif ext == 'xlsx':
            reg_table.to_excel(output_path, index=False)
        else:
            reg_table.to_csv(output_path, index=False)

        logger.info(f"\n回归结果表已保存: {output_path}")

    return reg_table


def generate_robustness_table(
    analysis_results: Dict[str, Any],
    output_path: Optional[str] = None
) -> pd.DataFrame:
    """
    生成稳健性检验汇总表（Table 4）

    Args:
        analysis_results: 分析结果字典，包含各种检验结果
        output_path: 输出路径

    Returns:
        稳健性检验汇总DataFrame
    """
    logger.info("=" * 60)
    logger.info("生成稳健性检验汇总表 (Table 4)")
    logger.info("=" * 60)

    rows = []

    # 1. 基础相关性检验
    if "correlation" in analysis_results:
        corr_res = analysis_results["correlation"]
        rows.append({
            "Test": "Pearson Correlation",
            "Statistic": f"{corr_res.get('overall_correlation', np.nan):.4f}",
            "p-value": f"{corr_res.get('overall_p_value', np.nan):.4f}",
            "Significant": "Yes" if corr_res.get('is_significant', False) else "No",
            "N": corr_res.get('sample_size', 0)
        })

    # 2. Granger因果检验
    if "granger" in analysis_results:
        granger_res = analysis_results["granger"]

        # 前向检验
        forward_results = granger_res.get("forward_results", {})
        # 检查是否为非空字典或DataFrame
        has_forward = (isinstance(forward_results, dict) and len(forward_results) > 0) or \
                      (isinstance(forward_results, pd.DataFrame) and not forward_results.empty)

        if has_forward and isinstance(forward_results, dict):
            # 统计显著的检验数量
            sig_count = 0
            total_tests = 0
            f_stats = []
            p_values = []

            for stock_name, results in forward_results.items():
                for lag, lag_results in results.items():
                    if isinstance(lag_results, dict) and 'f_statistic' in lag_results:
                        total_tests += 1
                        f_stats.append(lag_results['f_statistic'])
                        p_values.append(lag_results['p_value'])
                        if lag_results['p_value'] < 0.1:  # 10%显著性水平
                            sig_count += 1

            mean_f = np.nanmean(f_stats) if f_stats else np.nan
            mean_p = np.nanmean(p_values) if p_values else np.nan

            rows.append({
                "Test": "Granger Causality (Forward)",
                "Statistic": f"F={mean_f:.2f}" if not np.isnan(mean_f) else "F=nan",
                "p-value": f"{mean_p:.4f}" if not np.isnan(mean_p) else "nan",
                "Significant": f"{sig_count}/{total_tests}" if total_tests > 0 else "0/0",
                "N": total_tests
            })
        else:
            rows.append({
                "Test": "Granger Causality (Forward)",
                "Statistic": "F=nan",
                "p-value": "nan",
                "Significant": "0/0",
                "N": 0
            })

        # 反向检验
        reverse_results = granger_res.get("reverse_results", {})
        has_reverse = (isinstance(reverse_results, dict) and len(reverse_results) > 0) or \
                      (isinstance(reverse_results, pd.DataFrame) and not reverse_results.empty)

        if has_reverse and isinstance(reverse_results, dict):
            sig_count = 0
            total_tests = 0
            f_stats = []
            p_values = []

            for stock_name, results in reverse_results.items():
                for lag, lag_results in results.items():
                    if isinstance(lag_results, dict) and 'f_statistic' in lag_results:
                        total_tests += 1
                        f_stats.append(lag_results['f_statistic'])
                        p_values.append(lag_results['p_value'])
                        if lag_results['p_value'] < 0.1:
                            sig_count += 1

            mean_f = np.nanmean(f_stats) if f_stats else np.nan
            mean_p = np.nanmean(p_values) if p_values else np.nan

            rows.append({
                "Test": "Granger Causality (Reverse)",
                "Statistic": f"F={mean_f:.2f}" if not np.isnan(mean_f) else "F=nan",
                "p-value": f"{mean_p:.4f}" if not np.isnan(mean_p) else "nan",
                "Significant": f"{sig_count}/{total_tests}" if total_tests > 0 else "0/0",
                "N": total_tests
            })
        else:
            rows.append({
                "Test": "Granger Causality (Reverse)",
                "Statistic": "F=nan",
                "p-value": "nan",
                "Significant": "0/0",
                "N": 0
            })

    # 3. 分位数回归
    if "quantile" in analysis_results:
        quant_res = analysis_results["quantile"]
        asymmetry = quant_res.get("asymmetry", {})
        asymmetry_ratio = asymmetry.get('asymmetry_ratio', np.nan)
        rows.append({
            "Test": "Quantile Regression",
            "Statistic": f"Asymmetry={asymmetry_ratio:.3f}" if not np.isnan(asymmetry_ratio) else "Asymmetry=nan",
            "p-value": "-",
            "Significant": "Yes" if asymmetry.get('is_asymmetric', False) else "No",
            "N": "-"
        })

    # 4. Bootstrap检验
    if "bootstrap" in analysis_results:
        boot_res = analysis_results["bootstrap"]
        ci_lower = boot_res.get('ci_lower', np.nan)
        ci_upper = boot_res.get('ci_upper', np.nan)
        ci_contains_zero = boot_res.get('ci_contains_zero', True)
        n_bootstrap = boot_res.get('n_bootstrap', 0)

        rows.append({
            "Test": "Bootstrap Test",
            "Statistic": f"[{ci_lower:.4f}, {ci_upper:.4f}]" if not np.isnan(ci_lower) else "nan",
            "p-value": "nan",
            "Significant": "No" if ci_contains_zero else "Yes",
            "N": n_bootstrap
        })

    # 5. 滚动窗口分析
    if "rolling" in analysis_results:
        roll_res = analysis_results["rolling"]
        stock_stats = roll_res.get("stock_stats", {})

        # 检查是否为非空字典
        if isinstance(stock_stats, dict) and len(stock_stats) > 0:
            mean_corrs = []
            positive_ratios = []
            total_windows = 0

            for code, stats in stock_stats.items():
                if 'mean' in stats and not np.isnan(stats['mean']):
                    mean_corrs.append(stats['mean'])
                if 'positive_ratio' in stats:
                    positive_ratios.append(stats['positive_ratio'])
                if 'n_windows' in stats:
                    total_windows = max(total_windows, stats['n_windows'])

            mean_r = np.nanmean(mean_corrs) if mean_corrs else np.nan
            avg_positive_ratio = np.nanmean(positive_ratios) if positive_ratios else np.nan
            n_sig = sum(1 for r in positive_ratios if r > 60)  # 超过60%认为显著

            rows.append({
                "Test": "Rolling Window",
                "Statistic": f"Mean r={mean_r:.3f}" if not np.isnan(mean_r) else "Mean r=nan",
                "p-value": "-",
                "Significant": f"{n_sig}/{len(stock_stats)}" if stock_stats else "0/0",
                "N": total_windows
            })
        else:
            rows.append({
                "Test": "Rolling Window",
                "Statistic": "Mean r=nan",
                "p-value": "-",
                "Significant": "0/0",
                "N": 0
            })

    robustness_table = pd.DataFrame(rows)

    # 打印
    logger.info("\n稳健性检验汇总表:")
    logger.info("\n" + robustness_table.to_string(index=False))

    # 保存
    if output_path:
        ext = output_path.split('.')[-1]
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        if ext == 'csv':
            robustness_table.to_csv(output_path, index=False)
        elif ext == 'tex':
            robustness_table.to_latex(output_path, index=False)
        elif ext == 'xlsx':
            robustness_table.to_excel(output_path, index=False)
        else:
            robustness_table.to_csv(output_path, index=False)

        logger.info(f"\n稳健性检验汇总表已保存: {output_path}")

    return robustness_table


def generate_heterogeneity_table(
    heterogeneity_results: Dict[str, Any],
    output_path: Optional[str] = None
) -> pd.DataFrame:
    """
    生成异质性分析表（Table 5）

    Args:
        heterogeneity_results: 异质性分析结果
        output_path: 输出路径

    Returns:
        异质性分析表DataFrame
    """
    logger.info("=" * 60)
    logger.info("生成异质性分析表 (Table 5)")
    logger.info("=" * 60)

    rows = []

    # 1. 行业异质性
    if 'industry' in heterogeneity_results:
        industry_res = heterogeneity_results['industry']['regression_results']
        for _, row in industry_res.iterrows():
            sig_marker = "***" if row['p_value'] < 0.01 else \
                        "**" if row['p_value'] < 0.05 else \
                        "*" if row['p_value'] < 0.1 else ""

            rows.append({
                "Dimension": "Industry",
                "Group": row['group'],
                "Coefficient": f"{row['coefficient']:.6f}{sig_marker}",
                "Std. Error": f"({row['std_error']:.6f})",
                "t-statistic": f"{row['t_statistic']:.3f}",
                "p-value": f"{row['p_value']:.4f}",
                "N": row['n']
            })

    # 2. 市场状态异质性
    if 'market_regime' in heterogeneity_results:
        regime_res = heterogeneity_results['market_regime']['regression_results']
        for _, row in regime_res.iterrows():
            sig_marker = "***" if row['p_value'] < 0.01 else \
                        "**" if row['p_value'] < 0.05 else \
                        "*" if row['p_value'] < 0.1 else ""

            rows.append({
                "Dimension": "Market Regime",
                "Group": row['group'],
                "Coefficient": f"{row['coefficient']:.6f}{sig_marker}",
                "Std. Error": f"({row['std_error']:.6f})",
                "t-statistic": f"{row['t_statistic']:.3f}",
                "p-value": f"{row['p_value']:.4f}",
                "N": row['n']
            })

    # 3. 情感强度异质性
    if 'sentiment_strength' in heterogeneity_results:
        strength_res = heterogeneity_results['sentiment_strength']['regression_results']
        for _, row in strength_res.iterrows():
            sig_marker = "***" if row['p_value'] < 0.01 else \
                        "**" if row['p_value'] < 0.05 else \
                        "*" if row['p_value'] < 0.1 else ""

            rows.append({
                "Dimension": "Sentiment Strength",
                "Group": row['group'],
                "Coefficient": f"{row['coefficient']:.6f}{sig_marker}",
                "Std. Error": f"({row['std_error']:.6f})",
                "t-statistic": f"{row['t_statistic']:.3f}",
                "p-value": f"{row['p_value']:.4f}",
                "N": row['n']
            })

    heterogeneity_table = pd.DataFrame(rows)

    # 打印
    logger.info("\n异质性分析表:")
    logger.info("\n" + heterogeneity_table.to_string(index=False))
    logger.info("\n注: *** p<0.01, ** p<0.05, * p<0.1")

    # 保存
    if output_path:
        ext = output_path.split('.')[-1]
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        if ext == 'csv':
            heterogeneity_table.to_csv(output_path, index=False)
        elif ext == 'tex':
            heterogeneity_table.to_latex(output_path, index=False)
        elif ext == 'xlsx':
            heterogeneity_table.to_excel(output_path, index=False)
        else:
            heterogeneity_table.to_csv(output_path, index=False)

        logger.info(f"\n异质性分析表已保存: {output_path}")

    return heterogeneity_table


def generate_extended_robustness_table(
    robustness_results: Dict[str, Any],
    output_path: Optional[str] = None
) -> pd.DataFrame:
    """
    生成扩展稳健性检验表（Table 6）

    Args:
        robustness_results: 扩展稳健性检验结果
        output_path: 输出路径

    Returns:
        扩展稳健性检验表DataFrame
    """
    logger.info("=" * 60)
    logger.info("生成扩展稳健性检验表 (Table 6)")
    logger.info("=" * 60)

    rows = []

    # 1. 替代被解释变量
    if 'alternative_targets' in robustness_results:
        target_res = robustness_results['alternative_targets']['results']
        for _, row in target_res.iterrows():
            sig_marker = "***" if row['p_value'] < 0.01 else \
                        "**" if row['p_value'] < 0.05 else \
                        "*" if row['p_value'] < 0.1 else ""

            rows.append({
                "Test Type": "Alternative Target",
                "Test Name": row['test_name'],
                "Correlation": f"{row['correlation']:.4f}{sig_marker}",
                "p-value": f"{row['p_value']:.4f}",
                "Significant": "Yes" if row['significant'] else "No",
                "N": row['n']
            })

    # 2. 替代情感指标
    if 'alternative_sentiments' in robustness_results:
        sentiment_res = robustness_results['alternative_sentiments']['results']
        for _, row in sentiment_res.iterrows():
            sig_marker = "***" if row['p_value'] < 0.01 else \
                        "**" if row['p_value'] < 0.05 else \
                        "*" if row['p_value'] < 0.1 else ""

            rows.append({
                "Test Type": "Alternative Sentiment",
                "Test Name": row['test_name'],
                "Correlation": f"{row['correlation']:.4f}{sig_marker}",
                "p-value": f"{row['p_value']:.4f}",
                "Significant": "Yes" if row['significant'] else "No",
                "N": row['n']
            })

    extended_rob_table = pd.DataFrame(rows)

    # 打印
    logger.info("\n扩展稳健性检验表:")
    logger.info("\n" + extended_rob_table.to_string(index=False))
    logger.info("\n注: *** p<0.01, ** p<0.05, * p<0.1")

    # 添加整体一致性信息
    overall_consistency = robustness_results.get('overall_consistency', 0)
    logger.info(f"\n整体显著性一致性: {overall_consistency*100:.1f}%")

    # 保存
    if output_path:
        ext = output_path.split('.')[-1]
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        if ext == 'csv':
            extended_rob_table.to_csv(output_path, index=False)
        elif ext == 'tex':
            extended_rob_table.to_latex(output_path, index=False)
        elif ext == 'xlsx':
            extended_rob_table.to_excel(output_path, index=False)
        else:
            extended_rob_table.to_csv(output_path, index=False)

        logger.info(f"\n扩展稳健性检验表已保存: {output_path}")

    return extended_rob_table


__all__ = [
    "generate_table1",
    "calculate_vif",
    "check_feature_collinearity",
    "generate_summary_stats",
    "generate_correlation_table",
    "generate_regression_table",
    "generate_robustness_table",
    "generate_heterogeneity_table",
    "generate_extended_robustness_table"
]
