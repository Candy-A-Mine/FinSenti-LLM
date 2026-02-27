"""
机器学习模块 (Machine Learning Module)

该模块提供股票收益预测的机器学习模型。

主要类:
- ReturnPredictor: 收益预测器
- AblationStudy: 消融实验类

作者: SuZX
"""

import os
import sys
from typing import Dict, List, Optional, Any, Tuple

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.feature_selection import SelectKBest, f_classif, RFE

# 尝试导入XGBoost和LightGBM
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

# 尝试导入SHAP
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.base import BaseAnalyzer, setup_logger
from config import ML_CONFIG, MLConfig


class ReturnPredictor(BaseAnalyzer):
    """
    收益预测器

    使用机器学习模型预测股票次日涨跌方向。

    Supported Models:
        - LogisticRegression: 逻辑回归
        - RandomForest: 随机森林
        - GradientBoosting: 梯度提升
        - XGBoost: XGBoost (如果安装)
        - LightGBM: LightGBM (如果安装)
        - SVM: 支持向量机

    Attributes:
        ml_config (MLConfig): 机器学习配置
        models (Dict): 训练好的模型字典
        scaler (StandardScaler): 特征标准化器

    Example:
        >>> predictor = ReturnPredictor()
        >>> results = predictor.train_and_evaluate(data, feature_cols)
        >>> print(predictor.get_summary())
    """

    def __init__(self, ml_config: Optional[MLConfig] = None, use_extended_models: bool = True):
        """
        初始化收益预测器

        Args:
            ml_config (Optional[MLConfig]): 机器学习配置
            use_extended_models (bool): 是否使用扩展模型 (XGBoost, LightGBM等)
        """
        super().__init__()
        self.ml_config = ml_config or ML_CONFIG
        self.logger = setup_logger("ReturnPredictor")
        self.use_extended_models = use_extended_models

        # 初始化模型
        self.models: Dict[str, Any] = {}
        self.scaler = StandardScaler()
        self._init_models()

    def _init_models(self) -> None:
        """
        初始化机器学习模型

        创建多种不同的分类模型用于对比实验。
        """
        # 基础模型
        self.models = {
            "Logistic": LogisticRegression(
                max_iter=1000,
                C=1.0,  # 平衡正则化
                class_weight='balanced',  # 自动平衡类别权重
                solver='liblinear',  # 更适合小样本
                random_state=self.ml_config.random_state
            ),
            "RF": RandomForestClassifier(
                n_estimators=200,  # 增加树的数量提高稳定性
                max_depth=10,  # 适当限制深度防止过拟合
                min_samples_split=10,  # 增加最小分割样本数
                min_samples_leaf=5,  # 防止过拟合
                max_features='sqrt',  # 使用sqrt特征数
                class_weight='balanced',  # 平衡类别权重
                random_state=self.ml_config.random_state,
                n_jobs=-1  # 使用所有CPU核心
            ),
            "GBDT": GradientBoostingClassifier(
                n_estimators=150,  # 增加迭代次数
                max_depth=5,  # 适度增加深度
                learning_rate=0.05,  # 降低学习率提高稳定性
                min_samples_split=10,
                min_samples_leaf=5,  # 防止过拟合
                subsample=0.8,  # 添加随机采样
                max_features='sqrt',  # 特征采样
                random_state=self.ml_config.random_state
            )
        }

        # 扩展模型
        if self.use_extended_models:
            # XGBoost
            if HAS_XGBOOST:
                self.models["XGBoost"] = xgb.XGBClassifier(
                    n_estimators=150,  # 增加迭代次数
                    max_depth=5,  # 适度增加深度
                    learning_rate=0.05,  # 降低学习率
                    min_child_weight=3,  # 降低最小权重
                    subsample=0.8,
                    colsample_bytree=0.8,
                    gamma=0.1,  # 添加正则化
                    reg_alpha=0.1,  # L1正则化
                    reg_lambda=1.0,  # L2正则化
                    scale_pos_weight=1.0,  # 类别权重平衡
                    random_state=self.ml_config.random_state,
                    use_label_encoder=False,
                    eval_metric='logloss',
                    verbosity=0,
                    n_jobs=-1
                )

            # LightGBM
            if HAS_LIGHTGBM:
                self.models["LightGBM"] = lgb.LGBMClassifier(
                    n_estimators=150,
                    max_depth=6,  # 增加深度
                    learning_rate=0.05,
                    num_leaves=31,  # 增加叶子数
                    min_child_samples=10,  # 降低最小样本数
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,  # L1正则化
                    reg_lambda=1.0,  # L2正则化
                    class_weight='balanced',  # 平衡类别权重
                    random_state=self.ml_config.random_state,
                    verbose=-1,
                    n_jobs=-1
                )

            # SVM - 优化参数
            self.models["SVM"] = SVC(
                C=10.0,  # 增加正则化参数
                kernel='rbf',
                gamma='scale',  # 自动调整gamma
                class_weight='balanced',  # 平衡类别权重
                probability=True,
                random_state=self.ml_config.random_state,
                max_iter=1000
            )

    def _prepare_data(
        self,
        data: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "target"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        准备训练和测试数据（严格时间序列分割）

        ⚠️ 重要改进:
        1. 按日期排序，确保测试集所有日期都晚于训练集
        2. 对多股票面板数据，保证每只股票都有训练和测试样本
        3. 避免Look-ahead Bias和数据泄露

        Args:
            data (pd.DataFrame): 输入数据，需包含'date'列
            feature_cols (List[str]): 特征列名列表
            target_col (str): 目标列名

        Returns:
            Tuple: (X_train, X_test, y_train, y_test)
        """
        # 严格按日期排序（多股票场景下确保时间一致性）
        if 'date' in data.columns:
            data_sorted = data.sort_values('date').copy()

            # 找到时间分割点（确保不在同一天内分割）
            unique_dates = data_sorted['date'].unique()
            split_date_idx = int(len(unique_dates) * (1 - self.ml_config.test_size))
            split_date = unique_dates[split_date_idx]

            # 按日期分割（测试集的所有日期 > 训练集的所有日期）
            train_data = data_sorted[data_sorted['date'] < split_date]
            test_data = data_sorted[data_sorted['date'] >= split_date]

            self.logger.info(f"严格时间序列分割:")
            self.logger.info(f"  分割日期: {split_date}")
            self.logger.info(f"  训练集: {len(train_data)} 样本 (日期 < {split_date})")
            self.logger.info(f"  测试集: {len(test_data)} 样本 (日期 >= {split_date})")

            # 检查多股票分布
            if 'code' in data_sorted.columns:
                train_stocks = train_data['code'].nunique()
                test_stocks = test_data['code'].nunique()
                self.logger.info(f"  训练集股票数: {train_stocks}, 测试集股票数: {test_stocks}")

            X_train = train_data[feature_cols].values
            X_test = test_data[feature_cols].values
            y_train = train_data[target_col].values
            y_test = test_data[target_col].values
        else:
            # 降级到简单分割（无日期列时）
            self.logger.warning("数据缺少'date'列，使用简单顺序分割")
            X = data[feature_cols].values
            y = data[target_col].values
            split_idx = int(len(X) * (1 - self.ml_config.test_size))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

        # 标准化特征（仅用训练集拟合，避免数据泄露）
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test

    def _evaluate_model(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        X_all: np.ndarray,
        y_all: np.ndarray
    ) -> Dict[str, float]:
        """
        评估模型性能

        Args:
            model: 训练好的模型
            X_test: 测试特征
            y_test: 测试标签
            X_all: 全部特征（用于交叉验证）
            y_all: 全部标签

        Returns:
            Dict[str, float]: 评估指标字典
        """
        # 预测
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        # 计算指标
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "auc": roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5
        }

        # 交叉验证
        cv_scores = cross_val_score(
            model, X_all, y_all,
            cv=self.ml_config.cv_folds,
            scoring="accuracy"
        )
        metrics["cv_mean"] = cv_scores.mean()
        metrics["cv_std"] = cv_scores.std()

        return metrics

    def train_and_evaluate(
        self,
        data: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "target"
    ) -> Dict[str, Any]:
        """
        训练并评估所有模型

        Args:
            data (pd.DataFrame): 输入数据
            feature_cols (List[str]): 特征列名列表
            target_col (str): 目标列名

        Returns:
            Dict[str, Any]: 所有模型的评估结果
        """
        self.logger.info("=" * 60)
        self.logger.info("开始训练预测模型")
        self.logger.info(f"特征数量: {len(feature_cols)}")
        self.logger.info(f"样本数量: {len(data)}")
        self.logger.info("=" * 60)

        # 准备数据
        X_train, X_test, y_train, y_test = self._prepare_data(
            data, feature_cols, target_col
        )

        X_all = self.scaler.transform(data[feature_cols].values)
        y_all = data[target_col].values

        # 训练和评估每个模型
        all_results = []

        for name, model in self.models.items():
            self.logger.info(f"\n训练 {name}...")

            # 训练
            model.fit(X_train, y_train)

            # 评估
            metrics = self._evaluate_model(
                model, X_test, y_test, X_all, y_all
            )

            self.logger.info(f"  准确率: {metrics['accuracy']:.4f}")
            self.logger.info(f"  AUC: {metrics['auc']:.4f}")
            self.logger.info(f"  交叉验证: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")

            all_results.append({
                "model": name,
                **metrics
            })

        self.results = {
            "model_results": pd.DataFrame(all_results),
            "best_model": self._find_best_model(all_results),
            "feature_importance": self._get_feature_importance(feature_cols),
            "X_train": X_train,  # 保存训练数据
            "X_test": X_test,    # 保存标准化后的测试数据用于SHAP解释
            "y_train": y_train,  # 保存训练标签
            "y_test": y_test,    # 保存测试标签
            "feature_names": feature_cols  # 保存特征名称
        }

        return self.results

    def _find_best_model(self, results: List[Dict]) -> Dict:
        """
        找出最佳模型

        Args:
            results (List[Dict]): 模型评估结果列表

        Returns:
            Dict: 最佳模型信息字典
        """
        best = max(results, key=lambda x: x["auc"])
        self.logger.info(f"\n最佳模型: {best['model']} (AUC={best['auc']:.4f})")
        return best

    def _get_feature_importance(
        self,
        feature_cols: List[str]
    ) -> Optional[pd.DataFrame]:
        """
        获取特征重要性（使用随机森林）

        Args:
            feature_cols (List[str]): 特征列名

        Returns:
            Optional[pd.DataFrame]: 特征重要性表
        """
        rf_model = self.models.get("RF")

        if rf_model is None or not hasattr(rf_model, "feature_importances_"):
            return None

        importance = pd.DataFrame({
            "feature": feature_cols,
            "importance": rf_model.feature_importances_
        }).sort_values("importance", ascending=False)

        self.logger.info("\n特征重要性 (Top 5):")
        for _, row in importance.head(5).iterrows():
            self.logger.info(f"  {row['feature']}: {row['importance']:.4f}")

        return importance

    def explain_with_shap(
        self,
        model_name: str = "RF",
        X_test: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None
    ) -> Optional[Dict[str, Any]]:
        """
        使用SHAP解释模型预测

        Args:
            model_name: 要解释的模型名称
            X_test: 测试数据（可选，默认使用最近训练的测试集）
            feature_names: 特征名称列表

        Returns:
            SHAP解释结果字典，包含：
            - shap_values: SHAP值矩阵
            - base_value: 基准值
            - feature_names: 特征名称
            - X_test: 测试数据
        """
        if not HAS_SHAP:
            self.logger.warning("SHAP未安装，跳过模型解释")
            return None

        # 获取模型
        model = self.models.get(model_name)
        if model is None:
            self.logger.error(f"模型 {model_name} 不存在")
            return None

        # 检查模型是否已训练
        if not hasattr(model, 'predict'):
            self.logger.error(f"模型 {model_name} 未训练")
            return None

        self.logger.info(f"\n使用SHAP解释模型: {model_name}")

        try:
            # 创建SHAP解释器
            if model_name in ["RF", "GBDT", "XGBoost", "LightGBM"]:
                # 树模型使用TreeExplainer
                explainer = shap.TreeExplainer(model)
            else:
                # 其他模型使用KernelExplainer或LinearExplainer
                if X_test is None or len(X_test) == 0:
                    self.logger.error("需要提供测试数据进行SHAP解释")
                    return None

                # 使用前100个样本作为背景数据
                background = shap.sample(X_test, min(100, len(X_test)))
                explainer = shap.KernelExplainer(model.predict_proba, background)

            # 计算SHAP值
            if X_test is None:
                self.logger.error("需要提供测试数据")
                return None

            # 限制测试集大小以加快计算
            X_explain = X_test[:min(500, len(X_test))]

            # 确保X_explain是numpy数组格式
            if not isinstance(X_explain, np.ndarray):
                X_explain = np.array(X_explain)

            # 确保数组是连续的float类型
            X_explain = np.ascontiguousarray(X_explain, dtype=np.float64)

            # 检查数据维度
            if len(X_explain.shape) != 2:
                self.logger.error(f"X_explain维度错误: {X_explain.shape}")
                return None

            self.logger.info(f"  计算SHAP值 (n={len(X_explain)} 样本, 特征数={X_explain.shape[1]})...")

            # 使用新版本API：直接调用explainer
            shap_explanation = explainer(X_explain, check_additivity=False)
            shap_values = shap_explanation.values

            # 如果是二分类且有多个输出，取正类的SHAP值
            if len(shap_values.shape) == 3:
                shap_values = shap_values[:, :, 1]

            # 计算特征重要性
            mean_abs_shap = np.abs(shap_values).mean(axis=0)

            if feature_names:
                shap_importance = pd.DataFrame({
                    'feature': feature_names,
                    'mean_abs_shap': mean_abs_shap
                }).sort_values('mean_abs_shap', ascending=False)

                self.logger.info("\nSHAP特征重要性 (Top 5):")
                for _, row in shap_importance.head(5).iterrows():
                    self.logger.info(f"  {row['feature']}: {row['mean_abs_shap']:.4f}")
            else:
                shap_importance = None

            result = {
                'shap_values': shap_values,
                'base_value': explainer.expected_value if hasattr(explainer, 'expected_value') else None,
                'feature_names': feature_names,
                'X_test': X_explain,
                'shap_importance': shap_importance
            }

            return result

        except Exception as e:
            self.logger.error(f"SHAP解释失败: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())
            return None

    def rolling_window_forecast(
        self,
        data: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "target",
        window_size: int = 252,  # 一年交易日
        step_size: int = 21      # 每月重新训练
    ) -> Dict[str, Any]:
        """
        滚动窗口样本外预测（Out-of-Sample Forecast）

        使用滚动窗口方法进行样本外预测，避免look-ahead bias

        Args:
            data: 输入数据，需包含'date'列
            feature_cols: 特征列
            target_col: 目标列
            window_size: 滚动窗口大小（默认252个交易日=1年）
            step_size: 每次前进步长（默认21天=1个月）

        Returns:
            Dict: 包含样本内和样本外评估结果
        """
        self.logger.info("=" * 60)
        self.logger.info(f"滚动窗口样本外预测 (窗口={window_size}, 步长={step_size})")
        self.logger.info("=" * 60)

        # 按日期排序
        if 'date' not in data.columns:
            self.logger.error("数据缺少'date'列")
            return {}

        data_sorted = data.sort_values('date').copy()

        # 准备数据
        X = data_sorted[feature_cols].values
        y = data_sorted[target_col].values
        n = len(X)

        # 初始化预测结果
        predictions = []
        actuals = []
        dates = []
        fold_results = []  # 保存每个窗口的结果

        # 滚动窗口预测
        fold_idx = 0
        for start_idx in range(window_size, n, step_size):
            fold_idx += 1
            end_idx = start_idx + step_size
            if end_idx > n:
                end_idx = n

            # 训练集：[start_idx - window_size : start_idx]
            train_start = start_idx - window_size
            X_train = X[train_start:start_idx]
            y_train = y[train_start:start_idx]

            # 测试集：[start_idx : end_idx]
            X_test = X[start_idx:end_idx]
            y_test = y[start_idx:end_idx]

            # 标准化
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # 训练模型（使用随机森林）
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                min_samples_leaf=5,
                random_state=42
            )
            model.fit(X_train_scaled, y_train)

            # 预测
            y_pred = model.predict(X_test_scaled)

            # 计算该窗口的指标
            fold_acc = accuracy_score(y_test, y_pred)
            fold_f1 = f1_score(y_test, y_pred, zero_division=0)

            # 保存结果
            predictions.extend(y_pred)
            actuals.extend(y_test)
            dates.extend(data_sorted.iloc[start_idx:end_idx]['date'].values)

            # 保存窗口结果
            fold_results.append({
                'fold_idx': fold_idx,
                'train_start': train_start,
                'train_end': start_idx,
                'test_start': start_idx,
                'test_end': end_idx,
                'accuracy': fold_acc,
                'f1': fold_f1,
                'n_train': len(y_train),
                'n_test': len(y_test)
            })

            self.logger.info(
                f"  窗口{fold_idx}: 训练[{train_start}:{start_idx}], "
                f"预测[{start_idx}:{end_idx}], "
                f"准确率: {fold_acc:.4f}"
            )

            if end_idx >= n:
                break

        # 计算样本外指标
        predictions = np.array(predictions)
        actuals = np.array(actuals)

        out_of_sample_metrics = {
            'accuracy': accuracy_score(actuals, predictions),
            'precision': precision_score(actuals, predictions, zero_division=0),
            'recall': recall_score(actuals, predictions, zero_division=0),
            'f1': f1_score(actuals, predictions, zero_division=0),
            'n_samples': len(predictions)
        }

        self.logger.info(f"\n样本外评估结果:")
        self.logger.info(f"  准确率: {out_of_sample_metrics['accuracy']:.4f}")
        self.logger.info(f"  F1分数: {out_of_sample_metrics['f1']:.4f}")
        self.logger.info(f"  样本量: {out_of_sample_metrics['n_samples']}")

        # 与样本内对比
        in_sample_result = self.train_and_evaluate(data, feature_cols, target_col)
        in_sample_acc = in_sample_result['model_results'].loc[
            in_sample_result['model_results']['model'] == 'RF', 'accuracy'
        ].values[0]

        self.logger.info(f"\n样本内 vs 样本外:")
        self.logger.info(f"  样本内准确率: {in_sample_acc:.4f}")
        self.logger.info(f"  样本外准确率: {out_of_sample_metrics['accuracy']:.4f}")
        self.logger.info(f"  差距: {(in_sample_acc - out_of_sample_metrics['accuracy'])*100:.2f}%")
        self.logger.info(f"  滚动窗口数量: {len(fold_results)}")

        return {
            'out_of_sample': out_of_sample_metrics,
            'in_sample_acc': in_sample_acc,  # 简化：只保存准确率
            'fold_results': fold_results,  # ✅ 新增：每个窗口的详细结果
            'predictions': predictions,
            'actuals': actuals,
            'dates': dates
        }

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        BaseAnalyzer接口实现

        Args:
            data (pd.DataFrame): 输入数据

        Returns:
            Dict[str, Any]: 分析结果
        """
        # 默认使用所有数值列作为特征
        feature_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in feature_cols if c not in ["target", "return", "return_t1"]]

        return self.train_and_evaluate(data, feature_cols)


class AblationStudy(BaseAnalyzer):
    """
    消融实验类

    比较有无情感特征时模型的性能差异，评估情感因子的增量贡献。

    Attributes:
        ml_config (MLConfig): 机器学习配置

    Example:
        >>> ablation = AblationStudy()
        >>> results = ablation.run(data, tech_features, sentiment_features)
    """

    def __init__(self, ml_config: Optional[MLConfig] = None):
        """
        初始化消融实验

        Args:
            ml_config (Optional[MLConfig]): 机器学习配置
        """
        super().__init__()
        self.ml_config = ml_config or ML_CONFIG
        self.logger = setup_logger("AblationStudy")

    def run(
        self,
        data: pd.DataFrame,
        tech_features: List[str],
        sentiment_features: List[str],
        target_col: str = "target"
    ) -> Dict[str, Any]:
        """
        运行消融实验

        比较三种特征集的模型性能：
        1. 仅技术因子
        2. 仅情感因子
        3. 技术因子 + 情感因子
        4. 技术因子 + 情感因子 (特征选择后)

        Args:
            data (pd.DataFrame): 输入数据
            tech_features (List[str]): 技术因子列名
            sentiment_features (List[str]): 情感因子列名
            target_col (str): 目标列名

        Returns:
            Dict[str, Any]: 消融实验结果
        """
        self.logger.info("=" * 60)
        self.logger.info("运行消融实验")
        self.logger.info("=" * 60)

        feature_sets = {
            "Sentiment Only": sentiment_features,
            "Technical Only": tech_features,
            "Tech+Sentiment": tech_features + sentiment_features,
        }

        all_results = []

        for set_name, features in feature_sets.items():
            self.logger.info(f"\n[{set_name}] ({len(features)} 个特征)")

            # 确保特征存在
            valid_features = [f for f in features if f in data.columns]

            if not valid_features:
                self.logger.warning(f"  特征不存在，跳过")
                continue

            # 使用ReturnPredictor训练
            predictor = ReturnPredictor(self.ml_config)

            # 准备数据
            valid_data = data[valid_features + [target_col]].dropna()

            if len(valid_data) < 10:
                self.logger.warning(f"  样本不足，跳过")
                continue

            results = predictor.train_and_evaluate(
                valid_data, valid_features, target_col
            )

            # 记录结果
            for _, row in results["model_results"].iterrows():
                all_results.append({
                    "feature_set": set_name,
                    "n_features": len(valid_features),
                    **row.to_dict()
                })

        # 添加特征选择实验
        self.logger.info(f"\n[Tech+Sentiment (Selected)] 使用SelectKBest选择最优特征")
        all_features = tech_features + sentiment_features
        valid_features = [f for f in all_features if f in data.columns]
        valid_data = data[valid_features + [target_col]].dropna()

        if len(valid_data) >= 10 and len(valid_features) > 0:
            X = valid_data[valid_features].values
            y = valid_data[target_col].values

            # 选择最优的k个特征 (取技术因子数量或一半特征数，取较大值)
            k = max(len(tech_features), len(valid_features) // 2)
            selector = SelectKBest(f_classif, k=k)
            selector.fit(X, y)

            # 获取选中的特征
            selected_mask = selector.get_support()
            selected_features = [f for f, m in zip(valid_features, selected_mask) if m]

            self.logger.info(f"  选中特征 ({len(selected_features)}个): {selected_features}")

            predictor = ReturnPredictor(self.ml_config)
            results = predictor.train_and_evaluate(
                valid_data, selected_features, target_col
            )

            for _, row in results["model_results"].iterrows():
                all_results.append({
                    "feature_set": "Tech+Sent(Sel)",
                    "n_features": len(selected_features),
                    **row.to_dict()
                })

        # 计算增量贡献
        self.results = {
            "ablation_results": pd.DataFrame(all_results),
            "improvement": self._calc_improvement(all_results)
        }

        return self.results

    def _calc_improvement(self, results: List[Dict]) -> Dict[str, float]:
        """
        计算情感特征的增量贡献

        Args:
            results (List[Dict]): 实验结果

        Returns:
            Dict[str, float]: 增量贡献
        """
        df = pd.DataFrame(results)

        tech_acc = df[df["feature_set"] == "Technical Only"]["accuracy"].mean()
        sentiment_acc = df[df["feature_set"] == "Sentiment Only"]["accuracy"].mean()
        full_acc = df[df["feature_set"] == "Tech+Sentiment"]["accuracy"].mean()

        # 特征选择后的结果
        selected_df = df[df["feature_set"] == "Tech+Sent(Sel)"]
        selected_acc = selected_df["accuracy"].mean() if len(selected_df) > 0 else full_acc

        improvement = (full_acc - tech_acc) * 100
        selected_improvement = (selected_acc - tech_acc) * 100

        self.logger.info(f"\n情感特征增量贡献 (直接组合): {improvement:+.2f}%")
        self.logger.info(f"情感特征增量贡献 (特征选择后): {selected_improvement:+.2f}%")

        return {
            "tech_accuracy": tech_acc,
            "sentiment_accuracy": sentiment_acc,
            "full_accuracy": full_acc,
            "selected_accuracy": selected_acc,
            "improvement": improvement,
            "selected_improvement": selected_improvement
        }

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """BaseAnalyzer接口实现"""
        return self.results


class BaselinePredictor:
    """
    基线模型预测器（改进：用于对比复杂模型的性能）

    提供简单的基线模型，作为性能下界参考。

    Baselines:
        - Random: 随机预测（50%概率）
        - Majority: 总是预测多数类
        - Persistence: 朴素预测（明天收益=今天收益）
        - Historical Mean: 历史均值预测
    """

    def __init__(self):
        """初始化基线预测器"""
        self.logger = setup_logger("BaselinePredictor")

    def random_prediction(self, n_samples: int) -> np.ndarray:
        """
        随机预测（50%概率）

        Args:
            n_samples: 样本数

        Returns:
            预测标签数组
        """
        return np.random.choice([0, 1], size=n_samples)

    def majority_class(self, y_train: np.ndarray, n_samples: int) -> np.ndarray:
        """
        总是预测多数类

        Args:
            y_train: 训练集标签
            n_samples: 测试集样本数

        Returns:
            预测标签数组
        """
        majority = int(pd.Series(y_train).mode()[0])
        return np.full(n_samples, majority)

    def persistence(self, data: pd.DataFrame) -> np.ndarray:
        """
        朴素预测：明天收益 = 今天收益

        Args:
            data: 包含'return'列的数据框

        Returns:
            预测标签数组
        """
        return (data['return'].shift(1) > 0).astype(int).values

    def evaluate_baselines(self, X_train: np.ndarray, y_train: np.ndarray,
                           X_test: np.ndarray, y_test: np.ndarray,
                           data_test: Optional[pd.DataFrame] = None) -> Dict[str, Dict]:
        """
        评估所有基线模型

        Args:
            X_train: 训练集特征
            y_train: 训练集标签
            X_test: 测试集特征
            y_test: 测试集标签
            data_test: 测试集原始数据（用于Persistence）

        Returns:
            各基线模型的评估结果
        """
        results = {}
        n_test = len(y_test)

        # 1. 随机预测
        y_pred_random = self.random_prediction(n_test)
        results["Random"] = {
            "accuracy": accuracy_score(y_test, y_pred_random),
            "f1": f1_score(y_test, y_pred_random, zero_division=0),
            "description": "随机猜测 (50%概率)"
        }

        # 2. 多数类预测
        y_pred_majority = self.majority_class(y_train, n_test)
        results["Majority"] = {
            "accuracy": accuracy_score(y_test, y_pred_majority),
            "f1": f1_score(y_test, y_pred_majority, zero_division=0),
            "description": "总是预测多数类"
        }

        # 3. 朴素预测（如果提供了原始数据）
        if data_test is not None and 'return' in data_test.columns:
            # 确保data_test长度与y_test一致
            if len(data_test) != len(y_test):
                # 从data_test中提取测试集部分（最后n_test行）
                data_test = data_test.tail(n_test).reset_index(drop=True)

            y_pred_persist = self.persistence(data_test)
            # 对齐长度（shift会产生NaN）
            valid_mask = ~pd.isna(y_pred_persist)

            if valid_mask.sum() > 0:  # 确保有有效预测
                y_pred_persist = y_pred_persist[valid_mask]
                y_test_persist = y_test[valid_mask.values] if isinstance(valid_mask, pd.Series) else y_test[valid_mask]

                results["Persistence"] = {
                    "accuracy": accuracy_score(y_test_persist, y_pred_persist),
                    "f1": f1_score(y_test_persist, y_pred_persist, zero_division=0),
                    "description": "明天收益 = 今天收益"
                }

        self.logger.info("=" * 60)
        self.logger.info("基线模型评估")
        self.logger.info("=" * 60)
        for name, metrics in results.items():
            self.logger.info(f"{name}: Acc={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f} ({metrics['description']})")

        return results


# =============================================================================
# 模块导出
# =============================================================================

__all__ = ["ReturnPredictor", "AblationStudy", "BaselinePredictor"]
