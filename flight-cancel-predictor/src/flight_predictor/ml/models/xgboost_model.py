"""XGBoost 模型实现（GPU 加速）"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import xgboost as xgb

from ..base import BaseModel
from ..registry import ModelRegistry


@ModelRegistry.register("xgboost")
class XGBoostModel(BaseModel):
    """XGBoost 模型（GPU 加速）"""

    def __init__(self, device: str = "cuda:0"):
        super().__init__()
        self._booster: Optional[xgb.Booster] = None
        self.device = device

        # GPU 加速参数
        self.params = {
            "max_depth": 3,
            "eta": 0.1,
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "device": device,
        }
        self.num_boost_round = 500
        self.early_stopping_rounds = 20

    def _train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, float]:
        """训练 XGBoost 模型"""
        params = {**self.params, **kwargs.get("params", {})}
        num_boost_round = kwargs.get("num_boost_round", self.num_boost_round)
        early_stopping_rounds = kwargs.get("early_stopping_rounds", self.early_stopping_rounds)

        # 计算类别权重
        if "scale_pos_weight" not in params:
            pos_count = (y_train == 1).sum()
            neg_count = (y_train == 0).sum()
            if pos_count > 0:
                params["scale_pos_weight"] = neg_count / pos_count / 6

        # 构建 DMatrix
        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=self._features)

        evals = []
        if X_val is not None and y_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val, feature_names=self._features)
            evals = [(dval, "valid")]

        # 训练
        self._booster = xgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            evals=evals,
            early_stopping_rounds=early_stopping_rounds if evals else None,
            verbose_eval=False
        )

        # 返回指标
        metrics = {}
        if hasattr(self._booster, "best_score"):
            metrics["best_auc"] = self._booster.best_score
        if hasattr(self._booster, "best_iteration"):
            metrics["best_iteration"] = self._booster.best_iteration

        return metrics

    def _predict(self, X: np.ndarray) -> np.ndarray:
        """预测概率"""
        dtest = xgb.DMatrix(X, feature_names=self._features)
        return self._booster.predict(dtest)

    def _save(self, model_path: Path) -> None:
        """保存模型"""
        self._booster.save_model(str(model_path))

    def _load(self, model_path: Path) -> None:
        """加载模型"""
        self._booster = xgb.Booster()
        self._booster.load_model(str(model_path))
