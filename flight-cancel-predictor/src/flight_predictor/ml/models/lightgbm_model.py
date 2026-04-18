"""LightGBM 模型实现（GPU 加速）"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..base import BaseModel
from ..registry import ModelRegistry

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


@ModelRegistry.register("lightgbm")
class LightGBMModel(BaseModel):
    """LightGBM 模型（GPU 加速）"""

    def __init__(self, device: str = "gpu"):
        super().__init__()
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("lightgbm 未安装，请运行: pip install lightgbm")
        self._booster = None
        self.device = device

        # GPU 加速参数
        self.params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.1,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "device": device,
            "gpu_platform_id": 0,
            "gpu_device_id": 0,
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
        params = {**self.params, **kwargs.get("params", {})}
        num_boost_round = kwargs.get("num_boost_round", self.num_boost_round)

        # 计算类别权重
        pos_count = (y_train == 1).sum()
        neg_count = (y_train == 0).sum()
        if pos_count > 0 and "scale_pos_weight" not in params:
            params["scale_pos_weight"] = neg_count / pos_count / 6

        train_data = lgb.Dataset(X_train, label=y_train, feature_name=self._features)

        valid_sets = [train_data]
        valid_names = ["train"]
        if X_val is not None and y_val is not None:
            valid_data = lgb.Dataset(X_val, label=y_val, feature_name=self._features, reference=train_data)
            valid_sets.append(valid_data)
            valid_names.append("valid")

        callbacks = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]

        self._booster = lgb.train(
            params,
            train_data,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks
        )

        metrics = {
            "best_iteration": self._booster.best_iteration,
            "best_auc": self._booster.best_score.get("valid", {}).get("auc", 0)
        }
        return metrics

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return self._booster.predict(X, num_iteration=self._booster.best_iteration)

    def _save(self, model_path: Path) -> None:
        self._booster.save_model(str(model_path))

    def _load(self, model_path: Path) -> None:
        self._booster = lgb.Booster(model_file=str(model_path))
