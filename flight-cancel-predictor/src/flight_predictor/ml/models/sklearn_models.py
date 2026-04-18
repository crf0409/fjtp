"""Scikit-learn 模型实现"""

import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ..base import BaseModel
from ..registry import ModelRegistry


class SklearnBaseModel(BaseModel):
    """Sklearn 模型基类"""

    def __init__(self):
        super().__init__()
        self._model = None

    def _train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, float]:
        self._model.fit(X_train, y_train)

        metrics = {}
        if X_val is not None and y_val is not None:
            y_pred = self._model.predict_proba(X_val)[:, 1]
            metrics["val_auc"] = roc_auc_score(y_val, y_pred)

        return metrics

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)[:, 1]

    def _save(self, model_path: Path) -> None:
        with open(model_path, "wb") as f:
            pickle.dump(self._model, f)

    def _load(self, model_path: Path) -> None:
        with open(model_path, "rb") as f:
            self._model = pickle.load(f)


@ModelRegistry.register("random_forest")
class RandomForestModel(SklearnBaseModel):
    """随机森林模型"""

    def __init__(self):
        super().__init__()
        self._model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )


@ModelRegistry.register("gradient_boosting")
class GradientBoostingModel(SklearnBaseModel):
    """梯度提升模型"""

    def __init__(self):
        super().__init__()
        self._model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )


@ModelRegistry.register("logistic_regression")
class LogisticRegressionModel(SklearnBaseModel):
    """逻辑回归模型"""

    def __init__(self):
        super().__init__()
        self._model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
