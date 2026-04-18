"""多层感知机（神经网络）模型实现"""

import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ..base import BaseModel
from ..registry import ModelRegistry


@ModelRegistry.register("mlp")
class MLPModel(BaseModel):
    """多层感知机模型"""

    def __init__(self):
        super().__init__()
        self._model = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            batch_size=256,
            learning_rate="adaptive",
            learning_rate_init=0.001,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=42
        )
        self._scaler = StandardScaler()

    def _train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, float]:
        # 标准化
        X_train_scaled = self._scaler.fit_transform(X_train)
        self._model.fit(X_train_scaled, y_train)

        metrics = {"n_iter": self._model.n_iter_}

        if X_val is not None and y_val is not None:
            X_val_scaled = self._scaler.transform(X_val)
            y_pred = self._model.predict_proba(X_val_scaled)[:, 1]
            metrics["val_auc"] = roc_auc_score(y_val, y_pred)

        return metrics

    def _predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self._scaler.transform(X)
        return self._model.predict_proba(X_scaled)[:, 1]

    def _save(self, model_path: Path) -> None:
        with open(model_path, "wb") as f:
            pickle.dump({"model": self._model, "scaler": self._scaler}, f)

    def _load(self, model_path: Path) -> None:
        with open(model_path, "rb") as f:
            data = pickle.load(f)
            self._model = data["model"]
            self._scaler = data["scaler"]
