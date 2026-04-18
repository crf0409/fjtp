"""模型基类 - 定义统一的模型接口"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class PredictionResult:
    """预测结果"""
    probability: float  # 原始概率值 0-1
    percent: int        # 百分数整数
    level: str          # 风险等级


@dataclass
class TrainResult:
    """训练结果"""
    model_path: str
    meta_path: str
    metrics: Dict[str, float]  # 评估指标
    extra: Dict[str, Any] = None  # 其他信息


class BaseModel(ABC):
    """
    模型基类 - 所有模型实现都需要继承此类

    使用方法：
        1. 继承 BaseModel
        2. 实现 _train, _predict, _save, _load 方法
        3. 通过 ModelRegistry.register 注册模型
    """

    name: str = "base"  # 模型名称，子类需要覆盖

    def __init__(self):
        self._is_loaded = False
        self._features: Optional[List[str]] = None
        self._metadata: Dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def features(self) -> Optional[List[str]]:
        return self._features

    @property
    def metadata(self) -> Dict[str, Any]:
        return self._metadata

    # ==================== 抽象方法（子类必须实现）====================

    @abstractmethod
    def _train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, float]:
        """
        训练模型

        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            **kwargs: 模型特定参数

        Returns:
            训练指标字典，如 {"auc": 0.85, "accuracy": 0.80}
        """
        pass

    @abstractmethod
    def _predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率

        Args:
            X: 特征矩阵

        Returns:
            预测概率数组，shape=(n_samples,)，值域 [0, 1]
        """
        pass

    @abstractmethod
    def _save(self, model_path: Path) -> None:
        """保存模型到文件"""
        pass

    @abstractmethod
    def _load(self, model_path: Path) -> None:
        """从文件加载模型"""
        pass

    # ==================== 公开接口（统一行为）====================

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, float]:
        """训练模型（公开接口）"""
        self._features = list(X_train.columns)

        X_train_arr = X_train.values
        X_val_arr = X_val.values if X_val is not None else None

        metrics = self._train(X_train_arr, y_train, X_val_arr, y_val, **kwargs)
        self._is_loaded = True
        return metrics

    def predict(
        self,
        X: pd.DataFrame,
        high_threshold: float = 0.75,
        low_threshold: float = 0.20
    ) -> List[PredictionResult]:
        """预测（公开接口）"""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        # 对齐特征列
        X = X.reindex(columns=self._features, fill_value=0.0)
        probs = self._predict(X.values)

        results = []
        for p in probs:
            pct = int(round(float(p) * 100))
            if p >= high_threshold:
                level = "高"
            elif p <= low_threshold:
                level = "低"
            else:
                level = "中"
            results.append(PredictionResult(probability=float(p), percent=pct, level=level))

        return results

    def save(self, model_path: Path, meta_path: Path) -> None:
        """保存模型和元数据"""
        import json

        model_path.parent.mkdir(parents=True, exist_ok=True)
        self._save(model_path)

        meta = {
            "model_type": self.name,
            "features": self._features,
            **self._metadata
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, model_path: Path, meta_path: Path) -> bool:
        """加载模型和元数据"""
        import json

        if not (model_path.exists() and meta_path.exists()):
            return False

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._features = meta.get("features", [])
        self._metadata = {k: v for k, v in meta.items() if k not in ("model_type", "features")}

        self._load(model_path)
        self._is_loaded = True
        return True
