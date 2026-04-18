"""统一预测接口"""

import json
from pathlib import Path
from typing import List, Optional

import pandas as pd

from ..core.config import settings
from ..data import get_loader
from .base import BaseModel, PredictionResult
from .registry import get_model

# 确保模型被注册
from . import models  # noqa


class Predictor:
    """
    统一预测器

    支持自动检测模型类型并加载
    """

    def __init__(self):
        self._model: Optional[BaseModel] = None
        self._loader_type: str = "flight"
        self._metadata: dict = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._model.is_loaded

    def load(
        self,
        model_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
        model_type: Optional[str] = None
    ) -> bool:
        """
        加载模型

        如果 model_type 未指定，会从元数据中自动检测
        """
        model_path = model_path or settings.model_path
        meta_path = meta_path or settings.meta_path

        if not meta_path.exists():
            return False

        # 从元数据获取模型类型
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._metadata = meta

        if model_type is None:
            model_type = meta.get("model_type", "xgboost")

        # 加载模型
        self._model = get_model(model_type)
        return self._model.load(model_path, meta_path)

    def predict(self, records: List[dict]) -> List[PredictionResult]:
        """从字典列表预测"""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        df = pd.DataFrame(records)
        loader = get_loader(self._loader_type)
        X = loader.preprocess_for_predict(df, self._metadata)

        return self._model.predict(
            X,
            high_threshold=settings.high_threshold,
            low_threshold=settings.low_threshold
        )

    def predict_from_csv(self, csv_path: Path) -> pd.DataFrame:
        """从 CSV 预测，返回带结果的 DataFrame"""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        df = pd.read_csv(csv_path)
        results = self.predict(df.to_dict(orient="records"))

        df["predict_prob"] = [r.probability for r in results]
        df["predict_pct"] = [r.percent for r in results]
        df["predict_level"] = [r.level for r in results]

        return df


# 全局预测器实例
predictor = Predictor()
