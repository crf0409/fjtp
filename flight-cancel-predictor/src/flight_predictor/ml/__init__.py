"""机器学习模块"""

from .base import BaseModel, PredictionResult
from .registry import ModelRegistry, get_model

__all__ = ["BaseModel", "PredictionResult", "ModelRegistry", "get_model"]
