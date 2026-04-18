"""模型训练"""

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from imblearn.over_sampling import RandomOverSampler

from ..core.config import settings
from ..data import get_loader
from .base import TrainResult
from .registry import get_model

# 确保模型被注册
from . import models  # noqa


def train(
    data_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
    meta_path: Optional[Path] = None,
    model_type: str = "xgboost",
    loader_type: str = "flight",
    test_size: float = 0.2,
    random_state: int = 42,
    oversample: bool = True,
    **model_kwargs
) -> TrainResult:
    """
    训练模型

    Args:
        data_path: 训练数据路径
        model_path: 模型保存路径
        meta_path: 元数据保存路径
        model_type: 模型类型（如 "xgboost"）
        loader_type: 数据加载器类型（如 "flight"）
        test_size: 验证集比例
        random_state: 随机种子
        oversample: 是否对训练集过采样
        **model_kwargs: 传递给模型的额外参数

    Returns:
        TrainResult 对象
    """
    data_path = data_path or settings.data_path
    model_path = model_path or settings.model_path
    meta_path = meta_path or settings.meta_path

    # 加载数据
    loader = get_loader(loader_type)
    data = loader.load(data_path, test_size=test_size, random_state=random_state)

    X_train = data.X_train
    y_train = data.y_train

    # 过采样
    if oversample:
        ros = RandomOverSampler(random_state=random_state)
        X_train_values, y_train = ros.fit_resample(X_train.values, y_train)
        X_train = pd.DataFrame(X_train_values, columns=X_train.columns)

    # 获取模型并训练
    model = get_model(model_type)
    metrics = model.train(
        X_train, y_train,
        data.X_val, data.y_val,
        **model_kwargs
    )

    # 保存元数据（包含数据处理信息）
    model._metadata = data.metadata

    # 保存模型
    model.save(model_path, meta_path)

    return TrainResult(
        model_path=str(model_path),
        meta_path=str(meta_path),
        metrics=metrics,
        extra={
            "train_samples": len(X_train),
            "val_samples": len(data.X_val) if data.X_val is not None else 0,
            "features_count": len(data.features)
        }
    )
