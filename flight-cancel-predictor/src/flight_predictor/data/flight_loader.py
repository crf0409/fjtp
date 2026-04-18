"""航班数据加载器 - 与 flight-xgboots 对齐"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ..core.constants import BASE_FEATURES, COLUMN_MAPPING
from ..utils.helpers import to_bool
from .base import BaseDataLoader
from .registry import DataLoaderRegistry


@DataLoaderRegistry.register("flight")
class FlightDataLoader(BaseDataLoader):
    """航班取消预测数据加载器"""

    def load_raw(self, path: Path) -> pd.DataFrame:
        """加载 CSV 数据"""
        return pd.read_csv(path)

    def preprocess(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
        """
        数据预处理（与 flight-xgboots 对齐）：
        1. 重命名中文列
        2. 映射布尔字段
        3. 保留中文航段格式
        4. 生成航段 one-hot
        5. 类型转换和缺失填充
        """
        # 重命名中文列为英文列
        df = df.rename(columns=COLUMN_MAPPING).copy()

        # 布尔字段映射
        df["hasPolicy"] = df["hasPolicy"].map({"无政策": False, "有政策": True})
        df["isExclusive"] = df["isExclusive"].map({"否": False, "是": True})

        # 标签映射
        df["label"] = df["label"].map({"执行": 0, "取消": 1})
        df = df[df["label"].isin([0, 1])].copy()

        # 保留中文航段格式（与 flight-xgboots 一致）
        df["segment"] = df["segment"].astype(str)

        # 航段 one-hot（优化：批量创建）
        seg_levels = sorted(df["segment"].unique().tolist())
        segment_series = df["segment"]
        seg_dummies = pd.DataFrame({
            f"seg_{s}": (segment_series == s).astype(int)
            for s in seg_levels
        }, index=df.index)
        df = pd.concat([df, seg_dummies], axis=1)

        # 特征列
        features = BASE_FEATURES + [f"seg_{s}" for s in seg_levels]

        # 类型转换
        X = df[features].copy()
        for c in X.columns:
            if X[c].dtype == bool:
                X[c] = X[c].astype(float)
            elif X[c].dtype == "object":
                X[c] = pd.to_numeric(X[c], errors="coerce")
        X = X.fillna(0.0).astype(float)

        y = df["label"].astype(int).values

        metadata = {
            "seg_levels": seg_levels,
            "features": features,
        }

        return X, y, metadata

    def preprocess_for_predict(self, df: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
        """预测时的数据预处理（与 flight-xgboots 对齐，使用中文航段）"""
        df = df.copy()
        seg_levels: List[str] = metadata.get("seg_levels", [])
        features: List[str] = metadata.get("features", [])

        # segment 缺失处理
        if "segment" not in df.columns:
            df["segment"] = ""

        # 保留中文航段格式
        df["segment"] = df["segment"].astype(str).str.strip()

        # 布尔字段处理
        if "hasPolicy" in df.columns:
            df["hasPolicy"] = df["hasPolicy"].apply(to_bool)
        else:
            df["hasPolicy"] = False

        if "isExclusive" in df.columns:
            df["isExclusive"] = df["isExclusive"].apply(to_bool)
        else:
            df["isExclusive"] = False

        # 航段 one-hot（优化：批量创建）
        segment_series = df["segment"]
        seg_dummies = pd.DataFrame({
            f"seg_{s}": (segment_series == s).astype(int)
            for s in seg_levels
        }, index=df.index)
        df = pd.concat([df, seg_dummies], axis=1)

        # 补齐缺失列
        for c in features:
            if c not in df.columns:
                df[c] = 0

        # 类型转换
        X = df[features].copy()
        for c in X.columns:
            if X[c].dtype == bool:
                X[c] = X[c].astype(float)
            elif X[c].dtype == "object":
                X[c] = pd.to_numeric(X[c], errors="coerce")
        X = X.fillna(0.0).astype(float)

        return X
