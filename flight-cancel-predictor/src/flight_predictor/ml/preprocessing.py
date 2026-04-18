"""数据预处理"""

from typing import List, Tuple

import numpy as np
import pandas as pd

from ..core.constants import BASE_FEATURES, COLUMN_MAPPING
from ..utils.helpers import to_bool


def preprocess_for_predict(df: pd.DataFrame, seg_levels: List[str]) -> pd.DataFrame:
    """
    将客户端 JSON 转成与训练一致的特征矩阵 X：
    1) 确保存在 segment、hasPolicy、isExclusive 等列
    2) 将 hasPolicy/isExclusive 解析为布尔并转数值
    3) 按"训练时记录的 seg_levels"固定生成 one-hot 列 seg_*
    4) 构造完整 feats = BASE_FEATS + seg_*
    5) 统一转为 float，缺失填 0
    """
    df = df.copy()

    # segment 缺失则置空串（后续 one-hot 时全为 0）
    if "segment" not in df.columns:
        df["segment"] = ""

    # 两个布尔字段的鲁棒解析；若缺失则给默认值
    if "hasPolicy" in df.columns:
        df["hasPolicy"] = df["hasPolicy"].apply(to_bool)
    else:
        df["hasPolicy"] = False

    if "isExclusive" in df.columns:
        df["isExclusive"] = df["isExclusive"].apply(to_bool)
    else:
        df["isExclusive"] = False

    # 依据训练时的 seg_levels 固定 one-hot 列集合
    for s in seg_levels:
        df[f"seg_{s}"] = (df["segment"].astype(str) == str(s)).astype(int)

    # 组合完整的特征名列表
    feats = BASE_FEATURES + [f"seg_{s}" for s in seg_levels]

    # 缺失列补齐为 0
    for c in feats:
        if c not in df.columns:
            df[c] = 0

    # 取特征列并做类型统一
    X = df[feats].copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(float)
        elif X[c].dtype == "object":
            X[c] = pd.to_numeric(X[c], errors="coerce")

    # 缺失值统一填 0，并转 float
    X = X.fillna(0.0).astype(float)
    return X


def preprocess_for_train(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, List[str], List[str]]:
    """
    将原始 DataFrame 预处理为可用于训练的 (X, y, feats, seg_levels)
    """
    # 重命名中文列为英文列
    df = df.rename(columns=COLUMN_MAPPING).copy()

    # 将中文类别映射为布尔
    df["hasPolicy"] = df["hasPolicy"].map({"无政策": False, "有政策": True})
    df["isExclusive"] = df["isExclusive"].map({"否": False, "是": True})

    # 标签映射：执行=0，取消=1
    df["label"] = df["label"].map({"执行": 0, "取消": 1})
    df = df[df["label"].isin([0, 1])].copy()

    # 记录所有"航段"取值并做 one-hot
    seg_levels = sorted(df["segment"].astype(str).unique().tolist())
    for s in seg_levels:
        df[f"seg_{s}"] = (df["segment"].astype(str) == s).astype(int)

    # 组合完整特征列清单
    feats = BASE_FEATURES + [f"seg_{s}" for s in seg_levels]

    # 取出特征矩阵并做类型统一与缺失填充
    X = df[feats].copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(float)
        elif X[c].dtype == "object":
            X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.fillna(0.0).astype(float)

    y = df["label"].astype(int).values

    return X, y, feats, seg_levels
