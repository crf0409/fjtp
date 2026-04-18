"""数据加载器基类"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class DataBundle:
    """数据包 - 包含训练/验证所需的所有数据"""
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: Optional[pd.DataFrame] = None
    y_val: Optional[np.ndarray] = None
    features: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseDataLoader(ABC):
    """
    数据加载器基类

    使用方法：
        1. 继承 BaseDataLoader
        2. 实现 load_raw, preprocess, split 方法
        3. 通过 DataLoaderRegistry.register 注册
    """

    name: str = "base"

    @abstractmethod
    def load_raw(self, path: Path) -> pd.DataFrame:
        """
        加载原始数据

        Args:
            path: 数据文件路径

        Returns:
            原始 DataFrame
        """
        pass

    @abstractmethod
    def preprocess(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
        """
        数据预处理

        Args:
            df: 原始 DataFrame

        Returns:
            (X, y, metadata) 元组
            - X: 特征 DataFrame
            - y: 标签数组
            - metadata: 元数据字典（如特征名、类别映射等）
        """
        pass

    @abstractmethod
    def preprocess_for_predict(self, df: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
        """
        预测时的数据预处理

        Args:
            df: 输入 DataFrame
            metadata: 训练时保存的元数据

        Returns:
            处理后的特征 DataFrame
        """
        pass

    def split(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """
        划分训练/验证集（可覆盖）

        默认使用分层抽样
        """
        from sklearn.model_selection import train_test_split
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    def load(
        self,
        path: Path,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> DataBundle:
        """加载并处理数据（公开接口）"""
        df = self.load_raw(path)
        X, y, metadata = self.preprocess(df)

        X_train, X_val, y_train, y_val = self.split(X, y, test_size, random_state)

        return DataBundle(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            features=list(X.columns),
            metadata=metadata
        )
