"""PyTorch 神经网络模型（GPU 加速）"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..base import BaseModel
from ..registry import ModelRegistry

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False


class MLP(nn.Module):
    """多层感知机"""

    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim

        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = dim

        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze()


class BaseNNModel(BaseModel):
    """PyTorch 神经网络基类"""

    def __init__(self, device: str = "cuda:0"):
        super().__init__()
        if not PYTORCH_AVAILABLE:
            raise ImportError("pytorch 未安装")
        self._model = None
        self._mean = None
        self._std = None
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # 默认参数（子类可覆盖）
        self.hidden_dims = [256, 128, 64]
        self.dropout = 0.3
        self.batch_size = 1024
        self.epochs = 50
        self.lr = 0.001
        self.early_stopping = 5

    def _train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, float]:
        # 标准化
        self._mean = X_train.mean(axis=0)
        self._std = X_train.std(axis=0) + 1e-8
        X_train_norm = (X_train - self._mean) / self._std

        X_tensor = torch.FloatTensor(X_train_norm).to(self.device)
        y_tensor = torch.FloatTensor(y_train).to(self.device)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        if X_val is not None and y_val is not None:
            X_val_norm = (X_val - self._mean) / self._std
            X_val_tensor = torch.FloatTensor(X_val_norm).to(self.device)
            y_val_tensor = torch.FloatTensor(y_val).to(self.device)

        input_dim = X_train.shape[1]
        self._model = MLP(input_dim, self.hidden_dims, self.dropout).to(self.device)

        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

        best_auc = 0
        no_improve = 0

        for epoch in range(self.epochs):
            self._model.train()
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                pred = self._model(X_batch)
                loss = criterion(pred, y_batch)
                loss.backward()
                optimizer.step()

            if X_val is not None:
                self._model.eval()
                with torch.no_grad():
                    val_pred = self._model(X_val_tensor).cpu().numpy()
                    from sklearn.metrics import roc_auc_score
                    auc = roc_auc_score(y_val, val_pred)

                scheduler.step(1 - auc)

                if auc > best_auc:
                    best_auc = auc
                    no_improve = 0
                    best_state = {k: v.cpu().clone() for k, v in self._model.state_dict().items()}
                else:
                    no_improve += 1

                if no_improve >= self.early_stopping:
                    break

        if X_val is not None and best_auc > 0:
            self._model.load_state_dict(best_state)

        return {"best_auc": best_auc, "epochs": epoch + 1}

    def _predict(self, X: np.ndarray) -> np.ndarray:
        X_norm = (X - self._mean) / self._std
        X_tensor = torch.FloatTensor(X_norm).to(self.device)

        self._model.eval()
        with torch.no_grad():
            pred = self._model(X_tensor).cpu().numpy()
        return pred

    def _save(self, model_path: Path) -> None:
        torch.save({
            "model": self._model.state_dict(),
            "mean": self._mean,
            "std": self._std,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout
        }, model_path)

    def _load(self, model_path: Path) -> None:
        data = torch.load(model_path, map_location=self.device, weights_only=False)
        self._mean = data["mean"]
        self._std = data["std"]
        self.hidden_dims = data["hidden_dims"]
        self.dropout = data.get("dropout", 0.3)

        input_dim = len(self._features)
        self._model = MLP(input_dim, self.hidden_dims, self.dropout).to(self.device)
        self._model.load_state_dict(data["model"])


@ModelRegistry.register("pytorch_mlp")
class PyTorchMLPModel(BaseNNModel):
    """PyTorch MLP 模型 [256, 128, 64]"""

    def __init__(self, device: str = "cuda:0"):
        super().__init__(device)
        self.hidden_dims = [256, 128, 64]
        self.epochs = 50


@ModelRegistry.register("pytorch_mlp_small")
class PyTorchMLPSmall(BaseNNModel):
    """PyTorch MLP 小模型 [128, 64]"""

    def __init__(self, device: str = "cuda:0"):
        super().__init__(device)
        self.hidden_dims = [128, 64]
        self.epochs = 30


@ModelRegistry.register("pytorch_mlp_large")
class PyTorchMLPLarge(BaseNNModel):
    """PyTorch MLP 大模型 [512, 256, 128, 64]"""

    def __init__(self, device: str = "cuda:0"):
        super().__init__(device)
        self.hidden_dims = [512, 256, 128, 64]
        self.epochs = 80
        self.batch_size = 2048


@ModelRegistry.register("pytorch_mlp_deep")
class PyTorchMLPDeep(BaseNNModel):
    """PyTorch MLP 深层模型 [256, 256, 128, 128, 64, 64]"""

    def __init__(self, device: str = "cuda:0"):
        super().__init__(device)
        self.hidden_dims = [256, 256, 128, 128, 64, 64]
        self.dropout = 0.4
        self.epochs = 100
