"""
深度学习航班取消预测模型 - 带概率校准

核心思路：
1. 使用带残差连接的深度网络提高学习能力
2. 使用Focal Loss处理类别不平衡
3. 使用Temperature Scaling进行概率校准
4. 自动寻找满足业务要求的阈值（高≥90%，中30-60%，低≤5%）
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..base import BaseModel
from ..registry import ModelRegistry

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False


class FocalLoss(nn.Module):
    """
    Focal Loss - 专门处理类别不平衡问题
    对于容易分类的样本降低权重，专注于难分类样本
    """
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        bce = F.binary_cross_entropy(pred, target, reduction='none')
        pt = torch.where(target == 1, pred, 1 - pred)
        alpha_t = torch.where(target == 1, self.alpha, 1 - self.alpha)
        focal_weight = alpha_t * (1 - pt) ** self.gamma
        return (focal_weight * bce).mean()


class ResidualBlock(nn.Module):
    """残差块 - 帮助训练更深的网络"""
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(x + self.dropout(self.block(x)))


class DeepCalibratedNetwork(nn.Module):
    """
    带残差连接的深度网络
    结构: Input -> Embed -> [ResidualBlock] * N -> Output
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()

        # 输入嵌入层
        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # 残差块
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)
        ])

        # 输出头
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Temperature parameter for calibration (可学习)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x, calibrate=True):
        x = self.input_embed(x)
        for block in self.blocks:
            x = block(x)
        logits = self.head(x).squeeze(-1)

        if calibrate:
            logits = logits / self.temperature

        return torch.sigmoid(logits)

    def get_logits(self, x):
        """获取未经sigmoid的logits，用于校准"""
        x = self.input_embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


class TemperatureScaler:
    """
    Temperature Scaling校准器
    通过在验证集上优化temperature参数来校准概率
    """
    def __init__(self, device):
        self.temperature = 1.0
        self.device = device

    def fit(self, logits: np.ndarray, labels: np.ndarray, lr=0.01, max_iter=500):
        """在验证集上拟合temperature参数"""
        logits_tensor = torch.FloatTensor(logits).to(self.device)
        labels_tensor = torch.FloatTensor(labels).to(self.device)

        temperature = nn.Parameter(torch.ones(1, device=self.device))
        optimizer = torch.optim.LBFGS([temperature], lr=lr, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            scaled_logits = logits_tensor / temperature
            loss = F.binary_cross_entropy_with_logits(scaled_logits, labels_tensor)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = temperature.item()
        return self.temperature

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        """应用temperature scaling"""
        return 1 / (1 + np.exp(-logits / self.temperature))


def find_optimal_thresholds(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    high_target: float = 0.90,
    low_target: float = 0.05,
    min_samples: int = 10
) -> Tuple[float, float, Dict]:
    """
    找到满足业务要求的最优阈值

    业务要求：
    - 高风险组：真实取消率 ≥ 90%
    - 低风险组：真实取消率 ≤ 5%

    策略：从高到低扫描概率，找到满足条件且覆盖最多样本的阈值
    """
    # 找高风险阈值
    best_high_th = 0.99
    best_high_count = 0

    for th in np.arange(0.99, 0.30, -0.01):
        mask = y_pred_proba >= th
        if mask.sum() >= min_samples:
            cancel_rate = y_true[mask].mean()
            if cancel_rate >= high_target:
                if mask.sum() > best_high_count:
                    best_high_th = th
                    best_high_count = mask.sum()

    # 找低风险阈值
    best_low_th = 0.01
    best_low_count = 0

    for th in np.arange(0.01, 0.50, 0.01):
        mask = y_pred_proba <= th
        if mask.sum() >= min_samples:
            cancel_rate = y_true[mask].mean()
            if cancel_rate <= low_target:
                if mask.sum() > best_low_count:
                    best_low_th = th
                    best_low_count = mask.sum()

    # 计算各组实际表现
    high_mask = y_pred_proba >= best_high_th
    low_mask = y_pred_proba <= best_low_th
    mid_mask = ~high_mask & ~low_mask

    stats = {
        'high': {
            'threshold': best_high_th,
            'count': int(high_mask.sum()),
            'cancel_rate': float(y_true[high_mask].mean()) if high_mask.sum() > 0 else 0.0,
            'cancel_count': int(y_true[high_mask].sum()) if high_mask.sum() > 0 else 0,
        },
        'mid': {
            'count': int(mid_mask.sum()),
            'cancel_rate': float(y_true[mid_mask].mean()) if mid_mask.sum() > 0 else 0.0,
            'cancel_count': int(y_true[mid_mask].sum()) if mid_mask.sum() > 0 else 0,
        },
        'low': {
            'threshold': best_low_th,
            'count': int(low_mask.sum()),
            'cancel_rate': float(y_true[low_mask].mean()) if low_mask.sum() > 0 else 0.0,
            'cancel_count': int(y_true[low_mask].sum()) if low_mask.sum() > 0 else 0,
        }
    }

    return best_high_th, best_low_th, stats


@ModelRegistry.register("deep_calibrated")
class DeepCalibratedModel(BaseModel):
    """
    深度学习航班取消预测模型 - 带完整概率校准

    特点：
    1. 残差网络结构
    2. Focal Loss处理不平衡
    3. Temperature Scaling概率校准
    4. 自动阈值优化
    """

    def __init__(self, device: str = "cuda:0"):
        super().__init__()
        if not PYTORCH_AVAILABLE:
            raise ImportError("pytorch 未安装")

        self._model = None
        self._mean = None
        self._std = None
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # 模型参数
        self.hidden_dim = 256
        self.num_blocks = 4
        self.dropout = 0.3
        self.batch_size = 1024
        self.epochs = 100
        self.lr = 0.001
        self.early_stopping = 10

        # Focal Loss参数
        self.focal_alpha = 0.75  # 正类权重（取消）
        self.focal_gamma = 2.0

        # 校准相关
        self.temperature = 1.0
        self.high_threshold = 0.80
        self.low_threshold = 0.10
        self.threshold_stats = {}

    def _train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, float]:
        print(f"[DeepCalibratedModel] 开始训练，设备: {self.device}")
        print(f"  训练集: {len(X_train)} 样本, 取消率: {y_train.mean()*100:.2f}%")

        # 标准化
        self._mean = X_train.mean(axis=0)
        self._std = X_train.std(axis=0) + 1e-8
        X_train_norm = (X_train - self._mean) / self._std

        X_tensor = torch.FloatTensor(X_train_norm).to(self.device)
        y_tensor = torch.FloatTensor(y_train).to(self.device)

        # 类别权重采样
        class_counts = np.bincount(y_train.astype(int))
        weights = 1.0 / class_counts[y_train.astype(int)]
        sampler = WeightedRandomSampler(weights, len(weights))

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, sampler=sampler)

        if X_val is not None and y_val is not None:
            X_val_norm = (X_val - self._mean) / self._std
            X_val_tensor = torch.FloatTensor(X_val_norm).to(self.device)
            y_val_tensor = torch.FloatTensor(y_val).to(self.device)
            print(f"  验证集: {len(X_val)} 样本, 取消率: {y_val.mean()*100:.2f}%")

        # 创建模型
        input_dim = X_train.shape[1]
        self._model = DeepCalibratedNetwork(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            dropout=self.dropout
        ).to(self.device)

        # Focal Loss
        criterion = FocalLoss(alpha=self.focal_alpha, gamma=self.focal_gamma)

        # 优化器
        optimizer = torch.optim.AdamW(
            self._model.parameters(),
            lr=self.lr,
            weight_decay=0.01
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2
        )

        best_auc = 0
        no_improve = 0
        best_state = None

        for epoch in range(self.epochs):
            # 训练
            self._model.train()
            train_loss = 0
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                pred = self._model(X_batch, calibrate=False)
                loss = criterion(pred, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()

            scheduler.step()

            # 验证
            if X_val is not None:
                self._model.eval()
                with torch.no_grad():
                    val_pred = self._model(X_val_tensor, calibrate=False).cpu().numpy()
                    from sklearn.metrics import roc_auc_score
                    auc = roc_auc_score(y_val, val_pred)

                if auc > best_auc:
                    best_auc = auc
                    no_improve = 0
                    best_state = {k: v.cpu().clone() for k, v in self._model.state_dict().items()}
                else:
                    no_improve += 1

                if (epoch + 1) % 10 == 0:
                    print(f"  Epoch {epoch+1}: AUC={auc:.4f}, Best={best_auc:.4f}")

                if no_improve >= self.early_stopping:
                    print(f"  早停于 Epoch {epoch+1}")
                    break

        # 加载最佳模型
        if best_state is not None:
            self._model.load_state_dict(best_state)

        # ========= 概率校准 =========
        print("\n[概率校准] 使用 Temperature Scaling...")

        self._model.eval()
        with torch.no_grad():
            val_logits = self._model.get_logits(X_val_tensor).cpu().numpy()

        scaler = TemperatureScaler(self.device)
        self.temperature = scaler.fit(val_logits, y_val)
        print(f"  校准后 Temperature: {self.temperature:.4f}")

        # 用校准后的概率计算阈值
        calibrated_proba = scaler.calibrate(val_logits)

        # ========= 阈值优化 =========
        print("\n[阈值优化] 寻找满足业务要求的阈值...")

        self.high_threshold, self.low_threshold, self.threshold_stats = find_optimal_thresholds(
            y_val, calibrated_proba,
            high_target=0.90,
            low_target=0.05,
            min_samples=10
        )

        print(f"\n  最优阈值:")
        print(f"    高风险: ≥{self.high_threshold:.2f}")
        print(f"    低风险: ≤{self.low_threshold:.2f}")

        print(f"\n  分组表现 (验证集):")
        for group, stats in self.threshold_stats.items():
            name = {'high': '高风险', 'mid': '中风险', 'low': '低风险'}[group]
            print(f"    {name}: {stats['count']}条, 取消率={stats['cancel_rate']*100:.1f}%, "
                  f"取消数={stats['cancel_count']}")

        return {
            "best_auc": best_auc,
            "epochs": epoch + 1,
            "temperature": self.temperature,
            "high_threshold": self.high_threshold,
            "low_threshold": self.low_threshold,
        }

    def _predict(self, X: np.ndarray) -> np.ndarray:
        X_norm = (X - self._mean) / self._std
        X_tensor = torch.FloatTensor(X_norm).to(self.device)

        self._model.eval()
        with torch.no_grad():
            logits = self._model.get_logits(X_tensor).cpu().numpy()

        # 应用temperature scaling
        proba = 1 / (1 + np.exp(-logits / self.temperature))
        return proba

    def predict_with_risk_level(self, X: np.ndarray) -> List[Dict]:
        """
        预测并返回风险等级

        返回格式:
        [{'probability': 0.95, 'risk_level': '高', 'executed': False}, ...]
        """
        proba = self._predict(X)
        results = []

        for p in proba:
            if p >= self.high_threshold:
                risk_level = '高'
            elif p <= self.low_threshold:
                risk_level = '低'
            else:
                risk_level = '中'

            results.append({
                'probability': float(p),
                'risk_level': risk_level,
                'executed': risk_level == '低'  # 低风险预测为执行
            })

        return results

    def _save(self, model_path: Path) -> None:
        torch.save({
            "model": self._model.state_dict(),
            "mean": self._mean,
            "std": self._std,
            "hidden_dim": self.hidden_dim,
            "num_blocks": self.num_blocks,
            "dropout": self.dropout,
            "temperature": self.temperature,
            "high_threshold": self.high_threshold,
            "low_threshold": self.low_threshold,
            "threshold_stats": self.threshold_stats,
        }, model_path)

    def _load(self, model_path: Path) -> None:
        data = torch.load(model_path, map_location=self.device, weights_only=False)
        self._mean = data["mean"]
        self._std = data["std"]
        self.hidden_dim = data["hidden_dim"]
        self.num_blocks = data["num_blocks"]
        self.dropout = data.get("dropout", 0.3)
        self.temperature = data.get("temperature", 1.0)
        self.high_threshold = data.get("high_threshold", 0.80)
        self.low_threshold = data.get("low_threshold", 0.10)
        self.threshold_stats = data.get("threshold_stats", {})

        input_dim = len(self._features)
        self._model = DeepCalibratedNetwork(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            dropout=self.dropout
        ).to(self.device)
        self._model.load_state_dict(data["model"])


@ModelRegistry.register("deep_calibrated_large")
class DeepCalibratedLarge(DeepCalibratedModel):
    """更大的模型 - 适合大数据集"""

    def __init__(self, device: str = "cuda:0"):
        super().__init__(device)
        self.hidden_dim = 512
        self.num_blocks = 6
        self.epochs = 150
        self.batch_size = 2048


@ModelRegistry.register("deep_calibrated_ensemble")
class DeepCalibratedEnsemble(BaseModel):
    """
    集成模型 - 多个模型投票取平均，提高稳定性
    """

    def __init__(self, device: str = "cuda:0", n_models: int = 3):
        super().__init__()
        if not PYTORCH_AVAILABLE:
            raise ImportError("pytorch 未安装")

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.n_models = n_models
        self.models = []
        self._mean = None
        self._std = None
        self.temperature = 1.0
        self.high_threshold = 0.80
        self.low_threshold = 0.10
        self.threshold_stats = {}

    def _train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, float]:
        print(f"[Ensemble] 训练 {self.n_models} 个模型...")

        self._mean = X_train.mean(axis=0)
        self._std = X_train.std(axis=0) + 1e-8

        all_aucs = []

        for i in range(self.n_models):
            print(f"\n--- 模型 {i+1}/{self.n_models} ---")
            model = DeepCalibratedModel(device=str(self.device))
            model._features = self._features

            # 每个模型用不同的随机种子
            np.random.seed(42 + i)
            torch.manual_seed(42 + i)

            result = model._train(X_train, y_train, X_val, y_val)
            all_aucs.append(result['best_auc'])

            model._mean = self._mean
            model._std = self._std
            self.models.append(model)

        # 集成预测
        if X_val is not None:
            X_val_norm = (X_val - self._mean) / self._std
            ensemble_pred = np.zeros(len(X_val))

            for model in self.models:
                pred = model._predict(X_val)
                ensemble_pred += pred

            ensemble_pred /= self.n_models

            from sklearn.metrics import roc_auc_score
            ensemble_auc = roc_auc_score(y_val, ensemble_pred)
            print(f"\n[Ensemble] 集成AUC: {ensemble_auc:.4f}")

            # 优化阈值
            self.high_threshold, self.low_threshold, self.threshold_stats = find_optimal_thresholds(
                y_val, ensemble_pred,
                high_target=0.90,
                low_target=0.05
            )

            print(f"\n  最优阈值: 高≥{self.high_threshold:.2f}, 低≤{self.low_threshold:.2f}")

            return {
                "ensemble_auc": ensemble_auc,
                "individual_aucs": all_aucs,
                "high_threshold": self.high_threshold,
                "low_threshold": self.low_threshold,
            }

        return {"individual_aucs": all_aucs}

    def _predict(self, X: np.ndarray) -> np.ndarray:
        ensemble_pred = np.zeros(len(X))
        for model in self.models:
            ensemble_pred += model._predict(X)
        return ensemble_pred / self.n_models

    def _save(self, model_path: Path) -> None:
        save_data = {
            "n_models": self.n_models,
            "mean": self._mean,
            "std": self._std,
            "high_threshold": self.high_threshold,
            "low_threshold": self.low_threshold,
            "threshold_stats": self.threshold_stats,
            "models": []
        }

        for i, model in enumerate(self.models):
            save_data["models"].append({
                "state_dict": model._model.state_dict(),
                "temperature": model.temperature,
                "hidden_dim": model.hidden_dim,
                "num_blocks": model.num_blocks,
                "dropout": model.dropout,
            })

        torch.save(save_data, model_path)

    def _load(self, model_path: Path) -> None:
        data = torch.load(model_path, map_location=self.device, weights_only=False)

        self.n_models = data["n_models"]
        self._mean = data["mean"]
        self._std = data["std"]
        self.high_threshold = data["high_threshold"]
        self.low_threshold = data["low_threshold"]
        self.threshold_stats = data.get("threshold_stats", {})

        self.models = []
        input_dim = len(self._features)

        for model_data in data["models"]:
            model = DeepCalibratedModel(device=str(self.device))
            model._features = self._features
            model._mean = self._mean
            model._std = self._std
            model.temperature = model_data["temperature"]
            model.hidden_dim = model_data["hidden_dim"]
            model.num_blocks = model_data["num_blocks"]
            model.dropout = model_data["dropout"]

            model._model = DeepCalibratedNetwork(
                input_dim=input_dim,
                hidden_dim=model.hidden_dim,
                num_blocks=model.num_blocks,
                dropout=model.dropout
            ).to(self.device)
            model._model.load_state_dict(model_data["state_dict"])

            self.models.append(model)
