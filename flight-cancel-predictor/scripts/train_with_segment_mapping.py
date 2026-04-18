#!/usr/bin/env python
"""
使用航段映射的完整训练和测试脚本

关键：通过机场三字码到城市名的映射，使测试数据可以使用航段特征
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import RandomOverSampler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

# 导入机场映射
exec(open(Path(__file__).parent.parent / "data" / "airport_mapping.py").read())

PROJECT_ROOT = Path(__file__).parent.parent.parent
TRAIN_DATA = PROJECT_ROOT / "flight-xgboots" / "merged.csv"
TEST_DATA = PROJECT_ROOT / "测试数据(2).txt"
MODEL_OUTPUT = PROJECT_ROOT / "flight-cancel-predictor" / "models" / "segment_aware_model.pt"

COL_MAP = {
    "可用座位数": "seatNum", "提前天数": "advDays", "已售人数": "bkdNum",
    "客座率%": "loadFactor", "价格": "tktPrice", "价格.1": "compPrice",
    "价格.2": "priceDiff", "预估收入": "estIncome", "预估成本": "estCost",
    "预估边贡": "estMargContr", "政策状态": "hasPolicy", "是否独飞": "isExclusive",
    "同比客座%": "loadFactorYoY", "环比客座%": "loadFactorMoM",
    "历史T-7客座%": "loadFactorT7", "历史T-15客座%": "loadFactorT15",
    "同比执行率%": "execRateYoY", "环比执行率%": "execRateMoM",
    "近30日取消率%": "cancelRateT30", "历史同期取消率%": "cancelRateYoY",
    "航段": "segment", "是否取消": "label"
}

BASE_FEATS = [
    "seatNum", "advDays", "bkdNum", "loadFactor",
    "tktPrice", "compPrice", "priceDiff", "estIncome",
    "estCost", "estMargContr", "hasPolicy", "isExclusive",
    "loadFactorYoY", "loadFactorMoM", "loadFactorT7",
    "loadFactorT15", "execRateYoY", "execRateMoM",
    "cancelRateT30", "cancelRateYoY"
]


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        bce = F.binary_cross_entropy(pred, target, reduction='none')
        pt = torch.where(target == 1, pred, 1 - pred)
        alpha_t = torch.where(target == 1, self.alpha, 1 - self.alpha)
        return (alpha_t * (1 - pt) ** self.gamma * bce).mean()


class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.LayerNorm(dim)
        )
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(x + self.dropout(self.block(x)))


class SegmentAwareNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_blocks=4, dropout=0.3):
        super().__init__()
        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Dropout(dropout)
        )
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Dropout(dropout / 2), nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        x = self.input_embed(x)
        for block in self.blocks:
            x = block(x)
        return torch.sigmoid(self.head(x).squeeze(-1))

    def get_logits(self, x):
        x = self.input_embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


def load_train_data():
    """加载训练数据"""
    print(f"加载训练数据: {TRAIN_DATA}")
    df = pd.read_csv(TRAIN_DATA, low_memory=False)

    for cn, en in COL_MAP.items():
        if cn in df.columns:
            df[en] = df[cn]

    df["hasPolicy"] = df["hasPolicy"].map({"无政策": 0.0, "有政策": 1.0}).fillna(0.0)
    df["isExclusive"] = df["isExclusive"].map({"否": 0.0, "是": 1.0}).fillna(0.0)
    df["label"] = df["label"].map({"执行": 0, "取消": 1})
    df = df[df["label"].isin([0, 1])].copy()

    # 航段one-hot
    seg_levels = sorted(df["segment"].astype(str).unique().tolist())

    # 使用pd.concat提高效率
    seg_dummies = pd.get_dummies(df["segment"].astype(str), prefix='seg')

    feats = BASE_FEATS + list(seg_dummies.columns)

    X = df[BASE_FEATS].copy()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.fillna(0.0).astype(np.float32)
    X = pd.concat([X, seg_dummies.astype(np.float32)], axis=1)

    y = df["label"].astype(int).values

    print(f"  样本数: {len(X)}, 特征数: {len(feats)}, 取消率: {y.mean()*100:.2f}%")
    print(f"  航段数: {len(seg_levels)}")

    return X.values, y, feats, seg_levels


def load_test_data(seg_levels):
    """加载测试数据并转换航段"""
    print(f"\n加载测试数据: {TEST_DATA}")
    with open(TEST_DATA, 'r') as f:
        records = json.load(f)
    print(f"  读取 {len(records)} 条记录")

    df = pd.DataFrame(records)

    # 航段转换
    df['segment_city'] = df['segment'].apply(convert_segment)
    converted = df['segment_city'].notna().sum()
    print(f"  航段转换成功: {converted}/{len(df)} ({converted/len(df)*100:.1f}%)")

    # 基础特征
    X = pd.DataFrame()
    for feat in BASE_FEATS:
        if feat in df.columns:
            X[feat] = pd.to_numeric(df[feat], errors='coerce').fillna(0.0)
        else:
            X[feat] = 0.0
    X['hasPolicy'] = df['hasPolicy'].astype(float)
    X['isExclusive'] = df['isExclusive'].astype(float)

    # 航段one-hot（使用训练数据的seg_levels）
    for seg in seg_levels:
        X[f'seg_{seg}'] = (df['segment_city'] == seg).astype(float)

    y = (~df['executed'].astype(bool)).astype(int).values

    return X.values.astype(np.float32), y, df


def find_optimal_thresholds(y_true, y_pred_proba, high_target=0.90, low_target=0.05, min_samples=10):
    """找满足业务要求的最优阈值"""
    best_high_th, best_high_count = 0.99, 0
    for th in np.arange(0.99, 0.30, -0.01):
        mask = y_pred_proba >= th
        if mask.sum() >= min_samples:
            if y_true[mask].mean() >= high_target and mask.sum() > best_high_count:
                best_high_th, best_high_count = th, mask.sum()

    best_low_th, best_low_count = 0.01, 0
    for th in np.arange(0.01, 0.50, 0.01):
        mask = y_pred_proba <= th
        if mask.sum() >= min_samples:
            if y_true[mask].mean() <= low_target and mask.sum() > best_low_count:
                best_low_th, best_low_count = th, mask.sum()

    return best_high_th, best_low_th


def train_model(X_train, y_train, X_val, y_val, device='cuda:0'):
    """训练模型"""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"\n训练设备: {device}")

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    X_train_norm = (X_train - mean) / std

    X_tensor = torch.FloatTensor(X_train_norm).to(device)
    y_tensor = torch.FloatTensor(y_train).to(device)

    weights = np.where(y_train == 1, 1.0 / y_train.sum(), 1.0 / (len(y_train) - y_train.sum()))
    sampler = WeightedRandomSampler(weights, len(weights))
    loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=1024, sampler=sampler)

    X_val_norm = (X_val - mean) / std
    X_val_tensor = torch.FloatTensor(X_val_norm).to(device)

    model = SegmentAwareNetwork(X_train.shape[1], hidden_dim=256, num_blocks=4, dropout=0.3).to(device)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    best_auc, no_improve, best_state = 0, 0, None

    for epoch in range(100):
        model.train()
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_tensor).cpu().numpy()
            auc = roc_auc_score(y_val, val_pred)

        if auc > best_auc:
            best_auc, no_improve = auc, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}: AUC={auc:.4f}, Best={best_auc:.4f}")

        if no_improve >= 10:
            print(f"  早停于 Epoch {epoch+1}")
            break

    if best_state:
        model.load_state_dict(best_state)

    # Temperature Scaling
    print("\n[概率校准]...")
    model.eval()
    with torch.no_grad():
        val_logits = model.get_logits(X_val_tensor).cpu().numpy()

    temperature = nn.Parameter(torch.ones(1, device=device))
    opt_t = torch.optim.LBFGS([temperature], lr=0.01, max_iter=100)
    logits_t = torch.FloatTensor(val_logits).to(device)
    labels_t = torch.FloatTensor(y_val).to(device)

    def closure():
        opt_t.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits_t / temperature, labels_t)
        loss.backward()
        return loss
    opt_t.step(closure)
    temp_val = temperature.item()
    print(f"  Temperature: {temp_val:.4f}")

    calibrated_proba = 1 / (1 + np.exp(-val_logits / temp_val))
    high_th, low_th = find_optimal_thresholds(y_val, calibrated_proba)
    print(f"  阈值: 高≥{high_th:.2f}, 低≤{low_th:.2f}")

    return model, mean, std, temp_val, high_th, low_th, best_auc


def evaluate(y_true, proba, high_th, low_th, label=""):
    """评估并打印结果"""
    high_mask = proba >= high_th
    low_mask = proba <= low_th
    mid_mask = ~high_mask & ~low_mask

    print(f"\n{label} 业务要求验证:")
    results = []
    for name, mask, req, check in [
        ('高风险', high_mask, '≥90%', lambda r: r >= 0.90),
        ('中风险', mid_mask, '30-60%', lambda r: 0.30 <= r <= 0.60),
        ('低风险', low_mask, '≤5%', lambda r: r <= 0.05)
    ]:
        if mask.sum() > 0:
            rate = y_true[mask].mean()
            ok = check(rate)
            status = '✓' if ok else '✗'
            print(f"  {name} {status}: {mask.sum()}条, 取消={int(y_true[mask].sum())}, 取消率={rate*100:.1f}%")
            results.append({'level': name, 'count': int(mask.sum()), 'rate': float(rate), 'ok': ok})
        else:
            print(f"  {name}: 无样本")
    return results


def main():
    print("=" * 70)
    print("带航段映射的深度学习模型训练")
    print("=" * 70)

    # 加载训练数据
    X_full, y_full, feats, seg_levels = load_train_data()

    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=0.2, random_state=42, stratify=y_full
    )
    print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}")

    ros = RandomOverSampler(random_state=42)
    X_train_os, y_train_os = ros.fit_resample(X_train, y_train)
    print(f"过采样后: {len(X_train_os)}")

    # 训练
    print("\n" + "=" * 70)
    print("开始训练")
    print("=" * 70)

    model, mean, std, temperature, high_th, low_th, val_auc = train_model(
        X_train_os.astype(np.float32), y_train_os.astype(np.float32),
        X_val.astype(np.float32), y_val.astype(np.float32)
    )

    # 验证集评估
    print("\n" + "=" * 70)
    print("验证集评估")
    print("=" * 70)
    print(f"AUC: {val_auc:.4f}")

    X_val_norm = (X_val - mean) / std
    with torch.no_grad():
        val_logits = model.get_logits(torch.FloatTensor(X_val_norm).cuda()).cpu().numpy()
    val_proba = 1 / (1 + np.exp(-val_logits / temperature))
    evaluate(y_val, val_proba, high_th, low_th, "验证集")

    # 测试数据
    print("\n" + "=" * 70)
    print("测试数据评估")
    print("=" * 70)

    X_test, y_test, df_test = load_test_data(seg_levels)

    X_test_norm = (X_test - mean) / std
    with torch.no_grad():
        test_logits = model.get_logits(torch.FloatTensor(X_test_norm).cuda()).cpu().numpy()
    test_proba = 1 / (1 + np.exp(-test_logits / temperature))

    test_auc = roc_auc_score(y_test, test_proba)
    print(f"\n测试集 AUC: {test_auc:.4f}")

    results = evaluate(y_test, test_proba, high_th, low_th, "测试集")

    # 保存模型
    print("\n" + "=" * 70)
    print("保存模型")
    print("=" * 70)

    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "mean": mean, "std": std,
        "temperature": temperature,
        "high_threshold": high_th,
        "low_threshold": low_th,
        "features": feats,
        "seg_levels": seg_levels,
        "hidden_dim": 256, "num_blocks": 4, "dropout": 0.3,
    }, MODEL_OUTPUT)
    print(f"模型保存: {MODEL_OUTPUT}")

    config = {
        "features": feats,
        "seg_levels": seg_levels,
        "high_threshold": float(high_th),
        "low_threshold": float(low_th),
        "temperature": float(temperature),
        "val_auc": float(val_auc),
        "test_auc": float(test_auc),
        "test_results": results
    }
    with open(MODEL_OUTPUT.with_suffix('.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"配置保存: {MODEL_OUTPUT.with_suffix('.json')}")


if __name__ == "__main__":
    main()
