#!/usr/bin/env python
"""
航班取消预测 - 神经网络方法大全 (多GPU版本)

使用 DataParallel 实现多卡并行训练，大 batch size
"""

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler

warnings.filterwarnings("ignore")

# =========================
# 数据预处理
# =========================
COL_MAP = {
    "预测日期": "cdate", "航班日期": "fdate", "航班号": "fnum",
    "时刻": "depTime", "航段": "segment", "可用座位数": "seatNum",
    "提前天数": "advDays", "已售人数": "bkdNum", "客座率%": "loadFactor",
    "价格": "tktPrice", "价格.1": "compPrice", "价格.2": "priceDiff",
    "预估收入": "estIncome", "预估成本": "estCost", "预估边贡": "estMargContr",
    "政策状态": "hasPolicy", "是否独飞": "isExclusive",
    "同比客座%": "loadFactorYoY", "环比客座%": "loadFactorMoM",
    "历史T-7客座%": "loadFactorT7", "历史T-15客座%": "loadFactorT15",
    "同比执行率%": "execRateYoY", "环比执行率%": "execRateMoM",
    "近30日取消率%": "cancelRateT30", "历史同期取消率%": "cancelRateYoY",
    "是否取消": "label"
}

BASE_FEATS = [
    "seatNum", "advDays", "bkdNum", "loadFactor",
    "tktPrice", "compPrice", "priceDiff", "estIncome",
    "estCost", "estMargContr", "hasPolicy", "isExclusive",
    "loadFactorYoY", "loadFactorMoM", "loadFactorT7",
    "loadFactorT15", "execRateYoY", "execRateMoM",
    "cancelRateT30", "cancelRateYoY"
]


def load_and_preprocess(csv_path: Path):
    """加载并预处理数据"""
    df = pd.read_csv(csv_path, low_memory=False)
    df = df.rename(columns=COL_MAP).copy()

    df["hasPolicy"] = df["hasPolicy"].map({"无政策": False, "有政策": True})
    df["isExclusive"] = df["isExclusive"].map({"否": False, "是": True})
    df["label"] = df["label"].map({"执行": 0, "取消": 1})
    df = df[df["label"].isin([0, 1])].copy()

    seg_levels = sorted(df["segment"].astype(str).unique().tolist())
    for s in seg_levels:
        df[f"seg_{s}"] = (df["segment"].astype(str) == s).astype(int)

    feats = BASE_FEATS + [f"seg_{s}" for s in seg_levels]

    X = df[feats].copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(float)
        elif X[c].dtype == "object":
            X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.fillna(0.0).astype(float)

    y = df["label"].astype(int).values

    return X.values, y, feats, seg_levels


# =========================
# 神经网络模型定义
# =========================

class MLP(nn.Module):
    """基础多层感知机"""
    def __init__(self, input_dim: int, hidden_dims: List[int] = [256, 128, 64]):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev_dim, h), nn.ReLU()])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DeepMLP(nn.Module):
    """带 BatchNorm 和 Dropout 的深层 MLP"""
    def __init__(self, input_dim: int, hidden_dims: List[int] = [512, 256, 128, 64], dropout: float = 0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.net(x))


class ResNetMLP(nn.Module):
    """带残差连接的 MLP"""
    def __init__(self, input_dim: int, hidden_dim: int = 256, num_blocks: int = 6, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)])
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.input_proj(x))
        for block in self.blocks:
            x = block(x)
        return self.output(x).squeeze(-1)


class WideAndDeep(nn.Module):
    """Wide & Deep 模型"""
    def __init__(self, input_dim: int, deep_dims: List[int] = [256, 128, 64]):
        super().__init__()
        self.wide = nn.Linear(input_dim, 1)
        layers = []
        prev_dim = input_dim
        for h in deep_dims:
            layers.extend([nn.Linear(prev_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)])
            prev_dim = h
        self.deep = nn.Sequential(*layers)
        self.deep_out = nn.Linear(prev_dim, 1)

    def forward(self, x):
        return (self.wide(x) + self.deep_out(self.deep(x))).squeeze(-1)


class CrossNetwork(nn.Module):
    def __init__(self, input_dim: int, num_layers: int = 4):
        super().__init__()
        self.num_layers = num_layers
        self.weights = nn.ParameterList([nn.Parameter(torch.randn(input_dim, 1) * 0.01) for _ in range(num_layers)])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(input_dim)) for _ in range(num_layers)])

    def forward(self, x0):
        x = x0
        for i in range(self.num_layers):
            xw = torch.matmul(x, self.weights[i])
            x = x0 * xw + self.biases[i] + x
        return x


class DCN(nn.Module):
    """Deep & Cross Network"""
    def __init__(self, input_dim: int, cross_layers: int = 4, deep_dims: List[int] = [256, 128]):
        super().__init__()
        self.cross_net = CrossNetwork(input_dim, cross_layers)
        layers = []
        prev_dim = input_dim
        for h in deep_dims:
            layers.extend([nn.Linear(prev_dim, h), nn.ReLU(), nn.Dropout(0.2)])
            prev_dim = h
        self.deep = nn.Sequential(*layers)
        self.output = nn.Linear(input_dim + prev_dim, 1)

    def forward(self, x):
        cross_out = self.cross_net(x)
        deep_out = self.deep(x)
        return self.output(torch.cat([cross_out, deep_out], dim=-1)).squeeze(-1)


class TabNetSimple(nn.Module):
    """TabNet 简化版"""
    def __init__(self, input_dim: int, hidden_dim: int = 256, n_steps: int = 4):
        super().__init__()
        self.n_steps = n_steps
        self.bn = nn.BatchNorm1d(input_dim)
        self.feat_transformers = nn.ModuleList([
            nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU())
            for _ in range(n_steps)
        ])
        self.attention = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, input_dim), nn.BatchNorm1d(input_dim))
            for _ in range(n_steps)
        ])
        self.output = nn.Linear(hidden_dim * n_steps, 1)

    def forward(self, x):
        x = self.bn(x)
        outputs = []
        for step in range(self.n_steps):
            h = self.feat_transformers[step](x)
            outputs.append(h)
            if step < self.n_steps - 1:
                mask = torch.softmax(self.attention[step](h), dim=-1)
                x = x * mask
        return self.output(torch.cat(outputs, dim=-1)).squeeze(-1)


class GatedLinearUnit(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim * 2)
        self.output_dim = output_dim

    def forward(self, x):
        h = self.fc(x)
        return h[:, :self.output_dim] * torch.sigmoid(h[:, self.output_dim:])


class GatedMLP(nn.Module):
    """带门控机制的 MLP"""
    def __init__(self, input_dim: int, hidden_dims: List[int] = [256, 128, 64]):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([GatedLinearUnit(prev_dim, h), nn.BatchNorm1d(h), nn.Dropout(0.2)])
            prev_dim = h
        self.net = nn.Sequential(*layers)
        self.output = nn.Linear(prev_dim, 1)

    def forward(self, x):
        return self.output(self.net(x)).squeeze(-1)


class FeatureEmbedding(nn.Module):
    def __init__(self, input_dim: int, embed_dim: int = 32):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Linear(1, embed_dim) for _ in range(input_dim)])
        self.input_dim = input_dim

    def forward(self, x):
        return torch.stack([self.embeddings[i](x[:, i:i+1]) for i in range(self.input_dim)], dim=1)


class AutoInt(nn.Module):
    """AutoInt - 自动特征交互"""
    def __init__(self, input_dim: int, embed_dim: int = 32, num_heads: int = 4, num_layers: int = 3):
        super().__init__()
        self.feature_embedding = FeatureEmbedding(input_dim, embed_dim)
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads, dropout=0.1, batch_first=True)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)])
        self.output = nn.Linear(input_dim * embed_dim, 1)

    def forward(self, x):
        x = self.feature_embedding(x)
        for attn, norm in zip(self.attention_layers, self.norms):
            attn_out, _ = attn(x, x, x)
            x = norm(x + attn_out)
        return self.output(x.flatten(1)).squeeze(-1)


class FTTransformer(nn.Module):
    """Feature Tokenizer + Transformer"""
    def __init__(self, input_dim: int, embed_dim: int = 64, num_heads: int = 8, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.feature_embedding = FeatureEmbedding(input_dim, embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(embed_dim, num_heads, embed_dim * 4, dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        self.output = nn.Linear(embed_dim, 1)

    def forward(self, x):
        x = self.feature_embedding(x)
        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        for layer in self.layers:
            x = layer(x)
        return self.output(x[:, 0]).squeeze(-1)


class SAINT(nn.Module):
    """SAINT-like 模型"""
    def __init__(self, input_dim: int, embed_dim: int = 64, num_heads: int = 8, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.feature_embedding = FeatureEmbedding(input_dim, embed_dim)
        self.col_attention = nn.ModuleList([
            nn.TransformerEncoderLayer(embed_dim, num_heads, embed_dim * 2, dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        self.mlp = nn.Sequential(
            nn.Linear(input_dim * embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        x = self.feature_embedding(x)
        for layer in self.col_attention:
            x = layer(x)
        return self.mlp(x.flatten(1)).squeeze(-1)


class NeuralEnsemble(nn.Module):
    """神经网络集成"""
    def __init__(self, input_dim: int):
        super().__init__()
        self.models = nn.ModuleList([
            MLP(input_dim, [128, 64]),
            DeepMLP(input_dim, [256, 128, 64]),
            ResNetMLP(input_dim, 128, 3),
            WideAndDeep(input_dim, [128, 64]),
            DCN(input_dim, 3, [128, 64]),
        ])
        self.weights = nn.Parameter(torch.ones(len(self.models)) / len(self.models))

    def forward(self, x):
        outputs = torch.stack([m(x) for m in self.models], dim=-1)
        return (outputs * F.softmax(self.weights, dim=0)).sum(dim=-1)


# =========================
# 训练工具
# =========================

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            output = torch.sigmoid(model(X_batch))
            all_preds.extend(output.cpu().numpy())
            all_labels.extend(y_batch.numpy())
    return np.array(all_preds), np.array(all_labels)


def group_analysis(y_true, y_pred, bins, name=""):
    print(f"\n{name}分组概率分析:")
    print(f"  样本总数: {len(y_true)}, 正例(取消): {int(y_true.sum())}, 基准取消率: {y_true.mean()*100:.2f}%")
    results = {}
    for group_name, (lo, hi) in bins.items():
        mask = (y_pred >= lo) & (y_pred <= hi)
        n = int(mask.sum())
        if n == 0:
            print(f"  {group_name}风险 [{lo:.2f},{hi:.2f}]: 0 条")
            results[group_name] = {"n": 0, "cancel_rate": None}
        else:
            y_g = y_true[mask]
            true_rate = float(y_g.mean())
            mean_pred = float(np.mean(y_pred[mask]))
            print(f"  {group_name}风险 [{lo:.2f},{hi:.2f}]: {n} 条, 取消 {int(y_g.sum())} 条, "
                  f"取消率 {true_rate*100:.2f}%, 平均预测 {mean_pred*100:.2f}%")
            results[group_name] = {"n": n, "cancel_rate": true_rate * 100}
    return results


def train_model(model_class, model_kwargs, X_train, y_train, X_val, y_val,
                device, epochs=100, batch_size=2048, lr=1e-3, patience=15, num_gpus=4):
    """训练模型 - 多GPU版本"""
    model = model_class(**model_kwargs)

    # 多GPU并行
    if num_gpus > 1 and torch.cuda.device_count() >= num_gpus:
        print(f"  使用 {num_gpus} 张 GPU 并行训练")
        model = nn.DataParallel(model, device_ids=list(range(num_gpus)))

    model = model.to(device)

    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))

    # 大 batch size，多 workers
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=4, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)

    pos_weight = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_auc = 0
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        preds, labels = evaluate(model, val_loader, device)
        val_auc = roc_auc_score(labels, preds)
        scheduler.step()

        if val_auc > best_auc:
            best_auc = val_auc
            # 保存模型状态（处理 DataParallel）
            state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            best_state = {k: v.cpu().clone() for k, v in state_dict.items()}
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}: loss={train_loss:.4f}, val_auc={val_auc:.4f}, best={best_auc:.4f}")

        if no_improve >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    # 加载最佳模型
    base_model = model.module if hasattr(model, 'module') else model
    base_model.load_state_dict(best_state)

    return model, best_auc


# =========================
# 主函数
# =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/merged.csv")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4096)  # 大 batch
    parser.add_argument("--num_gpus", type=int, default=4)
    args = parser.parse_args()

    project_dir = Path(__file__).parent.parent
    csv_path = project_dir / args.csv
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("航班取消预测 - 神经网络方法大全 (多GPU版本)")
    print("=" * 70)
    print(f"Device: {device}, GPUs: {torch.cuda.device_count()}, Batch Size: {args.batch_size}")

    # 加载数据
    print(f"\n加载数据: {csv_path}")
    X, y, feats, seg_levels = load_and_preprocess(csv_path)
    print(f"  样本数: {len(X)}, 特征数: {len(feats)}, 取消率: {y.mean()*100:.2f}%")

    # 划分数据
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"  训练集: {len(X_train)}, 验证集: {len(X_val)}")

    # 过采样
    ros = RandomOverSampler(random_state=42)
    X_train_os, y_train_os = ros.fit_resample(X_train, y_train)
    print(f"  过采样后: {len(X_train_os)}")

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_os)
    X_val_scaled = scaler.transform(X_val)

    input_dim = X_train_scaled.shape[1]

    # 模型配置 - 更大的模型
    models_config = {
        "1. MLP": (MLP, {"input_dim": input_dim, "hidden_dims": [512, 256, 128]}),
        "2. DeepMLP": (DeepMLP, {"input_dim": input_dim, "hidden_dims": [1024, 512, 256, 128], "dropout": 0.3}),
        "3. ResNetMLP": (ResNetMLP, {"input_dim": input_dim, "hidden_dim": 512, "num_blocks": 8}),
        "4. WideAndDeep": (WideAndDeep, {"input_dim": input_dim, "deep_dims": [512, 256, 128]}),
        "5. DCN": (DCN, {"input_dim": input_dim, "cross_layers": 6, "deep_dims": [512, 256]}),
        "6. TabNetSimple": (TabNetSimple, {"input_dim": input_dim, "hidden_dim": 512, "n_steps": 5}),
        "7. GatedMLP": (GatedMLP, {"input_dim": input_dim, "hidden_dims": [512, 256, 128]}),
        "8. AutoInt": (AutoInt, {"input_dim": input_dim, "embed_dim": 64, "num_heads": 8, "num_layers": 4}),
        "9. FTTransformer": (FTTransformer, {"input_dim": input_dim, "embed_dim": 64, "num_heads": 8, "num_layers": 4}),
        "10. SAINT": (SAINT, {"input_dim": input_dim, "embed_dim": 64, "num_heads": 8, "num_layers": 4}),
        "11. NeuralEnsemble": (NeuralEnsemble, {"input_dim": input_dim}),
    }

    bins = {"低": (0.00, 0.10), "中": (0.30, 0.60), "高": (0.80, 1.00)}
    results = []

    for name, (model_class, model_kwargs) in models_config.items():
        print(f"\n{'='*70}")
        print(f"训练模型: {name}")
        print("=" * 70)

        try:
            model, best_auc = train_model(
                model_class, model_kwargs,
                X_train_scaled, y_train_os,
                X_val_scaled, y_val,
                device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                patience=15,
                num_gpus=args.num_gpus
            )

            val_loader = DataLoader(
                TensorDataset(torch.FloatTensor(X_val_scaled), torch.FloatTensor(y_val)),
                batch_size=args.batch_size
            )
            preds, labels = evaluate(model, val_loader, device)
            val_auc = roc_auc_score(labels, preds)
            print(f"\n验证集 AUC: {val_auc:.4f}")

            group_results = group_analysis(labels, preds, bins, name)

            results.append({
                "model": name,
                "val_auc": val_auc,
                "low_risk_rate": group_results["低"].get("cancel_rate"),
                "mid_risk_rate": group_results["中"].get("cancel_rate"),
                "high_risk_rate": group_results["高"].get("cancel_rate"),
            })

            # 保存模型
            base_model = model.module if hasattr(model, 'module') else model
            model_save_path = project_dir / f"models/nn_{name.split('. ')[1].lower()}.pt"
            torch.save({
                "model_state": base_model.state_dict(),
                "model_class": model_class.__name__,
                "model_kwargs": model_kwargs,
                "scaler_mean": scaler.mean_,
                "scaler_scale": scaler.scale_,
                "features": feats,
                "seg_levels": seg_levels,
            }, model_save_path)
            print(f"模型已保存: {model_save_path}")

        except Exception as e:
            print(f"训练失败: {e}")
            import traceback
            traceback.print_exc()
            results.append({"model": name, "val_auc": None, "error": str(e)})

    # 结果汇总
    print("\n" + "=" * 70)
    print("神经网络方法结果汇总")
    print("=" * 70)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("val_auc", ascending=False, na_position='last')
    print(results_df.to_string(index=False))

    results_path = project_dir / "models/nn_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\n结果已保存: {results_path}")

    best = results_df.iloc[0]
    print(f"\n最佳模型: {best['model']}, AUC: {best['val_auc']:.4f}")


if __name__ == "__main__":
    main()
