#!/usr/bin/env python
"""训练深度学习模型并保存"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import RandomOverSampler
import torch

PROJECT_ROOT = Path(__file__).parent.parent.parent
TRAIN_DATA = PROJECT_ROOT / "flight-xgboots" / "merged.csv"
MODEL_OUTPUT = PROJECT_ROOT / "flight-cancel-predictor" / "models" / "deep_calibrated.pt"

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


def load_train_data(path):
    """加载训练数据"""
    print(f"加载训练数据: {path}")
    df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns=COL_MAP)

    df["hasPolicy"] = df["hasPolicy"].map({"无政策": 0.0, "有政策": 1.0}).fillna(0.0)
    df["isExclusive"] = df["isExclusive"].map({"否": 0.0, "是": 1.0}).fillna(0.0)
    df["label"] = df["label"].map({"执行": 0, "取消": 1})
    df = df[df["label"].isin([0, 1])].copy()

    seg_levels = sorted(df["segment"].astype(str).unique().tolist())

    # 构建one-hot
    seg_df = pd.get_dummies(df["segment"].astype(str), prefix='seg')
    feats = BASE_FEATS + list(seg_df.columns)

    X = df[BASE_FEATS].copy()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.fillna(0.0).astype(float)
    X = pd.concat([X, seg_df], axis=1)

    y = df["label"].astype(int).values

    print(f"  样本数: {len(X)}, 特征数: {len(feats)}, 取消率: {y.mean()*100:.2f}%")
    return X, y, feats, seg_levels


def main():
    print("=" * 70)
    print("深度学习模型训练")
    print("=" * 70)

    # 加载数据
    X_full, y_full, feats, seg_levels = load_train_data(TRAIN_DATA)

    # 划分
    X_train, X_val, y_train, y_val = train_test_split(
        X_full.values, y_full, test_size=0.2, random_state=42, stratify=y_full
    )
    print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}")

    # 过采样
    ros = RandomOverSampler(random_state=42)
    X_train_os, y_train_os = ros.fit_resample(X_train, y_train)
    # 确保是float类型
    X_train_os = X_train_os.astype(np.float32)
    X_val = X_val.astype(np.float32)
    print(f"过采样后: {len(X_train_os)}")

    # 训练
    print("\n开始训练...")
    from flight_predictor.ml.models.deep_calibrated_model import DeepCalibratedModel

    model = DeepCalibratedModel(device="cuda:0")
    model._features = feats

    result = model._train(X_train_os, y_train_os, X_val, y_val)

    # 验证
    val_proba = model._predict(X_val)
    val_auc = roc_auc_score(y_val, val_proba)
    print(f"\n验证集 AUC: {val_auc:.4f}")

    # 保存
    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model": model._model.state_dict(),
        "mean": model._mean,
        "std": model._std,
        "hidden_dim": model.hidden_dim,
        "num_blocks": model.num_blocks,
        "dropout": model.dropout,
        "temperature": model.temperature,
        "high_threshold": model.high_threshold,
        "low_threshold": model.low_threshold,
        "threshold_stats": model.threshold_stats,
    }, MODEL_OUTPUT)
    print(f"\n模型已保存: {MODEL_OUTPUT}")

    config = {
        "model_type": "deep_calibrated",
        "features": feats,
        "seg_levels": seg_levels,
        "high_threshold": model.high_threshold,
        "low_threshold": model.low_threshold,
        "val_auc": val_auc,
        "temperature": model.temperature,
    }
    config_path = MODEL_OUTPUT.with_suffix('.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"配置已保存: {config_path}")


if __name__ == "__main__":
    main()
