#!/usr/bin/env python
"""运行 GPU 加速模型对比实验"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

from flight_predictor.core.config import settings
from flight_predictor.data import get_loader
from flight_predictor.ml.registry import ModelRegistry
from flight_predictor.ml import models  # noqa


def evaluate(y_true, y_pred_proba, threshold=0.5):
    """评估"""
    y_pred = (y_pred_proba >= threshold).astype(int)
    return {
        "AUC": roc_auc_score(y_true, y_pred_proba),
        "Acc": accuracy_score(y_true, y_pred),
        "Prec": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }


def run_experiments(data_path=None, models_to_run=None):
    """运行实验"""
    data_path = data_path or settings.data_path

    print("=" * 50)
    print("航班取消预测 - GPU 加速模型对比")
    print("=" * 50)

    # 加载数据
    print("\n加载数据...")
    loader = get_loader("flight")
    data = loader.load(data_path, test_size=0.2, random_state=42)
    print(f"  训练: {len(data.X_train)}, 验证: {len(data.X_val)}, 特征: {len(data.features)}")

    # 过采样
    print("过采样...")
    from imblearn.over_sampling import RandomOverSampler
    ros = RandomOverSampler(random_state=42)
    X_train_values, y_train = ros.fit_resample(data.X_train.values, data.y_train)
    X_train = pd.DataFrame(X_train_values, columns=data.X_train.columns)
    print(f"  过采样后: {len(X_train)}")

    # 模型
    available = ModelRegistry.list_models()
    print(f"\n可用模型: {available}")

    if models_to_run:
        models_to_run = [m for m in models_to_run if m in available]
    else:
        models_to_run = available

    # 实验
    results = []
    print("\n" + "-" * 50)

    for name in models_to_run:
        print(f"\n>>> {name}")

        try:
            model = ModelRegistry.get(name)

            t0 = time.time()
            train_metrics = model.train(X_train, y_train, data.X_val, data.y_val)
            train_time = time.time() - t0

            t0 = time.time()
            preds = model.predict(data.X_val)
            pred_time = time.time() - t0

            y_prob = np.array([p.probability for p in preds])
            metrics = evaluate(data.y_val, y_prob)

            print(f"    AUC={metrics['AUC']:.4f}, F1={metrics['F1']:.4f}, 训练={train_time:.1f}s")

            results.append({
                "Model": name,
                **{k: round(v, 4) for k, v in metrics.items()},
                "Train(s)": round(train_time, 1),
                "Pred(s)": round(pred_time, 2),
                **{f"_{k}": v for k, v in train_metrics.items()}
            })

        except Exception as e:
            print(f"    错误: {e}")
            import traceback
            traceback.print_exc()

    # 结果
    print("\n" + "=" * 50)
    print("结果汇总")
    print("=" * 50)

    df = pd.DataFrame(results)
    if "AUC" in df.columns:
        df = df.sort_values("AUC", ascending=False)
    print(df[["Model", "AUC", "Acc", "Prec", "Recall", "F1", "Train(s)"]].to_string(index=False))

    # 保存
    out = Path(__file__).parent.parent / "experiment_results.csv"
    df.to_csv(out, index=False)
    print(f"\n已保存: {out}")

    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--data")
    args = parser.parse_args()

    run_experiments(
        data_path=Path(args.data) if args.data else None,
        models_to_run=args.models
    )
