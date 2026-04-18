#!/usr/bin/env python
"""
训练深度学习航班取消预测模型

使用方法:
    python scripts/train_deep_model.py --model deep_calibrated

业务目标:
    - 高风险组: 取消率 ≥ 90%
    - 中风险组: 取消率 30%-60%
    - 低风险组: 取消率 ≤ 5%
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

from flight_predictor.core.config import settings
from flight_predictor.data import get_loader
from flight_predictor.ml.registry import ModelRegistry
from flight_predictor.ml import models  # noqa - 注册所有模型
from flight_predictor.ml.models import deep_calibrated_model  # noqa - 注册新模型


def evaluate_business_requirements(y_true, y_pred_proba, high_th, low_th):
    """评估是否满足业务要求"""
    high_mask = y_pred_proba >= high_th
    low_mask = y_pred_proba <= low_th
    mid_mask = ~high_mask & ~low_mask

    results = {}

    if high_mask.sum() > 0:
        results['high'] = {
            'count': int(high_mask.sum()),
            'cancel_count': int(y_true[high_mask].sum()),
            'cancel_rate': float(y_true[high_mask].mean()),
            'meets_requirement': y_true[high_mask].mean() >= 0.90,
            'requirement': '≥90%'
        }

    if mid_mask.sum() > 0:
        mid_rate = y_true[mid_mask].mean()
        results['mid'] = {
            'count': int(mid_mask.sum()),
            'cancel_count': int(y_true[mid_mask].sum()),
            'cancel_rate': float(mid_rate),
            'meets_requirement': 0.30 <= mid_rate <= 0.60,
            'requirement': '30%-60%'
        }

    if low_mask.sum() > 0:
        results['low'] = {
            'count': int(low_mask.sum()),
            'cancel_count': int(y_true[low_mask].sum()),
            'cancel_rate': float(y_true[low_mask].mean()),
            'meets_requirement': y_true[low_mask].mean() <= 0.05,
            'requirement': '≤5%'
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="训练深度学习模型")
    parser.add_argument("--model", default="deep_calibrated",
                        choices=["deep_calibrated", "deep_calibrated_large", "deep_calibrated_ensemble"],
                        help="模型类型")
    parser.add_argument("--data", default=None, help="数据文件路径")
    parser.add_argument("--output", default="models/deep_model.pt", help="模型保存路径")
    parser.add_argument("--device", default="cuda:0", help="设备")
    args = parser.parse_args()

    print("=" * 70)
    print("航班取消预测 - 深度学习模型训练")
    print("=" * 70)

    # 加载数据
    data_path = args.data or settings.data_path
    print(f"\n数据路径: {data_path}")

    loader = get_loader("flight")
    data = loader.load(data_path, test_size=0.2, random_state=42)

    print(f"训练集: {len(data.X_train)} 样本")
    print(f"验证集: {len(data.X_val)} 样本")
    print(f"特征数: {len(data.features)}")
    print(f"训练集取消率: {data.y_train.mean()*100:.2f}%")
    print(f"验证集取消率: {data.y_val.mean()*100:.2f}%")

    # 过采样
    print("\n进行过采样...")
    from imblearn.over_sampling import RandomOverSampler
    ros = RandomOverSampler(random_state=42)
    X_train_os, y_train_os = ros.fit_resample(data.X_train.values, data.y_train)
    print(f"过采样后训练集: {len(X_train_os)} 样本, 取消率: {y_train_os.mean()*100:.2f}%")

    # 创建模型
    print(f"\n创建模型: {args.model}")
    model = ModelRegistry.get(args.model, device=args.device)
    model._features = data.features

    # 训练
    print("\n" + "=" * 70)
    print("开始训练")
    print("=" * 70)

    result = model.train(
        pd.DataFrame(X_train_os, columns=data.features),
        y_train_os,
        data.X_val,
        data.y_val
    )

    # 评估
    print("\n" + "=" * 70)
    print("评估结果")
    print("=" * 70)

    preds = model.predict(data.X_val)
    y_pred_proba = np.array([p.probability for p in preds])
    y_true = data.y_val

    auc = roc_auc_score(y_true, y_pred_proba)
    print(f"\nAUC: {auc:.4f}")

    # 获取阈值
    high_th = getattr(model, 'high_threshold', 0.80)
    low_th = getattr(model, 'low_threshold', 0.10)

    print(f"\n阈值设置:")
    print(f"  高风险: ≥{high_th:.2f}")
    print(f"  低风险: ≤{low_th:.2f}")

    # 业务要求评估
    print("\n" + "-" * 50)
    print("业务要求验证")
    print("-" * 50)

    biz_results = evaluate_business_requirements(y_true, y_pred_proba, high_th, low_th)

    all_pass = True
    for level, stats in biz_results.items():
        level_name = {'high': '高风险', 'mid': '中风险', 'low': '低风险'}[level]
        status = '✓ 满足' if stats['meets_requirement'] else '✗ 未满足'
        all_pass = all_pass and stats['meets_requirement']

        print(f"\n{level_name} (要求: {stats['requirement']}):")
        print(f"  样本数: {stats['count']}")
        print(f"  取消数: {stats['cancel_count']}")
        print(f"  取消率: {stats['cancel_rate']*100:.1f}%")
        print(f"  状态: {status}")

    print("\n" + "-" * 50)
    if all_pass:
        print("所有业务要求均满足!")
    else:
        print("警告: 部分业务要求未满足，请调整模型或阈值")

    # 保存模型
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)
    print(f"\n模型已保存: {output_path}")

    # 保存阈值配置
    import json
    config = {
        'model_type': args.model,
        'high_threshold': high_th,
        'low_threshold': low_th,
        'auc': auc,
        'features': data.features,
        'threshold_stats': getattr(model, 'threshold_stats', {}),
    }
    config_path = output_path.with_suffix('.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"配置已保存: {config_path}")


if __name__ == "__main__":
    main()
