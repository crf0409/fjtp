#!/usr/bin/env python
"""
概率校准分析 - 找到满足业务要求的阈值

业务要求：
- 高风险组：真实取消率 ≥ 90%
- 中风险组：真实取消率 30%-60%
- 低风险组：真实取消率 ≤ 5%
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from flight_predictor.core.config import settings
from flight_predictor.data import get_loader
from flight_predictor.ml.registry import ModelRegistry
from flight_predictor.ml import models  # noqa


def find_thresholds(y_true, y_pred_proba):
    """
    找到满足业务要求的阈值

    Returns:
        (high_threshold, low_threshold, analysis_df)
    """
    # 按预测概率排序
    sorted_indices = np.argsort(y_pred_proba)[::-1]
    y_true_sorted = y_true[sorted_indices]
    y_pred_sorted = y_pred_proba[sorted_indices]

    n = len(y_true)

    # 分析不同阈值下的真实取消率
    results = []

    for threshold in np.arange(0.05, 1.0, 0.01):
        # 高风险：概率 >= threshold
        high_mask = y_pred_proba >= threshold
        if high_mask.sum() > 0:
            high_cancel_rate = y_true[high_mask].mean()
            high_count = high_mask.sum()
        else:
            high_cancel_rate = np.nan
            high_count = 0

        # 低风险：概率 <= (1 - threshold) 或者固定低阈值
        low_threshold_test = 1 - threshold
        low_mask = y_pred_proba <= low_threshold_test
        if low_mask.sum() > 0:
            low_cancel_rate = y_true[low_mask].mean()
            low_count = low_mask.sum()
        else:
            low_cancel_rate = np.nan
            low_count = 0

        results.append({
            'high_threshold': threshold,
            'low_threshold': low_threshold_test,
            'high_count': high_count,
            'high_cancel_rate': high_cancel_rate,
            'low_count': low_count,
            'low_cancel_rate': low_cancel_rate,
        })

    df = pd.DataFrame(results)

    # 找满足条件的阈值
    # 高风险：取消率 >= 90%
    high_valid = df[df['high_cancel_rate'] >= 0.90]
    if len(high_valid) > 0:
        # 选择覆盖最多的（阈值最低的）
        best_high = high_valid.loc[high_valid['high_count'].idxmax()]
        high_threshold = best_high['high_threshold']
    else:
        # 找最接近 90% 的
        high_threshold = df.loc[(df['high_cancel_rate'] - 0.90).abs().idxmin(), 'high_threshold']

    # 低风险：取消率 <= 5%
    # 需要单独计算低阈值
    low_results = []
    for threshold in np.arange(0.01, 0.50, 0.01):
        low_mask = y_pred_proba <= threshold
        if low_mask.sum() > 0:
            low_cancel_rate = y_true[low_mask].mean()
            low_count = low_mask.sum()
            low_results.append({
                'low_threshold': threshold,
                'low_count': low_count,
                'low_cancel_rate': low_cancel_rate,
            })

    low_df = pd.DataFrame(low_results)
    low_valid = low_df[low_df['low_cancel_rate'] <= 0.05]
    if len(low_valid) > 0:
        best_low = low_valid.loc[low_valid['low_count'].idxmax()]
        low_threshold = best_low['low_threshold']
    else:
        low_threshold = low_df.loc[(low_df['low_cancel_rate'] - 0.05).abs().idxmin(), 'low_threshold']

    return high_threshold, low_threshold, df, low_df


def analyze_groups(y_true, y_pred_proba, high_threshold, low_threshold):
    """分析三个分组的实际表现"""

    high_mask = y_pred_proba >= high_threshold
    low_mask = y_pred_proba <= low_threshold
    mid_mask = ~high_mask & ~low_mask

    results = []

    for name, mask in [('高风险', high_mask), ('中风险', mid_mask), ('低风险', low_mask)]:
        if mask.sum() > 0:
            count = mask.sum()
            cancel_count = y_true[mask].sum()
            cancel_rate = y_true[mask].mean()
            avg_prob = y_pred_proba[mask].mean()
            min_prob = y_pred_proba[mask].min()
            max_prob = y_pred_proba[mask].max()
        else:
            count = 0
            cancel_count = 0
            cancel_rate = np.nan
            avg_prob = np.nan
            min_prob = np.nan
            max_prob = np.nan

        results.append({
            '分组': name,
            '样本数': count,
            '取消数': int(cancel_count),
            '执行数': int(count - cancel_count),
            '真实取消率': f'{cancel_rate*100:.2f}%' if not np.isnan(cancel_rate) else 'N/A',
            '平均预测概率': f'{avg_prob*100:.2f}%' if not np.isnan(avg_prob) else 'N/A',
            '概率范围': f'{min_prob*100:.1f}%-{max_prob*100:.1f}%' if not np.isnan(min_prob) else 'N/A',
        })

    return pd.DataFrame(results)


def main():
    print("=" * 60)
    print("航班取消概率校准分析")
    print("=" * 60)
    print("\n业务要求:")
    print("  高风险组：真实取消率 ≥ 90%")
    print("  中风险组：真实取消率 30%-60%")
    print("  低风险组：真实取消率 ≤ 5%")

    # 加载数据
    print("\n加载数据...")
    loader = get_loader("flight")
    data = loader.load(settings.data_path, test_size=0.2, random_state=42)
    print(f"  训练: {len(data.X_train)}, 验证: {len(data.X_val)}")

    # 过采样
    from imblearn.over_sampling import RandomOverSampler
    ros = RandomOverSampler(random_state=42)
    X_train_values, y_train = ros.fit_resample(data.X_train.values, data.y_train)
    X_train = pd.DataFrame(X_train_values, columns=data.X_train.columns)

    # 测试多个模型
    models_to_test = ['xgboost', 'pytorch_mlp_large']

    for model_name in models_to_test:
        print(f"\n{'='*60}")
        print(f"模型: {model_name}")
        print("=" * 60)

        try:
            model = ModelRegistry.get(model_name)
            model.train(X_train, y_train, data.X_val, data.y_val)

            preds = model.predict(data.X_val)
            y_pred_proba = np.array([p.probability for p in preds])
            y_true = data.y_val

            auc = roc_auc_score(y_true, y_pred_proba)
            print(f"\nAUC: {auc:.4f}")
            print(f"验证集: {len(y_true)} 样本, {y_true.sum()} 取消, {len(y_true)-y_true.sum()} 执行")
            print(f"基准取消率: {y_true.mean()*100:.2f}%")

            # 找阈值
            high_th, low_th, high_df, low_df = find_thresholds(y_true, y_pred_proba)

            print(f"\n推荐阈值:")
            print(f"  高风险阈值: {high_th:.2f} (概率 >= {high_th*100:.0f}%)")
            print(f"  低风险阈值: {low_th:.2f} (概率 <= {low_th*100:.0f}%)")

            # 分析分组
            print("\n分组分析:")
            group_df = analyze_groups(y_true, y_pred_proba, high_th, low_th)
            print(group_df.to_string(index=False))

            # 检查是否满足要求
            print("\n是否满足业务要求:")
            high_mask = y_pred_proba >= high_th
            low_mask = y_pred_proba <= low_th
            mid_mask = ~high_mask & ~low_mask

            if high_mask.sum() > 0:
                high_rate = y_true[high_mask].mean()
                print(f"  高风险 ({high_mask.sum()}条): 取消率 {high_rate*100:.1f}% {'✓' if high_rate >= 0.90 else '✗'} (要求≥90%)")

            if mid_mask.sum() > 0:
                mid_rate = y_true[mid_mask].mean()
                print(f"  中风险 ({mid_mask.sum()}条): 取消率 {mid_rate*100:.1f}% {'✓' if 0.30 <= mid_rate <= 0.60 else '✗'} (要求30%-60%)")

            if low_mask.sum() > 0:
                low_rate = y_true[low_mask].mean()
                print(f"  低风险 ({low_mask.sum()}条): 取消率 {low_rate*100:.1f}% {'✓' if low_rate <= 0.05 else '✗'} (要求≤5%)")

            # 保存详细分析
            output_dir = Path(__file__).parent.parent / "analysis"
            output_dir.mkdir(exist_ok=True)

            # 保存阈值分析
            high_df.to_csv(output_dir / f"{model_name}_high_threshold_analysis.csv", index=False)
            low_df.to_csv(output_dir / f"{model_name}_low_threshold_analysis.csv", index=False)

        except Exception as e:
            print(f"  错误: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("分析完成")


if __name__ == "__main__":
    main()
