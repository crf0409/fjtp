#!/usr/bin/env python
"""在测试数据上评估已训练的模型"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent
TEST_DATA = PROJECT_ROOT / "测试数据(2).txt"
MODEL_PATH = PROJECT_ROOT / "flight-cancel-predictor" / "models" / "deep_calibrated.pt"
CONFIG_PATH = MODEL_PATH.with_suffix('.json')

BASE_FEATS = [
    "seatNum", "advDays", "bkdNum", "loadFactor",
    "tktPrice", "compPrice", "priceDiff", "estIncome",
    "estCost", "estMargContr", "hasPolicy", "isExclusive",
    "loadFactorYoY", "loadFactorMoM", "loadFactorT7",
    "loadFactorT15", "execRateYoY", "execRateMoM",
    "cancelRateT30", "cancelRateYoY"
]


def load_test_data_streaming(path, seg_levels, max_records=50000):
    """流式加载JSON数组，避免内存问题"""
    print(f"加载测试数据: {path}")

    records = []
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 简单的JSON数组解析
    print("  解析JSON...")
    all_records = json.loads(content)
    records = all_records[:max_records]
    print(f"  读取 {len(records)} 条记录")

    df = pd.DataFrame(records)

    # 特征处理
    X = pd.DataFrame()
    for feat in BASE_FEATS:
        if feat in df.columns:
            X[feat] = pd.to_numeric(df[feat], errors='coerce').fillna(0.0)
        else:
            X[feat] = 0.0

    # 布尔特征转换
    X['hasPolicy'] = df['hasPolicy'].astype(float)
    X['isExclusive'] = df['isExclusive'].astype(float)

    # 航段one-hot
    for seg in seg_levels:
        X[f'seg_{seg}'] = (df['segment'].astype(str) == seg).astype(float)

    # 标签: executed=false -> 取消(1), executed=true -> 执行(0)
    y = (~df['executed'].astype(bool)).astype(int).values

    return X, y, df


def main():
    print("=" * 70)
    print("测试数据评估")
    print("=" * 70)

    # 加载配置
    print(f"\n加载配置: {CONFIG_PATH}")
    with open(CONFIG_PATH) as f:
        config = json.load(f)

    features = config['features']
    seg_levels = config['seg_levels']
    high_th = config['high_threshold']
    low_th = config['low_threshold']

    print(f"  特征数: {len(features)}")
    print(f"  航段数: {len(seg_levels)}")
    print(f"  高风险阈值: ≥{high_th:.2f}")
    print(f"  低风险阈值: ≤{low_th:.2f}")

    # 加载模型
    print(f"\n加载模型: {MODEL_PATH}")
    checkpoint = torch.load(MODEL_PATH, map_location='cuda:0', weights_only=False)

    from flight_predictor.ml.models.deep_calibrated_model import DeepCalibratedNetwork

    model = DeepCalibratedNetwork(
        input_dim=len(features),
        hidden_dim=checkpoint['hidden_dim'],
        num_blocks=checkpoint['num_blocks'],
        dropout=checkpoint['dropout']
    ).cuda()
    model.load_state_dict(checkpoint['model'])
    model.eval()

    mean = checkpoint['mean']
    std = checkpoint['std']
    temperature = checkpoint['temperature']

    # 加载测试数据
    X_test, y_test, df_test = load_test_data_streaming(TEST_DATA, seg_levels, max_records=50000)

    # 对齐特征顺序
    X_test = X_test.reindex(columns=features, fill_value=0.0)

    print(f"\n测试数据:")
    print(f"  样本数: {len(y_test)}")
    print(f"  取消数: {y_test.sum()}")
    print(f"  执行数: {len(y_test) - y_test.sum()}")
    print(f"  取消率: {y_test.mean()*100:.2f}%")

    # 预测
    print("\n进行预测...")
    X_norm = (X_test.values - mean) / std
    X_tensor = torch.FloatTensor(X_norm).cuda()

    with torch.no_grad():
        logits = model.get_logits(X_tensor).cpu().numpy()

    # 应用temperature scaling
    proba = 1 / (1 + np.exp(-logits / temperature))

    # 评估
    auc = roc_auc_score(y_test, proba)
    print(f"\n测试集 AUC: {auc:.4f}")

    # 分组评估
    high_mask = proba >= high_th
    low_mask = proba <= low_th
    mid_mask = ~high_mask & ~low_mask

    print("\n" + "=" * 70)
    print("业务要求验证")
    print("=" * 70)

    results = []
    for level, mask, name, req, check_fn in [
        ('high', high_mask, '高风险', '≥90%', lambda r: r >= 0.90),
        ('mid', mid_mask, '中风险', '30%-60%', lambda r: 0.30 <= r <= 0.60),
        ('low', low_mask, '低风险', '≤5%', lambda r: r <= 0.05)
    ]:
        if mask.sum() > 0:
            cancel_count = y_test[mask].sum()
            cancel_rate = y_test[mask].mean()
            ok = check_fn(cancel_rate)
            status = '✓ 满足' if ok else '✗ 未满足'

            print(f"\n{name} (要求: {req}) {status}:")
            print(f"  样本数: {mask.sum()}")
            print(f"  取消数: {cancel_count}")
            print(f"  执行数: {mask.sum() - cancel_count}")
            print(f"  取消率: {cancel_rate*100:.1f}%")

            # 打印示例
            print(f"  示例 (前3条):")
            indices = np.where(mask)[0][:3]
            for idx in indices:
                p = proba[idx]
                actual = '取消' if y_test[idx] == 1 else '执行'
                seg = df_test.iloc[idx]['segment']
                fnum = df_test.iloc[idx]['fnum']
                print(f"    {fnum} {seg}: 概率={p*100:.1f}%, 实际={actual}")

            results.append({
                'level': name,
                'count': int(mask.sum()),
                'cancel_count': int(cancel_count),
                'cancel_rate': float(cancel_rate),
                'meets_requirement': ok
            })
        else:
            print(f"\n{name}: 无样本")

    # 总结
    print("\n" + "=" * 70)
    print("总结")
    print("=" * 70)

    all_pass = all(r['meets_requirement'] for r in results)
    if all_pass:
        print("\n所有业务要求均满足!")
    else:
        print("\n部分要求未满足，建议:")
        for r in results:
            if not r['meets_requirement']:
                print(f"  - {r['level']}: 当前{r['cancel_rate']*100:.1f}%")

    # 保存详细预测结果
    output_path = PROJECT_ROOT / "flight-cancel-predictor" / "test_predictions.csv"
    df_result = df_test.copy()
    df_result['predicted_prob'] = proba
    df_result['risk_level'] = np.where(
        high_mask, '高',
        np.where(low_mask, '低', '中')
    )
    df_result['actual_label'] = np.where(y_test == 1, '取消', '执行')

    df_result.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n详细结果已保存: {output_path}")


if __name__ == "__main__":
    main()
