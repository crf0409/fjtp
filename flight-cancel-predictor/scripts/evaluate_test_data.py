#!/usr/bin/env python
"""
在测试数据上评估模型

测试数据格式（JSON lines）:
{"id":..., "segment":"HFE-XIY", ..., "executed": false}

其中 executed=false 表示取消，executed=true 表示执行

使用方法:
    python scripts/evaluate_test_data.py --model models/deep_model.pt --test 测试数据(2).txt

输出格式:
    高/中/低 三档，每档包含样本数、取消数、取消率
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, classification_report

from flight_predictor.ml.registry import ModelRegistry
from flight_predictor.ml import models  # noqa
from flight_predictor.ml.models import deep_calibrated_model  # noqa


# 字段映射（与训练数据保持一致）
FIELD_MAP = {
    "segment": "segment",
    "seatNum": "seatNum",
    "advDays": "advDays",
    "bkdNum": "bkdNum",
    "loadFactor": "loadFactor",
    "tktPrice": "tktPrice",
    "compPrice": "compPrice",
    "priceDiff": "priceDiff",
    "estIncome": "estIncome",
    "estCost": "estCost",
    "estMargContr": "estMargContr",
    "hasPolicy": "hasPolicy",
    "isExclusive": "isExclusive",
    "loadFactorYoY": "loadFactorYoY",
    "loadFactorMoM": "loadFactorMoM",
    "loadFactorT7": "loadFactorT7",
    "loadFactorT15": "loadFactorT15",
    "execRateYoY": "execRateYoY",
    "execRateMoM": "execRateMoM",
    "cancelRateT30": "cancelRateT30",
    "cancelRateYoY": "cancelRateYoY",
}

BASE_FEATS = [
    "seatNum", "advDays", "bkdNum", "loadFactor",
    "tktPrice", "compPrice", "priceDiff", "estIncome",
    "estCost", "estMargContr", "hasPolicy", "isExclusive",
    "loadFactorYoY", "loadFactorMoM", "loadFactorT7",
    "loadFactorT15", "execRateYoY", "execRateMoM",
    "cancelRateT30", "cancelRateYoY"
]


def load_test_data_safe(file_path: str, max_lines: int = None):
    """安全加载测试数据（逐行读取避免内存问题）"""
    records = []

    print(f"读取测试数据: {file_path}")

    # 先判断文件格式
    with open(file_path, 'r', encoding='utf-8') as f:
        first_char = f.read(1)

    if first_char == '[':
        # JSON数组格式 - 流式解析
        import ijson
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for i, record in enumerate(ijson.items(f, 'item')):
                    records.append(record)
                    if max_lines and i >= max_lines - 1:
                        break
                    if (i + 1) % 10000 == 0:
                        print(f"  已读取 {i+1} 条...")
        except ImportError:
            # 如果没有ijson，逐块读取
            print("  警告: 未安装ijson，使用逐行解析...")
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                # 尝试解析整个JSON数组
                all_records = json.loads(content)
                records = all_records[:max_lines] if max_lines else all_records
    else:
        # JSON Lines格式
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                line = line.strip()
                if line:
                    try:
                        record = json.loads(line)
                        records.append(record)
                    except json.JSONDecodeError:
                        continue

                if max_lines and i >= max_lines - 1:
                    break
                if (i + 1) % 10000 == 0:
                    print(f"  已读取 {i+1} 条...")

    print(f"  共读取 {len(records)} 条记录")
    return records


def preprocess_test_records(records, seg_levels):
    """预处理测试记录"""
    df = pd.DataFrame(records)

    # 布尔转换
    df['hasPolicy'] = df['hasPolicy'].map({
        True: 1.0, False: 0.0, 'true': 1.0, 'false': 0.0,
        '有政策': 1.0, '无政策': 0.0, 1: 1.0, 0: 0.0
    }).fillna(0.0)

    df['isExclusive'] = df['isExclusive'].map({
        True: 1.0, False: 0.0, 'true': 1.0, 'false': 0.0,
        '是': 1.0, '否': 0.0, 1: 1.0, 0: 0.0
    }).fillna(0.0)

    # 提取基础特征
    X = pd.DataFrame()
    for feat in BASE_FEATS:
        if feat in df.columns:
            X[feat] = pd.to_numeric(df[feat], errors='coerce').fillna(0.0)
        else:
            X[feat] = 0.0

    # 航段one-hot
    for seg in seg_levels:
        X[f'seg_{seg}'] = (df['segment'].astype(str) == seg).astype(float)

    # 标签: executed=false 表示取消(1), executed=true 表示执行(0)
    if 'executed' in df.columns:
        y = (~df['executed'].astype(bool)).astype(int).values
    else:
        y = None

    return X, y, df


def main():
    parser = argparse.ArgumentParser(description="测试数据评估")
    parser.add_argument("--model", required=True, help="模型文件路径")
    parser.add_argument("--config", default=None, help="配置文件路径（自动推断）")
    parser.add_argument("--test", required=True, help="测试数据文件")
    parser.add_argument("--max-lines", type=int, default=None, help="最大读取行数")
    parser.add_argument("--output", default=None, help="输出结果文件")
    args = parser.parse_args()

    print("=" * 70)
    print("航班取消预测 - 测试数据评估")
    print("=" * 70)

    # 加载配置
    config_path = args.config or Path(args.model).with_suffix('.json')
    if Path(config_path).exists():
        with open(config_path) as f:
            config = json.load(f)
        print(f"\n配置文件: {config_path}")
        model_type = config.get('model_type', 'deep_calibrated')
        features = config.get('features', [])
        high_th = config.get('high_threshold', 0.80)
        low_th = config.get('low_threshold', 0.10)
    else:
        print(f"\n警告: 未找到配置文件 {config_path}，使用默认值")
        model_type = 'deep_calibrated'
        features = []
        high_th = 0.80
        low_th = 0.10

    # 提取seg_levels
    seg_levels = [f.replace('seg_', '') for f in features if f.startswith('seg_')]
    print(f"航段数量: {len(seg_levels)}")

    # 加载模型
    print(f"\n加载模型: {args.model}")
    model = ModelRegistry.get(model_type)
    model._features = features
    model.load(Path(args.model))

    # 加载测试数据
    print()
    records = load_test_data_safe(args.test, args.max_lines)

    # 预处理
    print("\n预处理数据...")
    X, y, df = preprocess_test_records(records, seg_levels)

    # 确保特征对齐
    X = X.reindex(columns=[f for f in features if not f.startswith('seg_')] +
                          [f for f in features if f.startswith('seg_')],
                  fill_value=0.0)

    print(f"特征维度: {X.shape}")

    # 预测
    print("\n进行预测...")
    preds = model.predict(X)
    y_pred_proba = np.array([p.probability for p in preds])

    # 分组
    high_mask = y_pred_proba >= high_th
    low_mask = y_pred_proba <= low_th
    mid_mask = ~high_mask & ~low_mask

    print("\n" + "=" * 70)
    print("预测结果分布")
    print("=" * 70)

    print(f"\n阈值设置:")
    print(f"  高风险: ≥{high_th:.2f}")
    print(f"  低风险: ≤{low_th:.2f}")

    print(f"\n分组数量:")
    print(f"  高风险: {high_mask.sum()} 条")
    print(f"  中风险: {mid_mask.sum()} 条")
    print(f"  低风险: {low_mask.sum()} 条")

    # 如果有真实标签，计算准确率
    if y is not None:
        print("\n" + "=" * 70)
        print("与真实标签对比")
        print("=" * 70)

        total = len(y)
        total_cancel = y.sum()
        total_exec = total - total_cancel
        print(f"\n总样本: {total}")
        print(f"  取消: {total_cancel} ({total_cancel/total*100:.1f}%)")
        print(f"  执行: {total_exec} ({total_exec/total*100:.1f}%)")

        auc = roc_auc_score(y, y_pred_proba)
        print(f"\nAUC: {auc:.4f}")

        print("\n" + "-" * 50)
        print("业务要求验证")
        print("-" * 50)

        for level, mask, name, req in [
            ('high', high_mask, '高风险', '≥90%'),
            ('mid', mid_mask, '中风险', '30%-60%'),
            ('low', low_mask, '低风险', '≤5%')
        ]:
            if mask.sum() > 0:
                cancel_count = y[mask].sum()
                cancel_rate = y[mask].mean()

                if level == 'high':
                    status = '✓' if cancel_rate >= 0.90 else '✗'
                elif level == 'mid':
                    status = '✓' if 0.30 <= cancel_rate <= 0.60 else '✗'
                else:
                    status = '✓' if cancel_rate <= 0.05 else '✗'

                print(f"\n{name} (要求: {req}) {status}:")
                print(f"  样本数: {mask.sum()}")
                print(f"  取消数: {cancel_count}")
                print(f"  执行数: {mask.sum() - cancel_count}")
                print(f"  取消率: {cancel_rate*100:.1f}%")
            else:
                print(f"\n{name}: 无样本")

    # 输出详细结果
    if args.output:
        print(f"\n保存详细结果到: {args.output}")

        df_result = df.copy()
        df_result['predicted_prob'] = y_pred_proba
        df_result['risk_level'] = np.where(
            high_mask, '高',
            np.where(low_mask, '低', '中')
        )

        if args.output.endswith('.json'):
            df_result.to_json(args.output, orient='records', force_ascii=False, indent=2)
        else:
            df_result.to_csv(args.output, index=False, encoding='utf-8-sig')

    # 打印示例
    print("\n" + "=" * 70)
    print("预测示例（每档前5条）")
    print("=" * 70)

    for level, mask, name in [
        ('high', high_mask, '高风险'),
        ('mid', mid_mask, '中风险'),
        ('low', low_mask, '低风险')
    ]:
        print(f"\n--- {name} ---")
        indices = np.where(mask)[0][:5]
        for idx in indices:
            prob = y_pred_proba[idx]
            if 'id' in df.columns:
                id_val = df.iloc[idx]['id']
            else:
                id_val = idx
            segment = df.iloc[idx].get('segment', 'N/A')

            if y is not None:
                actual = '取消' if y[idx] == 1 else '执行'
                print(f"  ID={id_val}, 航段={segment}, 概率={prob*100:.1f}%, 实际={actual}")
            else:
                print(f"  ID={id_val}, 航段={segment}, 概率={prob*100:.1f}%")


if __name__ == "__main__":
    main()
