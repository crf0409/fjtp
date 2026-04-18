#!/usr/bin/env python
"""
快速训练和测试脚本

一键完成：
1. 加载训练数据
2. 训练深度学习模型
3. 概率校准
4. 阈值优化
5. 在测试数据上验证

使用方法:
    python scripts/quick_train_and_test.py

输出:
    - models/deep_calibrated.pt (模型文件)
    - models/deep_calibrated.json (配置文件)
    - 控制台输出三档验证结果
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# 导入机场映射
try:
    from airport_mapping import CITY_TO_AIRPORTS
except ImportError:
    CITY_TO_AIRPORTS = {}

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent


def convert_chinese_segment_to_code(segment):
    """将中文航段转换为三字码格式"""
    if not segment or not isinstance(segment, str):
        return None
    if "=" in segment:
        parts = segment.split("=")
        if len(parts) == 2:
            dep_city, arr_city = parts
            dep_codes = CITY_TO_AIRPORTS.get(dep_city, [])
            arr_codes = CITY_TO_AIRPORTS.get(arr_city, [])
            if dep_codes and arr_codes:
                return f"{dep_codes[0]}-{arr_codes[0]}"
    return None

# 数据路径
TRAIN_DATA = PROJECT_ROOT / "flight-xgboots" / "merged.csv"
TEST_DATA = PROJECT_ROOT / "测试数据(2).txt"
MODEL_OUTPUT = PROJECT_ROOT / "flight-cancel-predictor" / "models" / "deep_calibrated.pt"

# 字段映射
COL_MAP = {
    "预测日期": "cdate",
    "航班日期": "fdate",
    "航班号": "fnum",
    "时刻": "depTime",
    "航段": "segment",
    "可用座位数": "seatNum",
    "提前天数": "advDays",
    "已售人数": "bkdNum",
    "客座率%": "loadFactor",
    "价格": "tktPrice",
    "价格.1": "compPrice",
    "价格.2": "priceDiff",
    "预估收入": "estIncome",
    "预估成本": "estCost",
    "预估边贡": "estMargContr",
    "政策状态": "hasPolicy",
    "是否独飞": "isExclusive",
    "同比客座%": "loadFactorYoY",
    "环比客座%": "loadFactorMoM",
    "历史T-7客座%": "loadFactorT7",
    "历史T-15客座%": "loadFactorT15",
    "同比执行率%": "execRateYoY",
    "环比执行率%": "execRateMoM",
    "近30日取消率%": "cancelRateT30",
    "历史同期取消率%": "cancelRateYoY",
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

    # 布尔映射
    df["hasPolicy"] = df["hasPolicy"].map({"无政策": 0.0, "有政策": 1.0}).fillna(0.0)
    df["isExclusive"] = df["isExclusive"].map({"否": 0.0, "是": 1.0}).fillna(0.0)

    # 标签
    df["label"] = df["label"].map({"执行": 0, "取消": 1})
    df = df[df["label"].isin([0, 1])].copy()

    # 航段格式转换：中文 -> 三字码
    df["segment_chinese"] = df["segment"].astype(str)
    df["segment_code"] = df["segment_chinese"].apply(convert_chinese_segment_to_code)
    df["segment"] = df["segment_code"].fillna(df["segment_chinese"])

    # 统计转换情况
    converted = df["segment_code"].notna().sum()
    print(f"  航段转换: {converted}/{len(df)} ({converted/len(df)*100:.1f}%)")

    # 航段one-hot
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

    print(f"  样本数: {len(X)}")
    print(f"  特征数: {len(feats)}")
    print(f"  取消率: {y.mean()*100:.2f}%")
    print(f"  航段数: {len(seg_levels)}")

    return X, y, feats, seg_levels


def load_test_data(path, seg_levels, max_lines=50000):
    """安全加载测试数据"""
    print(f"\n加载测试数据: {path}")
    print(f"  最大读取行数: {max_lines}")

    # 直接加载JSON文件
    with open(path, 'r', encoding='utf-8') as f:
        records = json.load(f)

    # 限制最大行数
    if len(records) > max_lines:
        records = records[:max_lines]

    print(f"  共读取 {len(records)} 条记录")

    df = pd.DataFrame(records)

    # 预处理
    df['hasPolicy'] = df['hasPolicy'].map({
        True: 1.0, False: 0.0, 'true': 1.0, 'false': 0.0, 1: 1.0, 0: 0.0
    }).fillna(0.0)
    df['isExclusive'] = df['isExclusive'].map({
        True: 1.0, False: 0.0, 'true': 1.0, 'false': 0.0, 1: 1.0, 0: 0.0
    }).fillna(0.0)

    # 特征
    X = pd.DataFrame()
    for feat in BASE_FEATS:
        if feat in df.columns:
            X[feat] = pd.to_numeric(df[feat], errors='coerce').fillna(0.0)
        else:
            X[feat] = 0.0

    for seg in seg_levels:
        X[f'seg_{seg}'] = (df['segment'].astype(str) == seg).astype(float)

    # 标签
    y = (~df['executed'].astype(bool)).astype(int).values

    return X.values, y, df


def main():
    print("=" * 70)
    print("航班取消预测 - 深度学习模型训练与测试")
    print("=" * 70)

    # ========== 1. 加载训练数据 ==========
    X_full, y_full, feats, seg_levels = load_train_data(TRAIN_DATA)

    # 划分训练/验证集
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X_full.values, y_full, test_size=0.2, random_state=42, stratify=y_full
    )
    print(f"\n训练集: {len(X_train)}, 验证集: {len(X_val)}")

    # 过采样
    from imblearn.over_sampling import RandomOverSampler
    ros = RandomOverSampler(random_state=42)
    X_train_os, y_train_os = ros.fit_resample(X_train, y_train)
    print(f"过采样后: {len(X_train_os)}")

    # ========== 2. 训练模型 ==========
    print("\n" + "=" * 70)
    print("训练深度学习模型")
    print("=" * 70)

    from flight_predictor.ml.models.deep_calibrated_model import DeepCalibratedModel

    model = DeepCalibratedModel(device="cuda:0")
    model._features = feats

    result = model._train(X_train_os, y_train_os, X_val, y_val)

    # ========== 3. 验证集评估 ==========
    print("\n" + "=" * 70)
    print("验证集评估")
    print("=" * 70)

    val_proba = model._predict(X_val)
    val_auc = roc_auc_score(y_val, val_proba)
    print(f"AUC: {val_auc:.4f}")

    high_th = model.high_threshold
    low_th = model.low_threshold

    print(f"\n阈值: 高≥{high_th:.2f}, 低≤{low_th:.2f}")

    # ========== 4. 测试数据评估 ==========
    print("\n" + "=" * 70)
    print("测试数据评估")
    print("=" * 70)

    X_test, y_test, df_test = load_test_data(TEST_DATA, seg_levels, max_lines=50000)

    # 对齐特征
    test_proba = model._predict(X_test)
    test_auc = roc_auc_score(y_test, test_proba)

    print(f"\n测试集 AUC: {test_auc:.4f}")
    print(f"测试集样本: {len(y_test)}, 取消: {y_test.sum()}, 执行: {len(y_test)-y_test.sum()}")

    # 分组评估
    high_mask = test_proba >= high_th
    low_mask = test_proba <= low_th
    mid_mask = ~high_mask & ~low_mask

    print("\n" + "-" * 50)
    print("业务要求验证 (测试集)")
    print("-" * 50)

    results = []
    for level, mask, name, req in [
        ('high', high_mask, '高风险', '≥90%'),
        ('mid', mid_mask, '中风险', '30%-60%'),
        ('low', low_mask, '低风险', '≤5%')
    ]:
        if mask.sum() > 0:
            cancel_count = y_test[mask].sum()
            cancel_rate = y_test[mask].mean()

            if level == 'high':
                ok = cancel_rate >= 0.90
            elif level == 'mid':
                ok = 0.30 <= cancel_rate <= 0.60
            else:
                ok = cancel_rate <= 0.05

            status = '✓ 满足' if ok else '✗ 未满足'

            print(f"\n{name} (要求: {req}) {status}:")
            print(f"  样本数: {mask.sum()}")
            print(f"  取消数: {cancel_count}")
            print(f"  执行数: {mask.sum() - cancel_count}")
            print(f"  取消率: {cancel_rate*100:.1f}%")

            results.append({
                'level': name,
                'requirement': req,
                'count': int(mask.sum()),
                'cancel_count': int(cancel_count),
                'cancel_rate': float(cancel_rate),
                'meets_requirement': ok
            })
        else:
            print(f"\n{name}: 无样本")

    # ========== 5. 保存模型 ==========
    print("\n" + "=" * 70)
    print("保存模型")
    print("=" * 70)

    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    import torch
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
    print(f"模型保存: {MODEL_OUTPUT}")

    config = {
        "model_type": "deep_calibrated",
        "features": feats,
        "seg_levels": seg_levels,
        "high_threshold": high_th,
        "low_threshold": low_th,
        "val_auc": val_auc,
        "test_auc": test_auc,
        "temperature": model.temperature,
        "test_results": results
    }
    config_path = MODEL_OUTPUT.with_suffix('.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"配置保存: {config_path}")

    # ========== 6. 总结 ==========
    print("\n" + "=" * 70)
    print("总结")
    print("=" * 70)

    all_pass = all(r['meets_requirement'] for r in results)
    if all_pass:
        print("\n所有业务要求均满足!")
    else:
        print("\n警告: 部分业务要求未满足")
        print("建议: 调整阈值或增加训练轮数")

    print(f"\n模型配置:")
    print(f"  高风险阈值: {high_th:.2f} (概率 ≥ {high_th*100:.0f}%)")
    print(f"  低风险阈值: {low_th:.2f} (概率 ≤ {low_th*100:.0f}%)")
    print(f"  Temperature: {model.temperature:.4f}")


if __name__ == "__main__":
    main()
