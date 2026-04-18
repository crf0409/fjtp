#!/usr/bin/env python
"""
参考 flight-xgboots 的方法训练 XGBoost 模型
添加业务特征，在测试集上评估泛化效果
"""

import json
import warnings
from pathlib import Path
from datetime import timedelta

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import RandomOverSampler

# ============================================================================
# 配置
# ============================================================================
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

# 业务特征
BUSINESS_FEATS = [
    "flight_exec_rate",      # 航班号历史执行率
    "route_exec_rate",       # 航段历史执行率
    "paired_exec_rate",      # 配对航班历史执行率
    "is_time_changed",       # 时刻是否调整
    "recent_cancel_rate",    # 近7天取消率
]


def load_data(path):
    """加载并预处理数据"""
    print("加载数据...")
    df = pd.read_csv(path, low_memory=False)
    df = df[df['航班日期'] != '航班日期']
    df = df.rename(columns=COL_MAP)
    df['fdate'] = pd.to_datetime(df['fdate'], errors='coerce')
    df = df.dropna(subset=['fdate'])

    df['hasPolicy'] = df['hasPolicy'].map({'无政策': False, '有政策': True})
    df['isExclusive'] = df['isExclusive'].map({'否': False, '是': True})
    df['label'] = df['label'].map({'执行': 0, '取消': 1})
    df = df[df['label'].isin([0, 1])].copy()

    # 提取航班号信息
    df['fnum_prefix'] = df['fnum'].str.extract(r'^([A-Z0-9]+[A-Z])', expand=False)
    df['fnum_num'] = df['fnum'].str.extract(r'(\d+)$', expand=False).astype(float)

    print(f"  样本数: {len(df)}, 取消率: {df['label'].mean()*100:.2f}%")
    return df


def compute_historical_features(train_df, target_df, lookback_days=None):
    """
    基于训练数据计算历史统计特征
    如果 lookback_days 指定，只使用最近N天的数据
    """
    # 如果需要滚动窗口
    if lookback_days and 'fdate' in train_df.columns:
        max_date = train_df['fdate'].max()
        cutoff = max_date - timedelta(days=lookback_days)
        train_df = train_df[train_df['fdate'] >= cutoff]

    # 1. 航班号历史执行率
    flight_stats = train_df.groupby('fnum')['label'].agg(['count', 'mean']).reset_index()
    flight_stats.columns = ['fnum', 'flight_count', 'flight_cancel_rate']
    flight_stats['flight_exec_rate'] = 1 - flight_stats['flight_cancel_rate']

    # 2. 航段历史执行率
    route_stats = train_df.groupby('segment')['label'].agg(['count', 'mean']).reset_index()
    route_stats.columns = ['segment', 'route_count', 'route_cancel_rate']
    route_stats['route_exec_rate'] = 1 - route_stats['route_cancel_rate']

    # 3. 航班主要时刻
    main_time = train_df.groupby('fnum')['depTime'].agg(
        lambda x: x.value_counts().index[0] if len(x) > 0 else None
    ).to_dict()

    # 4. 配对航班（航班号+1/-1）执行率
    flight_exec = flight_stats.set_index('fnum')['flight_exec_rate'].to_dict()

    # 应用到目标数据
    target_df = target_df.copy()

    # 航班执行率
    target_df = target_df.merge(
        flight_stats[['fnum', 'flight_exec_rate']], on='fnum', how='left'
    )
    target_df['flight_exec_rate'] = target_df['flight_exec_rate'].fillna(0.5)

    # 航段执行率
    target_df = target_df.merge(
        route_stats[['segment', 'route_exec_rate']], on='segment', how='left'
    )
    target_df['route_exec_rate'] = target_df['route_exec_rate'].fillna(0.5)

    # 时刻是否调整
    target_df['main_time'] = target_df['fnum'].map(main_time)
    target_df['is_time_changed'] = (target_df['depTime'] != target_df['main_time']).astype(int)

    # 配对航班执行率
    target_df['paired_fnum'] = np.where(
        target_df['fnum_num'] % 2 == 1,
        target_df['fnum_prefix'] + (target_df['fnum_num'] + 1).astype(int).astype(str),
        target_df['fnum_prefix'] + (target_df['fnum_num'] - 1).astype(int).astype(str)
    )
    target_df['paired_exec_rate'] = target_df['paired_fnum'].map(flight_exec).fillna(0.5)

    # 近7天取消率（简化：使用整体统计）
    recent_cancel = train_df['label'].mean()
    target_df['recent_cancel_rate'] = recent_cancel

    return target_df


def prepare_features(df, seg_levels=None):
    """准备特征矩阵"""
    df = df.copy()

    # 航段 one-hot
    if seg_levels is None:
        seg_levels = sorted(df['segment'].astype(str).unique().tolist())

    for s in seg_levels:
        df[f'seg_{s}'] = (df['segment'].astype(str) == s).astype(int)

    # 特征列表
    seg_feats = [f'seg_{s}' for s in seg_levels]
    all_feats = BASE_FEATS + BUSINESS_FEATS + seg_feats

    # 确保所有特征列存在
    for f in all_feats:
        if f not in df.columns:
            df[f] = 0

    # 准备特征矩阵
    X = df[all_feats].copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(float)
        elif X[c].dtype == 'object':
            X[c] = pd.to_numeric(X[c], errors='coerce')
    X = X.fillna(0.0).astype(float)

    y = df['label'].values if 'label' in df.columns else None

    return X, y, all_feats, seg_levels


def evaluate_groups(y_true, y_pred, bins):
    """分组评估"""
    results = []
    for name, (lo, hi) in bins.items():
        mask = (y_pred >= lo) & (y_pred <= hi)
        n = mask.sum()
        if n > 0:
            cancel_rate = y_true[mask].mean() * 100
            results.append({
                'group': name, 'range': f'[{lo:.2f},{hi:.2f}]',
                'count': n, 'cancel_rate': cancel_rate
            })
        else:
            results.append({
                'group': name, 'range': f'[{lo:.2f},{hi:.2f}]',
                'count': 0, 'cancel_rate': None
            })
    return results


def main():
    print("=" * 70)
    print("航班取消预测 - XGBoost V2 (参考 flight-xgboots + 业务特征)")
    print("=" * 70)

    project_dir = Path(__file__).parent.parent
    data_path = project_dir / "data" / "merged.csv"

    # 1. 加载数据
    df = load_data(str(data_path))

    # 2. 按时间划分训练集和测试集
    print("\n按时间划分数据...")
    cutoff_date = df['fdate'].quantile(0.8)
    train_df = df[df['fdate'] <= cutoff_date].copy()
    test_df = df[df['fdate'] > cutoff_date].copy()
    print(f"  训练集: {len(train_df)} ({train_df['fdate'].min().date()} ~ {train_df['fdate'].max().date()})")
    print(f"  测试集: {len(test_df)} ({test_df['fdate'].min().date()} ~ {test_df['fdate'].max().date()})")

    # 3. 计算历史特征（使用训练数据）
    print("\n计算历史特征...")
    train_df = compute_historical_features(train_df, train_df)
    test_df = compute_historical_features(train_df, test_df)  # 测试集使用训练集的历史

    # 4. 准备特征
    print("\n准备特征...")
    X_train_full, y_train_full, feats, seg_levels = prepare_features(train_df)
    X_test, y_test, _, _ = prepare_features(test_df, seg_levels)

    print(f"  基础特征: {len(BASE_FEATS)}")
    print(f"  业务特征: {len(BUSINESS_FEATS)}")
    print(f"  航段特征: {len(seg_levels)}")
    print(f"  总特征: {len(feats)}")

    # 5. 划分训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full.values, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )
    print(f"\n训练: {len(X_train)}, 验证: {len(X_val)}, 测试: {len(X_test)}")

    # 6. 过采样
    print("\n过采样...")
    ros = RandomOverSampler(random_state=42)
    X_train_os, y_train_os = ros.fit_resample(X_train, y_train)
    print(f"  过采样后: {len(X_train_os)}, 取消率: {y_train_os.mean()*100:.1f}%")

    # 7. 训练 XGBoost（参考 flight-xgboots 参数）
    print("\n训练 XGBoost...")
    vc = pd.Series(y_train_os).value_counts()
    scale = float(vc.get(0, 1) / max(vc.get(1, 1), 1))

    params = {
        "max_depth": 4,  # 稍微增加深度以利用业务特征
        "eta": 0.1,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "scale_pos_weight": scale / 6,  # 参考 flight-xgboots
    }

    dtrain = xgb.DMatrix(X_train_os, label=y_train_os, feature_names=feats)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feats)
    dtest = xgb.DMatrix(X_test.values, label=y_test, feature_names=feats)

    booster = xgb.train(
        params, dtrain,
        num_boost_round=500,
        evals=[(dval, "valid")],
        early_stopping_rounds=20,
        verbose_eval=50
    )

    # 8. 预测
    val_pred = booster.predict(dval, iteration_range=(0, booster.best_iteration + 1))
    test_pred = booster.predict(dtest, iteration_range=(0, booster.best_iteration + 1))

    # 9. 评估
    val_auc = roc_auc_score(y_val, val_pred)
    test_auc = roc_auc_score(y_test, test_pred)

    print("\n" + "=" * 70)
    print("评估结果")
    print("=" * 70)
    print(f"\n验证集 AUC: {val_auc:.4f}")
    print(f"测试集 AUC: {test_auc:.4f}")
    print(f"泛化差距: {val_auc - test_auc:.4f}")

    # 分组评估（使用 flight-xgboots 的阈值）
    bins = {
        "低": (0.00, 0.10),
        "中": (0.30, 0.60),
        "高": (0.80, 1.00),
    }

    print("\n" + "-" * 50)
    print("验证集分组分析")
    print("-" * 50)
    val_groups = evaluate_groups(y_val, val_pred, bins)
    for g in val_groups:
        rate = f"{g['cancel_rate']:.2f}%" if g['cancel_rate'] is not None else "N/A"
        print(f"  {g['group']}风险 {g['range']}: {g['count']} 条, 取消率 {rate}")

    print("\n" + "-" * 50)
    print("测试集分组分析 (关键！模拟未来数据)")
    print("-" * 50)
    test_groups = evaluate_groups(y_test, test_pred, bins)
    for g in test_groups:
        rate = f"{g['cancel_rate']:.2f}%" if g['cancel_rate'] is not None else "N/A"
        print(f"  {g['group']}风险 {g['range']}: {g['count']} 条, 取消率 {rate}")

    # 10. 特征重要性
    print("\n" + "-" * 50)
    print("特征重要性 Top 15")
    print("-" * 50)
    importance = booster.get_score(importance_type='gain')
    importance_df = pd.DataFrame([
        {'feature': k, 'importance': v}
        for k, v in sorted(importance.items(), key=lambda x: -x[1])
    ])
    print(importance_df.head(15).to_string())

    # 11. 保存模型和结果
    model_dir = project_dir / "models"
    model_dir.mkdir(exist_ok=True)

    booster.save_model(str(model_dir / "xgb_v2.json"))

    meta = {
        "features": feats,
        "seg_levels": seg_levels,
        "val_auc": float(val_auc),
        "test_auc": float(test_auc),
        "best_iteration": booster.best_iteration,
    }
    with open(model_dir / "xgb_v2_meta.json", 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # 保存测试预测
    test_out = test_df[['cdate', 'fdate', 'fnum', 'depTime', 'segment']].copy()
    test_out['predicted_prob'] = test_pred
    test_out['risk_level'] = np.where(test_pred >= 0.80, '高',
                                       np.where(test_pred <= 0.10, '低', '中'))
    test_out['actual_label'] = test_df['label'].map({0: '执行', 1: '取消'})
    test_out.to_csv(project_dir / "test_predictions_xgb_v2.csv", index=False)

    print("\n" + "=" * 70)
    print("完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
