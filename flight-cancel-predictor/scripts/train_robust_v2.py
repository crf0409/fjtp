#!/usr/bin/env python
"""
航班取消预测 - 鲁棒模型 V2

解决数据漂移问题的策略:
1. 使用滚动窗口特征（只用最近N天数据）
2. 添加近期趋势特征
3. 往返航班联动建模
4. 使用 LightGBM 代替深度学习（对过拟合更鲁棒）
"""

import sys
import json
import warnings
from pathlib import Path
from datetime import timedelta

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
import lightgbm as lgb


def load_data(data_path: str) -> pd.DataFrame:
    """加载数据"""
    print("加载数据...")
    df = pd.read_csv(data_path, low_memory=False)
    df = df[df['航班日期'] != '航班日期']
    df['航班日期'] = pd.to_datetime(df['航班日期'], errors='coerce')
    df['预测日期'] = pd.to_datetime(df['预测日期'], errors='coerce')
    df = df.dropna(subset=['航班日期'])

    df['hasPolicy'] = df['政策状态'].map({'无政策': 0, '有政策': 1}).fillna(0)
    df['isExclusive'] = df['是否独飞'].map({'否': 0, '是': 1}).fillna(0)
    df['label'] = df['是否取消'].map({'执行': 0, '取消': 1})
    df = df[df['label'].isin([0, 1])].copy()

    # 提取航班号信息
    df['fnum_prefix'] = df['航班号'].str.extract(r'^([A-Z0-9]+[A-Z])', expand=False)
    df['fnum_num'] = df['航班号'].str.extract(r'(\d+)$', expand=False).astype(float)

    print(f"  总样本数: {len(df)}")
    return df


def compute_rolling_features(df: pd.DataFrame, window_days: int = 14) -> pd.DataFrame:
    """
    计算滚动窗口特征（每一行只使用该日期之前的数据）
    """
    print(f"计算滚动窗口特征 (window={window_days}天)...")
    df = df.copy()
    df = df.sort_values(['航班号', '航班日期', '预测日期'])

    # 初始化新特征列
    df['rolling_cancel_rate'] = 0.5
    df['rolling_exec_count'] = 0
    df['rolling_cancel_count'] = 0
    df['recent_trend'] = 0  # 近期趋势：正=取消增加，负=执行增加
    df['paired_rolling_cancel_rate'] = 0.5

    # 计算配对航班号
    df['paired_fnum'] = np.where(
        df['fnum_num'] % 2 == 1,
        df['fnum_prefix'] + (df['fnum_num'] + 1).astype(int).astype(str),
        df['fnum_prefix'] + (df['fnum_num'] - 1).astype(int).astype(str)
    )

    # 按航班号分组计算滚动特征
    results = []

    for fnum, group in df.groupby('航班号'):
        group = group.sort_values('航班日期')

        for idx, row in group.iterrows():
            current_date = row['航班日期']
            window_start = current_date - timedelta(days=window_days)

            # 历史窗口（不包含当天）
            history = group[(group['航班日期'] >= window_start) & (group['航班日期'] < current_date)]

            if len(history) > 0:
                cancel_rate = history['label'].mean()
                exec_count = (history['label'] == 0).sum()
                cancel_count = (history['label'] == 1).sum()

                # 计算趋势：比较前半窗口和后半窗口
                mid_date = window_start + timedelta(days=window_days // 2)
                first_half = history[history['航班日期'] < mid_date]
                second_half = history[history['航班日期'] >= mid_date]

                if len(first_half) > 0 and len(second_half) > 0:
                    trend = second_half['label'].mean() - first_half['label'].mean()
                else:
                    trend = 0

                df.at[idx, 'rolling_cancel_rate'] = cancel_rate
                df.at[idx, 'rolling_exec_count'] = exec_count
                df.at[idx, 'rolling_cancel_count'] = cancel_count
                df.at[idx, 'recent_trend'] = trend

    # 计算配对航班的滚动取消率
    paired_rates = df.groupby(['航班号', '航班日期'])['rolling_cancel_rate'].first().reset_index()
    paired_rates.columns = ['paired_fnum', '航班日期', 'paired_rolling_cancel_rate']

    df = df.merge(paired_rates, on=['paired_fnum', '航班日期'], how='left', suffixes=('', '_paired'))
    df['paired_rolling_cancel_rate'] = df['paired_rolling_cancel_rate_paired'].fillna(0.5)
    df = df.drop(columns=['paired_rolling_cancel_rate_paired'], errors='ignore')

    return df


def compute_route_features(df: pd.DataFrame) -> pd.DataFrame:
    """计算航段级别特征"""
    print("计算航段特征...")
    df = df.copy()

    # 航段历史取消率
    route_stats = df.groupby('航段')['label'].agg(['count', 'mean']).reset_index()
    route_stats.columns = ['航段', 'route_sample_count', 'route_cancel_rate']
    df = df.merge(route_stats, on='航段', how='left')
    df['route_cancel_rate'] = df['route_cancel_rate'].fillna(df['label'].mean())

    return df


def prepare_features(df: pd.DataFrame) -> tuple:
    """准备特征矩阵"""
    print("准备特征矩阵...")

    # 数值列映射
    col_mapping = {
        '可用座位数': 'seatNum', '提前天数': 'advDays', '已售人数': 'bkdNum',
        '客座率%': 'loadFactor', '价格': 'tktPrice', '价格.1': 'compPrice',
        '价格.2': 'priceDiff', '预估收入': 'estIncome', '预估成本': 'estCost',
        '预估边贡': 'estMargContr', '同比客座%': 'loadFactorYoY',
        '环比客座%': 'loadFactorMoM', '历史T-7客座%': 'loadFactorT7',
        '历史T-15客座%': 'loadFactorT15', '同比执行率%': 'execRateYoY',
        '环比执行率%': 'execRateMoM', '近30日取消率%': 'cancelRateT30',
        '历史同期取消率%': 'cancelRateYoY'
    }

    for cn, en in col_mapping.items():
        if cn in df.columns:
            df[en] = pd.to_numeric(df[cn], errors='coerce')

    # 基础特征
    base_features = [
        'seatNum', 'advDays', 'bkdNum', 'loadFactor',
        'tktPrice', 'compPrice', 'priceDiff', 'estIncome',
        'estCost', 'estMargContr', 'hasPolicy', 'isExclusive',
        'loadFactorYoY', 'loadFactorMoM', 'loadFactorT7',
        'loadFactorT15', 'execRateYoY', 'execRateMoM',
        'cancelRateT30', 'cancelRateYoY'
    ]

    # 滚动窗口特征
    rolling_features = [
        'rolling_cancel_rate', 'rolling_exec_count', 'rolling_cancel_count',
        'recent_trend', 'paired_rolling_cancel_rate'
    ]

    # 航段特征
    route_features = ['route_cancel_rate']

    # 提取时间特征
    df['dep_hour'] = df['时刻'].apply(lambda x: int(x.split(':')[0]) if isinstance(x, str) and ':' in x else 12)
    df['day_of_week'] = df['航班日期'].dt.dayofweek

    time_features = ['dep_hour', 'day_of_week']

    # 航段 one-hot (限制数量避免过拟合)
    top_routes = df['航段'].value_counts().head(100).index.tolist()
    for route in top_routes:
        df[f'route_{route}'] = (df['航段'] == route).astype(int)
    route_onehot = [f'route_{r}' for r in top_routes]

    # 完整特征
    all_features = base_features + rolling_features + route_features + time_features + route_onehot

    # 准备特征矩阵
    X = df[all_features].copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(float)
        elif X[c].dtype == 'object':
            X[c] = pd.to_numeric(X[c], errors='coerce')
    X = X.fillna(0.0).astype(float)

    y = df['label'].values

    print(f"  基础特征: {len(base_features)}")
    print(f"  滚动特征: {len(rolling_features)}")
    print(f"  航段特征: {len(route_features)}")
    print(f"  时间特征: {len(time_features)}")
    print(f"  航段One-hot: {len(route_onehot)}")
    print(f"  总特征: {len(all_features)}")

    return X, y, all_features


def train_lgb_model(X_train, y_train, X_val, y_val, features):
    """训练 LightGBM 模型"""
    print("\n训练 LightGBM 模型...")

    # 计算类别权重
    scale_pos_weight = (1 - y_train.mean()) / y_train.mean()

    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'scale_pos_weight': scale_pos_weight,
        'min_child_samples': 20,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'verbose': -1,
        'n_jobs': -1,
    }

    train_data = lgb.Dataset(X_train, label=y_train, feature_name=features)
    val_data = lgb.Dataset(X_val, label=y_val, feature_name=features, reference=train_data)

    model = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'valid'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30),
            lgb.log_evaluation(period=50)
        ]
    )

    return model


def evaluate_model(y_true, y_proba, high_th, low_th, name=""):
    """评估模型"""
    print(f"\n{name}评估结果:")

    auc = roc_auc_score(y_true, y_proba)
    y_pred = (y_proba >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)

    print(f"  AUC: {auc:.4f}")
    print(f"  Accuracy: {acc:.4f}")

    # 分组评估
    high_mask = y_proba >= high_th
    low_mask = y_proba <= low_th
    mid_mask = ~high_mask & ~low_mask

    print(f"\n  分组评估 (高≥{high_th:.2f}, 低≤{low_th:.2f}):")

    results = {}
    for name, mask in [('高风险', high_mask), ('中风险', mid_mask), ('低风险', low_mask)]:
        if mask.sum() > 0:
            cancel_rate = y_true[mask].mean() * 100
            count = mask.sum()
            print(f"    {name}: {count} 条, 取消率 {cancel_rate:.1f}%")
            results[name] = {'count': count, 'cancel_rate': cancel_rate}

    return {'auc': auc, 'accuracy': acc, 'groups': results}


def main():
    print("=" * 70)
    print("航班取消预测 - 鲁棒模型 V2 (解决数据漂移)")
    print("=" * 70)

    project_dir = Path(__file__).parent.parent
    data_path = project_dir / "data" / "merged.csv"

    # 1. 加载数据
    df = load_data(str(data_path))

    # 2. 按时间划分（模拟真实场景）
    print("\n按时间划分数据...")
    cutoff_date = df['航班日期'].quantile(0.8)
    train_df = df[df['航班日期'] <= cutoff_date].copy()
    test_df = df[df['航班日期'] > cutoff_date].copy()
    print(f"  训练集: {len(train_df)} ({train_df['航班日期'].min().date()} ~ {train_df['航班日期'].max().date()})")
    print(f"  测试集: {len(test_df)} ({test_df['航班日期'].min().date()} ~ {test_df['航班日期'].max().date()})")

    # 3. 计算滚动窗口特征
    train_df = compute_rolling_features(train_df, window_days=14)
    test_df = compute_rolling_features(test_df, window_days=14)

    # 4. 计算航段特征（仅使用训练数据）
    route_stats = train_df.groupby('航段')['label'].mean().to_dict()
    train_df['route_cancel_rate'] = train_df['航段'].map(route_stats).fillna(train_df['label'].mean())
    test_df['route_cancel_rate'] = test_df['航段'].map(route_stats).fillna(train_df['label'].mean())

    # 5. 准备特征
    X_train_full, y_train_full, features = prepare_features(train_df)
    X_test, y_test, _ = prepare_features(test_df)

    # 确保测试集特征与训练集一致
    for f in features:
        if f not in X_test.columns:
            X_test[f] = 0
    X_test = X_test[features]

    # 6. 划分验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full.values, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )
    print(f"\n训练: {len(X_train)}, 验证: {len(X_val)}, 测试: {len(X_test)}")

    # 7. 训练模型
    model = train_lgb_model(X_train, y_train, X_val, y_val, features)

    # 8. 预测
    val_proba = model.predict(X_val)
    test_proba = model.predict(X_test.values)

    # 9. 确定阈值
    # 基于验证集动态确定阈值
    high_th = np.percentile(val_proba, 90)  # 前10%为高风险
    low_th = np.percentile(val_proba, 50)   # 后50%为低风险
    print(f"\n阈值: 高≥{high_th:.3f}, 低≤{low_th:.3f}")

    # 10. 评估
    print("\n" + "=" * 70)
    val_metrics = evaluate_model(y_val, val_proba, high_th, low_th, "验证集")

    print("\n" + "=" * 70)
    test_metrics = evaluate_model(y_test, test_proba, high_th, low_th, "测试集")

    # 11. 特征重要性
    print("\n" + "=" * 70)
    print("特征重要性 Top 20")
    print("=" * 70)
    importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    print(importance.head(20).to_string())

    # 12. 保存结果
    model_dir = project_dir / "models"
    model_dir.mkdir(exist_ok=True)

    model.save_model(str(model_dir / "robust_lgb_v2.txt"))

    # 保存测试预测
    test_df_out = test_df[['预测日期', '航班日期', '航班号', '时刻', '航段']].copy()
    test_df_out['predicted_prob'] = test_proba
    test_df_out['risk_level'] = np.where(test_proba >= high_th, '高',
                                          np.where(test_proba <= low_th, '低', '中'))
    test_df_out['actual_label'] = test_df['label'].map({0: '执行', 1: '取消'})
    test_df_out.to_csv(project_dir / "test_predictions_robust_v2.csv", index=False)

    # 保存配置
    config = {
        'model_type': 'lightgbm_robust_v2',
        'features': features,
        'high_threshold': float(high_th),
        'low_threshold': float(low_th),
        'val_auc': float(val_metrics['auc']),
        'test_auc': float(test_metrics['auc']),
        'window_days': 14,
    }
    with open(model_dir / "robust_lgb_v2.json", 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("完成!")
    print("=" * 70)
    print(f"\n对比:")
    print(f"  验证集 AUC: {val_metrics['auc']:.4f}")
    print(f"  测试集 AUC: {test_metrics['auc']:.4f}")
    print(f"  泛化差距: {val_metrics['auc'] - test_metrics['auc']:.4f}")


if __name__ == "__main__":
    main()
