#!/usr/bin/env python
"""
航班取消预测 - 使用业务特征训练模型

新增特征:
1. 时刻调整特征: is_time_changed, time_diff_minutes
2. 往返航班特征: paired_flight_cancel_rate
3. 航线稳定性特征: route_exec_rate, flight_exec_rate
4. 航班成熟度特征: is_new_flight, flight_history_days
"""

import sys
import json
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
from imblearn.over_sampling import RandomOverSampler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================================
# 1. 特征工程
# ============================================================================

def load_and_prepare_data(data_path: str) -> pd.DataFrame:
    """加载并准备数据"""
    print("加载数据...")
    df = pd.read_csv(data_path, low_memory=False)

    # 过滤标题行
    df = df[df['航班日期'] != '航班日期']

    # 日期转换
    df['航班日期'] = pd.to_datetime(df['航班日期'], errors='coerce')
    df['预测日期'] = pd.to_datetime(df['预测日期'], errors='coerce')
    df = df.dropna(subset=['航班日期'])

    # 布尔字段映射
    df['hasPolicy'] = df['政策状态'].map({'无政策': 0, '有政策': 1}).fillna(0)
    df['isExclusive'] = df['是否独飞'].map({'否': 0, '是': 1}).fillna(0)

    # 标签映射
    df['label'] = df['是否取消'].map({'执行': 0, '取消': 1})
    df = df[df['label'].isin([0, 1])].copy()

    print(f"  总样本数: {len(df)}")
    print(f"  日期范围: {df['航班日期'].min().date()} ~ {df['航班日期'].max().date()}")
    print(f"  取消率: {df['label'].mean()*100:.2f}%")

    return df


def compute_historical_stats(df: pd.DataFrame) -> dict:
    """计算历史统计数据"""
    print("计算历史统计...")

    stats = {}

    # 1. 每个航班号的主要起飞时刻
    flight_main_time = df.groupby('航班号')['时刻'].agg(
        lambda x: x.value_counts().index[0] if len(x) > 0 else None
    ).to_dict()
    stats['flight_main_time'] = flight_main_time

    # 2. 每个航班号的历史执行率
    flight_exec_rate = df.groupby('航班号').apply(
        lambda x: (x['label'] == 0).mean()
    ).to_dict()
    stats['flight_exec_rate'] = flight_exec_rate

    # 3. 每个航段的历史执行率
    route_exec_rate = df.groupby('航段').apply(
        lambda x: (x['label'] == 0).mean()
    ).to_dict()
    stats['route_exec_rate'] = route_exec_rate

    # 4. 每个航班号的首次出现日期
    flight_first_date = df.groupby('航班号')['航班日期'].min().to_dict()
    stats['flight_first_date'] = flight_first_date

    # 5. 往返航班配对 (航班号+1/-1 的执行率)
    # 提取航班号数字部分
    df['fnum_prefix'] = df['航班号'].str.extract(r'^([A-Z0-9]+[A-Z])', expand=False)
    df['fnum_num'] = df['航班号'].str.extract(r'(\d+)$', expand=False).astype(float)

    # 计算配对航班号
    df['paired_fnum_odd'] = df['fnum_prefix'] + (df['fnum_num'] + 1).astype(int).astype(str)
    df['paired_fnum_even'] = df['fnum_prefix'] + (df['fnum_num'] - 1).astype(int).astype(str)
    df['paired_fnum'] = np.where(df['fnum_num'] % 2 == 1, df['paired_fnum_odd'], df['paired_fnum_even'])

    # 配对航班的执行率
    paired_exec_rate = {}
    for fnum, paired in df[['航班号', 'paired_fnum']].drop_duplicates().values:
        if paired in flight_exec_rate:
            paired_exec_rate[fnum] = flight_exec_rate[paired]
    stats['paired_exec_rate'] = paired_exec_rate

    return stats


def add_business_features(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """添加业务特征"""
    print("添加业务特征...")
    df = df.copy()

    # 1. 时刻调整特征
    df['main_time'] = df['航班号'].map(stats['flight_main_time'])
    df['is_time_changed'] = (df['时刻'] != df['main_time']).astype(int)

    # 计算时刻差异（分钟）
    def time_to_minutes(t):
        if pd.isna(t) or not isinstance(t, str):
            return 0
        try:
            parts = t.split(':')
            return int(parts[0]) * 60 + int(parts[1])
        except:
            return 0

    df['curr_time_min'] = df['时刻'].apply(time_to_minutes)
    df['main_time_min'] = df['main_time'].apply(time_to_minutes)
    df['time_diff_minutes'] = (df['curr_time_min'] - df['main_time_min']).abs()
    df['time_diff_minutes'] = df['time_diff_minutes'].fillna(0)

    # 2. 航班历史执行率
    df['flight_exec_rate'] = df['航班号'].map(stats['flight_exec_rate']).fillna(0.5)

    # 3. 航段历史执行率
    df['route_exec_rate'] = df['航段'].map(stats['route_exec_rate']).fillna(0.5)

    # 4. 往返航班配对执行率
    df['paired_exec_rate'] = df['航班号'].map(stats['paired_exec_rate']).fillna(0.5)

    # 5. 航班成熟度特征
    df['flight_first_date'] = df['航班号'].map(stats['flight_first_date'])
    df['flight_history_days'] = (df['航班日期'] - df['flight_first_date']).dt.days
    df['flight_history_days'] = df['flight_history_days'].fillna(0).clip(lower=0)
    df['is_new_flight'] = (df['flight_history_days'] < 30).astype(int)

    # 6. 提取小时特征
    df['dep_hour'] = df['时刻'].apply(lambda x: int(x.split(':')[0]) if isinstance(x, str) and ':' in x else 0)

    print(f"  新增特征: is_time_changed, time_diff_minutes, flight_exec_rate, route_exec_rate, paired_exec_rate, is_new_flight, flight_history_days, dep_hour")

    return df


def prepare_features(df: pd.DataFrame) -> tuple:
    """准备特征矩阵"""
    print("准备特征矩阵...")

    # 基础数值特征
    base_features = [
        'seatNum', 'advDays', 'bkdNum', 'loadFactor',
        'tktPrice', 'compPrice', 'priceDiff', 'estIncome',
        'estCost', 'estMargContr', 'hasPolicy', 'isExclusive',
        'loadFactorYoY', 'loadFactorMoM', 'loadFactorT7',
        'loadFactorT15', 'execRateYoY', 'execRateMoM',
        'cancelRateT30', 'cancelRateYoY'
    ]

    # 列名映射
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

    # 新增业务特征
    business_features = [
        'is_time_changed', 'time_diff_minutes',
        'flight_exec_rate', 'route_exec_rate', 'paired_exec_rate',
        'is_new_flight', 'flight_history_days', 'dep_hour'
    ]

    # 航段 one-hot
    seg_levels = sorted(df['航段'].astype(str).unique().tolist())
    for s in seg_levels:
        df[f'seg_{s}'] = (df['航段'].astype(str) == s).astype(int)
    seg_features = [f'seg_{s}' for s in seg_levels]

    # 完整特征列表
    all_features = base_features + business_features + seg_features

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
    print(f"  业务特征: {len(business_features)}")
    print(f"  航段特征: {len(seg_features)}")
    print(f"  总特征数: {len(all_features)}")

    return X, y, all_features, seg_levels, base_features, business_features


# ============================================================================
# 2. 模型定义
# ============================================================================

class FlightCancelMLP(nn.Module):
    """航班取消预测 MLP 模型"""

    def __init__(self, input_dim, hidden_dims=[512, 256, 128], dropout=0.3):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def train_model(X_train, y_train, X_val, y_val, device='cuda:0', epochs=100, batch_size=1024, lr=0.001):
    """训练模型"""
    print(f"\n训练模型 (device={device})...")

    # 转换为张量
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val).unsqueeze(1).to(device)

    # 数据加载器
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 模型
    model = FlightCancelMLP(X_train.shape[1]).to(device)

    # 损失函数（加权）
    pos_weight = torch.tensor([(1 - y_train.mean()) / y_train.mean()]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)

    best_auc = 0
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        # 训练
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # 验证
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_proba = torch.sigmoid(val_outputs).cpu().numpy().flatten()
            val_auc = roc_auc_score(y_val, val_proba)

        scheduler.step(val_auc)

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs}: Loss={train_loss/len(train_loader):.4f}, Val AUC={val_auc:.4f}, Best={best_auc:.4f}")

        if patience_counter >= 15:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    # 加载最佳模型
    model.load_state_dict(best_state)

    return model, best_auc


def find_thresholds(y_true, y_proba):
    """寻找最优阈值"""
    print("\n寻找最优阈值...")

    best_high_th = 0.5
    best_low_th = 0.5
    best_score = 0

    for high_th in np.arange(0.60, 0.95, 0.05):
        for low_th in np.arange(0.30, 0.55, 0.05):
            if low_th >= high_th:
                continue

            high_mask = y_proba >= high_th
            low_mask = y_proba <= low_th

            if high_mask.sum() < 10 or low_mask.sum() < 10:
                continue

            high_cancel_rate = y_true[high_mask].mean() if high_mask.sum() > 0 else 0
            low_cancel_rate = y_true[low_mask].mean() if low_mask.sum() > 0 else 1

            # 评分：高风险取消率越高越好，低风险取消率越低越好
            score = high_cancel_rate - low_cancel_rate

            if score > best_score:
                best_score = score
                best_high_th = high_th
                best_low_th = low_th

    print(f"  高风险阈值: {best_high_th:.2f}")
    print(f"  低风险阈值: {best_low_th:.2f}")

    return best_high_th, best_low_th


def evaluate_model(y_true, y_proba, high_th, low_th):
    """评估模型"""
    print("\n评估结果:")

    auc = roc_auc_score(y_true, y_proba)
    y_pred = (y_proba >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"  AUC: {auc:.4f}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall: {rec:.4f}")
    print(f"  F1: {f1:.4f}")

    # 分组评估
    high_mask = y_proba >= high_th
    low_mask = y_proba <= low_th
    mid_mask = ~high_mask & ~low_mask

    print(f"\n分组评估 (高≥{high_th:.2f}, 低≤{low_th:.2f}):")

    for name, mask in [('高风险', high_mask), ('中风险', mid_mask), ('低风险', low_mask)]:
        if mask.sum() > 0:
            cancel_rate = y_true[mask].mean() * 100
            print(f"  {name}: {mask.sum()} 条, 取消率 {cancel_rate:.1f}%")

    return {
        'auc': auc, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
        'high_threshold': high_th, 'low_threshold': low_th
    }


# ============================================================================
# 3. 主流程
# ============================================================================

def main():
    print("=" * 70)
    print("航班取消预测 - 使用业务特征训练")
    print("=" * 70)

    # 路径
    project_dir = Path(__file__).parent.parent
    data_path = project_dir / "data" / "merged.csv"
    model_dir = project_dir / "models"
    model_dir.mkdir(exist_ok=True)

    # 1. 加载数据
    df = load_and_prepare_data(str(data_path))

    # 2. 按时间划分训练集和测试集
    print("\n按时间划分数据...")
    cutoff_date = df['航班日期'].quantile(0.8)
    train_df = df[df['航班日期'] <= cutoff_date].copy()
    test_df = df[df['航班日期'] > cutoff_date].copy()
    print(f"  训练集: {len(train_df)} ({train_df['航班日期'].min().date()} ~ {train_df['航班日期'].max().date()})")
    print(f"  测试集: {len(test_df)} ({test_df['航班日期'].min().date()} ~ {test_df['航班日期'].max().date()})")

    # 3. 计算历史统计（仅使用训练数据）
    stats = compute_historical_stats(train_df)

    # 4. 添加业务特征
    train_df = add_business_features(train_df, stats)
    test_df = add_business_features(test_df, stats)

    # 5. 准备特征
    X_train_full, y_train_full, features, seg_levels, base_features, business_features = prepare_features(train_df)
    X_test, y_test, _, _, _, _ = prepare_features(test_df)

    # 确保测试集特征与训练集一致
    for f in features:
        if f not in X_test.columns:
            X_test[f] = 0
    X_test = X_test[features]

    # 6. 划分训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full.values, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )
    print(f"\n训练集: {len(X_train)}, 验证集: {len(X_val)}, 测试集: {len(X_test)}")

    # 7. 过采样
    print("\n过采样...")
    ros = RandomOverSampler(random_state=42)
    X_train_os, y_train_os = ros.fit_resample(X_train, y_train)
    print(f"  过采样后: {len(X_train_os)}, 取消率: {y_train_os.mean()*100:.1f}%")

    # 8. 训练模型
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model, best_auc = train_model(X_train_os, y_train_os, X_val, y_val, device=device)

    # 9. 验证集预测
    model.eval()
    with torch.no_grad():
        X_val_t = torch.FloatTensor(X_val).to(device)
        val_proba = torch.sigmoid(model(X_val_t)).cpu().numpy().flatten()

    # 10. 寻找阈值
    high_th, low_th = find_thresholds(y_val, val_proba)

    # 11. 验证集评估
    print("\n" + "=" * 70)
    print("验证集评估")
    print("=" * 70)
    val_metrics = evaluate_model(y_val, val_proba, high_th, low_th)

    # 12. 测试集评估
    print("\n" + "=" * 70)
    print("测试集评估 (模拟未来数据)")
    print("=" * 70)

    with torch.no_grad():
        X_test_t = torch.FloatTensor(X_test.values).to(device)
        test_proba = torch.sigmoid(model(X_test_t)).cpu().numpy().flatten()

    test_metrics = evaluate_model(y_test, test_proba, high_th, low_th)

    # 13. 特征重要性分析（业务特征效果）
    print("\n" + "=" * 70)
    print("业务特征效果分析")
    print("=" * 70)

    for feat in business_features:
        if feat in test_df.columns:
            # 按特征分组计算取消率
            if test_df[feat].nunique() == 2:  # 二值特征
                for val in [0, 1]:
                    mask = test_df[feat] == val
                    if mask.sum() > 0:
                        cancel_rate = test_df.loc[mask, 'label'].mean() * 100
                        print(f"  {feat}={val}: {mask.sum()} 条, 取消率 {cancel_rate:.1f}%")

    # 14. 保存模型
    print("\n" + "=" * 70)
    print("保存模型")
    print("=" * 70)

    model_path = model_dir / "business_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_dim': X_train.shape[1],
        'hidden_dims': [512, 256, 128],
    }, model_path)
    print(f"  模型: {model_path}")

    # 保存配置
    config = {
        'model_type': 'business_mlp',
        'features': features,
        'base_features': base_features,
        'business_features': business_features,
        'seg_levels': seg_levels,
        'high_threshold': float(high_th),
        'low_threshold': float(low_th),
        'val_auc': float(val_metrics['auc']),
        'test_auc': float(test_metrics['auc']),
        'stats': {
            'flight_main_time': {k: v for k, v in list(stats['flight_main_time'].items())[:100]},  # 示例
            'flight_exec_rate': {k: float(v) for k, v in list(stats['flight_exec_rate'].items())[:100]},
        }
    }

    config_path = model_dir / "business_model.json"
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"  配置: {config_path}")

    # 15. 保存测试预测结果
    test_df_out = test_df[['预测日期', '航班日期', '航班号', '时刻', '航段']].copy()
    test_df_out['predicted_prob'] = test_proba
    test_df_out['risk_level'] = np.where(test_proba >= high_th, '高',
                                          np.where(test_proba <= low_th, '低', '中'))
    test_df_out['actual_label'] = test_df['label'].map({0: '执行', 1: '取消'})

    pred_path = project_dir / "test_predictions_business.csv"
    test_df_out.to_csv(pred_path, index=False)
    print(f"  预测结果: {pred_path}")

    print("\n" + "=" * 70)
    print("训练完成!")
    print("=" * 70)
    print(f"\n对比:")
    print(f"  验证集 AUC: {val_metrics['auc']:.4f}")
    print(f"  测试集 AUC: {test_metrics['auc']:.4f}")
    print(f"  泛化差距: {val_metrics['auc'] - test_metrics['auc']:.4f}")


if __name__ == "__main__":
    main()
