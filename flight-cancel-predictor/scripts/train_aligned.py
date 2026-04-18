#!/usr/bin/env python
"""
航班取消预测训练脚本 - 与 flight-xgboots 完全对齐

特点：
1. 使用中文航段（不转换三字码）
2. 使用相同的 XGBoost 参数
3. 使用相同的评估方式（分组概率分析）
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import RandomOverSampler

# =========================
# 0) 字段映射与特征清单（与 flight-xgboots 一致）
# =========================
COL_MAP = {
    "预测日期":       "cdate",
    "航班日期":       "fdate",
    "航班号":         "fnum",
    "时刻":           "depTime",
    "航段":           "segment",
    "可用座位数":     "seatNum",
    "提前天数":       "advDays",
    "已售人数":       "bkdNum",
    "客座率%":        "loadFactor",
    "价格":           "tktPrice",
    "价格.1":         "compPrice",
    "价格.2":         "priceDiff",
    "预估收入":       "estIncome",
    "预估成本":       "estCost",
    "预估边贡":       "estMargContr",
    "政策状态":       "hasPolicy",
    "是否独飞":       "isExclusive",
    "同比客座%":      "loadFactorYoY",
    "环比客座%":      "loadFactorMoM",
    "历史T-7客座%":   "loadFactorT7",
    "历史T-15客座%":  "loadFactorT15",
    "同比执行率%":    "execRateYoY",
    "环比执行率%":    "execRateMoM",
    "近30日取消率%":  "cancelRateT30",
    "历史同期取消率%": "cancelRateYoY",
    "是否取消":       "label"
}

BASE_FEATS = [
    "seatNum", "advDays", "bkdNum", "loadFactor",
    "tktPrice", "compPrice", "priceDiff", "estIncome",
    "estCost", "estMargContr", "hasPolicy", "isExclusive",
    "loadFactorYoY", "loadFactorMoM", "loadFactorT7",
    "loadFactorT15", "execRateYoY", "execRateMoM",
    "cancelRateT30", "cancelRateYoY"
]


# =========================
# 1) 数据预处理（与 flight-xgboots 一致）
# =========================
def preprocess_for_train(df: pd.DataFrame):
    """
    将原始 DataFrame 预处理为可用于训练的 (X, y, feats, seg_levels)
    """
    # 重命名中文列为英文列
    df = df.rename(columns=COL_MAP).copy()

    # 将中文类别映射为布尔
    df["hasPolicy"] = df["hasPolicy"].map({"无政策": False, "有政策": True})
    df["isExclusive"] = df["isExclusive"].map({"否": False, "是": True})

    # 标签映射：执行=0，取消=1
    df["label"] = df["label"].map({"执行": 0, "取消": 1})
    df = df[df["label"].isin([0, 1])].copy()

    # 记录所有"航段"取值并做 one-hot（保留中文）
    seg_levels = sorted(df["segment"].astype(str).unique().tolist())
    for s in seg_levels:
        df[f"seg_{s}"] = (df["segment"].astype(str) == s).astype(int)

    # 组合完整特征列清单
    feats = BASE_FEATS + [f"seg_{s}" for s in seg_levels]

    # 取出特征矩阵并做类型统一与缺失填充
    X = df[feats].copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(float)
        elif X[c].dtype == "object":
            X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.fillna(0.0).astype(float)

    y = df["label"].astype(int).values

    return X, y, feats, seg_levels


# =========================
# 2) 分组概率分析（与 flight-xgboots 一致）
# =========================
def group_analysis(y_true, y_pred, bins, name=""):
    """分组概率分析"""
    N = len(y_true)
    total_pos = int(y_true.sum())
    base_rate = float(y_true.mean()) if N > 0 else 0

    print(f"\n{name}分组概率分析:")
    print(f"  样本总数: {N}, 正例(取消): {total_pos}, 基准取消率: {base_rate*100:.2f}%")
    print()

    rows = []
    for group_name, (lo, hi) in bins.items():
        mask = (y_pred >= lo) & (y_pred <= hi)
        n = int(mask.sum())

        if n == 0:
            print(f"  {group_name}风险 [{lo:.2f},{hi:.2f}]: 0 条")
            rows.append({
                "group": group_name, "range": f"[{lo:.2f},{hi:.2f}]",
                "n": 0, "cancel_rate": None
            })
        else:
            y_g = y_true[mask]
            p_g = y_pred[mask]
            pos = int(y_g.sum())
            true_rate = float(y_g.mean())
            mean_pred = float(np.mean(p_g))

            print(f"  {group_name}风险 [{lo:.2f},{hi:.2f}]: {n} 条, "
                  f"取消 {pos} 条, 取消率 {true_rate*100:.2f}%, "
                  f"平均预测 {mean_pred*100:.2f}%")

            rows.append({
                "group": group_name, "range": f"[{lo:.2f},{hi:.2f}]",
                "n": n, "cancel_count": pos, "cancel_rate": true_rate * 100,
                "mean_pred": mean_pred * 100
            })

    return rows


# =========================
# 3) 主流程
# =========================
def main():
    parser = argparse.ArgumentParser(description="训练航班取消预测模型（与 flight-xgboots 对齐）")
    parser.add_argument("--csv", default="data/merged.csv", help="训练数据 CSV 路径")
    parser.add_argument("--model_path", default="models/model.xgb.json", help="模型保存路径")
    parser.add_argument("--meta_path", default="models/model_meta.json", help="元数据保存路径")
    args = parser.parse_args()

    project_dir = Path(__file__).parent.parent
    csv_path = project_dir / args.csv
    model_path = project_dir / args.model_path
    meta_path = project_dir / args.meta_path

    print("=" * 70)
    print("航班取消预测模型训练（与 flight-xgboots 对齐）")
    print("=" * 70)

    # 读取数据
    print(f"\n加载数据: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)

    # 预处理
    X, y, feats, seg_levels = preprocess_for_train(df)
    print(f"  样本数: {len(X)}, 特征数: {len(feats)}")
    print(f"  航段数: {len(seg_levels)}")
    print(f"  取消率: {y.mean()*100:.2f}%")

    # 训练/验证集划分（分层）
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n训练集: {len(X_tr)}, 验证集: {len(X_val)}")

    # 过采样（仅对训练集）
    ros = RandomOverSampler(random_state=42)
    X_tr_os, y_tr_os = ros.fit_resample(X_tr, y_tr)
    print(f"过采样后训练集: {len(X_tr_os)}, 取消率: {y_tr_os.mean()*100:.1f}%")

    # 构建 XGBoost DMatrix
    dtrain = xgb.DMatrix(X_tr_os, label=y_tr_os, feature_names=feats)
    dvalid = xgb.DMatrix(X_val, label=y_val, feature_names=feats)

    # 类别权重（与 flight-xgboots 一致：scale/6）
    vc = pd.Series(y_tr_os).value_counts()
    scale = float(vc.get(0, 1) / max(vc.get(1, 1), 1))

    # XGBoost 参数（与 flight-xgboots 完全一致）
    params = {
        "max_depth": 3,
        "eta": 0.1,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "scale_pos_weight": scale / 6
    }

    print(f"\nXGBoost 参数: {params}")

    # 训练
    print("\n训练中...")
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=500,
        evals=[(dvalid, "valid")],
        early_stopping_rounds=20,
        verbose_eval=50
    )

    # 保存模型
    model_path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_path))

    meta = {"features": feats, "seg_levels": seg_levels}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n模型已保存: {model_path}")
    print(f"元数据已保存: {meta_path}")
    print(f"Best AUC: {booster.best_score:.4f}, Best iter: {booster.best_iteration}")

    # =========================
    # 分组概率分析
    # =========================
    preds_val = booster.predict(dvalid, iteration_range=(0, booster.best_iteration + 1))

    # 业务定义的三段概率区间（与 flight-xgboots 一致）
    bins = {
        "低": (0.00, 0.10),
        "中": (0.30, 0.60),
        "高": (0.80, 1.00),
    }

    val_auc = roc_auc_score(y_val, preds_val)
    print(f"\n验证集 AUC: {val_auc:.4f}")

    group_analysis(y_val, preds_val, bins, "验证集")

    # 特征重要性
    print("\n" + "=" * 50)
    print("特征重要性 Top 10")
    print("=" * 50)
    importance = booster.get_score(importance_type='gain')
    importance_df = pd.DataFrame([
        {'feature': k, 'importance': v}
        for k, v in sorted(importance.items(), key=lambda x: -x[1])
    ])
    print(importance_df.head(10).to_string())

    print("\n" + "=" * 70)
    print("训练完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
