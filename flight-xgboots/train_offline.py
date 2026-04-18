import argparse, json
from pathlib import Path
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler

# =========================
# 0) 字段映射与特征清单
# =========================
# 原始 CSV 使用中文列名，训练时统一重命名为英文，便于后续特征处理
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

# 这些是除去航段 one-hot 之外的基础数值/布尔特征
BASE_FEATS = [
    "seatNum","advDays","bkdNum","loadFactor",
    "tktPrice","compPrice","priceDiff","estIncome",
    "estCost","estMargContr","hasPolicy","isExclusive",
    "loadFactorYoY","loadFactorMoM","loadFactorT7",
    "loadFactorT15","execRateYoY","execRateMoM",
    "cancelRateT30","cancelRateYoY"
]

# =========================
# 1) 数据预处理（训练用）
# =========================
def preprocess_for_train(df: pd.DataFrame):
    """
    将原始 DataFrame 预处理为可用于训练的 (X, y, feats, seg_levels)
    - 重命名中文列
    - 将“是否取消”映射为 0/1 标签
    - 将“政策状态/是否独飞”映射为布尔
    - 对 'segment' 做 one-hot，但用“固定枚举列表”的方式，确保特征有序可复现
    - 将所有特征转 float，并补齐缺失
    """
    # 1) 重命名中文列为英文列
    df = df.rename(columns=COL_MAP).copy()

    # 2) 将中文类别映射为布尔；其它值保持不动（避免异常值导致报错）
    df["hasPolicy"]   = df["hasPolicy"].map({"无政策": False, "有政策": True})
    df["isExclusive"] = df["isExclusive"].map({"否": False, "是": True})

    # 3) 标签映射：执行=0，取消=1；并清理异常标签行
    df["label"] = df["label"].map({"执行": 0, "取消": 1})
    df = df[df["label"].isin([0,1])].copy()

    # 4) 记录所有“航段”取值并做 one-hot
    #    用 seg_levels 固化所有出现过的取值，方便部署时严格对齐特征顺序
    seg_levels = sorted(df["segment"].astype(str).unique().tolist())
    for s in seg_levels:
        df[f"seg_{s}"] = (df["segment"].astype(str) == s).astype(int)

    # 5) 组合完整特征列清单（基础特征 + 航段 one-hot）
    feats = BASE_FEATS + [f"seg_{s}" for s in seg_levels]

    # 6) 取出特征矩阵并做类型统一与缺失填充
    X = df[feats].copy()
    for c in X.columns:
        # 布尔转为 0/1 浮点
        if X[c].dtype == bool:
            X[c] = X[c].astype(float)
        # 字符串尝试转数值（失败置 NaN）
        elif X[c].dtype == "object":
            X[c] = pd.to_numeric(X[c], errors="coerce")
    # 用 0 填充所有缺失，并统一为 float
    X = X.fillna(0.0).astype(float)

    # 7) 标签列
    y = df["label"].astype(int).values

    return X, y, feats, seg_levels

# =========================
# 2) 主流程（训练 & 评估 & 保存）
# =========================
def main():
    # ---- 参数解析：Notebook 里会被 jupyter/ipykernel 注入多余参数，做兼容 ----
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv",        default="merged.csv",     help="训练用 CSV 路径（含中文原始列名）")
    ap.add_argument("--model_path", default="model.xgb.json", help="XGBoost 模型保存路径")
    ap.add_argument("--meta_path",  default="model_meta.json",help="特征与航段列表元数据保存路径")
    import sys
    if any(k in " ".join(sys.argv).lower() for k in ["ipykernel", "jupyter"]):
        # 在 Notebook 环境下，忽略外部 argv，避免 argparse 报错
        args = ap.parse_args([])
    else:
        args = ap.parse_args()

    # ---- 读取数据并预处理 ----
    df = pd.read_csv(args.csv)
    X, y, feats, seg_levels = preprocess_for_train(df)

    # ---- 训练/验证集划分（按标签分层，保持正负样本比例稳定）----
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---- 过采样（仅对训练集），缓解类别不平衡 ----
    ros = RandomOverSampler(random_state=42)
    X_tr_os, y_tr_os = ros.fit_resample(X_tr, y_tr)

    # ---- 构建 XGBoost 的 DMatrix（传入 feature_names 以固定特征顺序）----
    dtrain = xgb.DMatrix(X_tr_os, label=y_tr_os, feature_names=feats)
    dvalid = xgb.DMatrix(X_val,    label=y_val,   feature_names=feats)

    # ---- 估算类别权重：负/正 的比例（这里又额外 /6，按你的业务经验进行调弱）----
    vc = pd.Series(y_tr_os).value_counts()
    scale = float(vc.get(0, 1) / max(vc.get(1, 1), 1))  # 防止分母为 0
    # 说明：你设置了 scale_pos_weight = scale/6，意味着相对降低正类权重，避免过度偏向正类
    params = {
        "max_depth": 3,                 # 树深度（偏小以防过拟合）
        "eta": 0.1,                     # 学习率
        "objective": "binary:logistic", # 二分类-概率输出
        "eval_metric": "auc",           # 验证指标 AUC
        "scale_pos_weight": scale/6     # 正类权重（按你的要求做了 1/6 缩放）
    }

    # ---- 训练：含早停；在验证集上监控指标 ----
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=500,                 # 最多迭代轮数
        evals=[(dvalid, "valid")],           # 验证集监控
        early_stopping_rounds=20,            # 20 轮无提升则早停
        verbose_eval=False
    )

    # ---- 保存模型与元数据（特征名顺序 + 航段取值列表）----
    booster.save_model(args.model_path)
    meta = {"features": feats, "seg_levels": seg_levels}
    Path(args.meta_path).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Saved:", args.model_path, args.meta_path)
    print("Best AUC:", booster.best_score, "Best iter:", booster.best_iteration)

    # =========================
    # 3) 验证集三段真实取消率输出（ipynb 中打印/返回）
    # =========================
    import numpy as np

    # 使用最佳迭代轮数进行预测（如果存在 best_iteration）
    if getattr(booster, "best_iteration", None) is not None:
        preds_val = booster.predict(dvalid, iteration_range=(0, booster.best_iteration + 1))
    else:
        preds_val = booster.predict(dvalid)

    # 业务定义的三段概率区间：
    # 低：0.00~0.10；中：0.30~0.60；高：0.80~1.00
    # 注意：落在 (0.10,0.30)、(0.60,0.80) 的样本不计入任何组
    bins = {
        "低":  (0.00, 0.10),
        "中":  (0.30, 0.60),
        "高":  (0.80, 1.00),
    }

    # 逐段计算真实取消率（y=1 的比例），输出百分比
    group_rates_pct = {}
    for name, (lo, hi) in bins.items():
        # 闭区间：[lo, hi]；根据业务需要可改为开闭区间
        m = (preds_val >= lo) & (preds_val <= hi)
        # 若该组无样本，返回 NaN；否则取均值（因为 y_val ∈ {0,1}，其均值就是正类比例）
        rate = float(np.mean(y_val[m])) if m.any() else float("nan")
        # 打印值四舍五入到小数点后两位（百分比）
        group_rates_pct[name] = None if np.isnan(rate) else round(rate * 100, 2)

    # 在 Notebook 中，这里会作为“一个输出值”被打印；也便于后续单元引用
    print(group_rates_pct)

    N = len(y_val)
    total_pos = int(y_val.sum())
    total_neg = int(N - total_pos)
    base_rate = float(y_val.mean()) if N > 0 else float("nan")       # 全体真实取消率
    mean_pred_all = float(np.mean(preds_val)) if N > 0 else float("nan")  # 全体平均预测概率

    rows = []  # 汇总到MD
    for name, (lo, hi) in bins.items():
        mask = (preds_val >= lo) & (preds_val <= hi)
        n = int(mask.sum())
        if n == 0:
            row = {
                "group": name, "range": f"[{lo:.2f},{hi:.2f}]",
                "n": 0, "coverage_pct": 0.0,
                "pos": 0, "neg": 0,
                "true_cancel_rate_pct": None,
                "mean_pred_pct": None, "median_pred_pct": None,
                "min_pred_pct": None, "max_pred_pct": None,
                "calibration_gap_pct": None,
                "lift": None,
                "pos_capture_rate_pct": 0.0,
                "brier": None
            }
        else:
            y_g = y_val[mask]
            p_g = preds_val[mask]
            pos = int(y_g.sum())
            neg = int(n - pos)
            true_rate = float(y_g.mean())
            mean_pred = float(np.mean(p_g))
            median_pred = float(np.median(p_g))
            min_pred = float(np.min(p_g))
            max_pred = float(np.max(p_g))
            cal_gap = mean_pred - true_rate
            lift = (true_rate / base_rate) if base_rate not in (0.0, float("nan")) else float("nan")
            pos_capture = (pos / total_pos) if total_pos > 0 else float("nan")
            brier = float(np.mean((p_g - y_g) ** 2))  # 校准/精度综合度量（越低越好）

            row = {
                "group": name, "range": f"[{lo:.2f},{hi:.2f}]",
                "n": n,
                "coverage_pct": round(n / N * 100, 2),
                "pos": pos, "neg": neg,
                "true_cancel_rate_pct": round(true_rate * 100, 2),
                "mean_pred_pct": round(mean_pred * 100, 2),
                "median_pred_pct": round(median_pred * 100, 2),
                "min_pred_pct": round(min_pred * 100, 2),
                "max_pred_pct": round(max_pred * 100, 2),
                "calibration_gap_pct": round(cal_gap * 100, 2),  # +表示模型偏高估
                "lift": round(lift, 4) if pd.notna(lift) else None,
                "pos_capture_rate_pct": round(pos_capture * 100, 2) if pd.notna(pos_capture) else None,
                "brier": round(brier, 6)
            }
        rows.append(row)

    # —— 输出到 Markdown 报告 —— 
    out_md = Path("测试报告.md")
    lines = []
    lines.append("# 分组概率分析报告（验证集）")
    lines.append("")
    lines.append(f"- 样本总数 N：**{N}**；正例(取消)=**{total_pos}**，负例(执行)=**{total_neg}**")
    lines.append(f"- 全体真实取消率（基准）Base Rate：**{round(base_rate*100, 2) if pd.notna(base_rate) else 'NaN'}%**")
    lines.append(f"- 全体平均预测概率：**{round(mean_pred_all*100, 2) if pd.notna(mean_pred_all) else 'NaN'}%**")
    lines.append("")
    lines.append("## 分组明细")
    lines.append("")
    # 表头
    headers = [
        "组别","区间","样本数","覆盖率(%)","正例数",
        "真实取消率(%)","平均预测(%)","中位预测(%)","最小(%)","最大(%)",
        "校准差(预测-真实,%)","Lift","正例捕获率(%)","Brier"
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"]*len(headers)) + "|")

    # 表体
    for r in rows:
        def fmt(v):
            return "NaN" if v is None or (isinstance(v,float) and pd.isna(v)) else str(v)
        lines.append("| " + " | ".join([
            r["group"],
            r["range"],
            fmt(r["n"]),
            fmt(r["coverage_pct"]),
            fmt(r["pos"]),
            fmt(r["true_cancel_rate_pct"]),
            fmt(r["mean_pred_pct"]),
            fmt(r["median_pred_pct"]),
            fmt(r["min_pred_pct"]),
            fmt(r["max_pred_pct"]),
            fmt(r["calibration_gap_pct"]),
            fmt(r["lift"]),
            fmt(r["pos_capture_rate_pct"]),
            fmt(r["brier"]),
        ]) + " |")

    lines.append("")
    lines.append("### 术语说明")
    lines.append("- **覆盖率**：该组样本数占验证集比例。")
    lines.append("- **校准差**：组内平均预测概率 − 真实取消率，>0 表示模型在该组**高估**风险，<0 表示**低估**。")
    lines.append("- **Lift**：组内真实取消率 / 全体真实取消率，>1 表示该组风险高于平均。")
    lines.append("- **正例捕获率**：该组命中的正例占全体正例的比例（类似分群召回）。")
    lines.append("- **Brier**：组内 Brier 分数，度量概率预测的综合误差，越低越好。")

    out_md.write_text("\n".join(lines), encoding="utf-8")

    # —— 控制台简要输出（可选）——
    group_rates_pct = {
        r["group"]: r["true_cancel_rate_pct"] for r in rows
    }
    print("Grouped true cancel rate (%):", group_rates_pct)
    print(f"分析结果已保存：\n- {out_md}")

if __name__ == "__main__":
    main()
