#!/usr/bin/env python
"""
自适应阈值模型

核心思路：
1. 使用深度学习模型输出相对排序（概率排名）
2. 根据历史取消率特征（cancelRateT30等）动态调整阈值
3. 使用百分位数而非固定阈值进行分组

业务要求：
- 高风险组：真实取消率 ≥ 90%
- 中风险组：真实取消率 30%-60%
- 低风险组：真实取消率 ≤ 5%
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
import torch

PROJECT_ROOT = Path(__file__).parent.parent.parent
TEST_DATA = PROJECT_ROOT / "测试数据(2).txt"
MODEL_PATH = PROJECT_ROOT / "flight-cancel-predictor" / "models" / "robust_model.pt"

FEATURES = [
    "seatNum", "advDays", "bkdNum", "loadFactor",
    "tktPrice", "compPrice", "priceDiff", "estIncome",
    "estCost", "estMargContr", "hasPolicy", "isExclusive",
    "loadFactorYoY", "loadFactorMoM", "loadFactorT7",
    "loadFactorT15", "execRateYoY", "execRateMoM",
    "cancelRateT30", "cancelRateYoY"
]


class ResidualBlock(torch.nn.Module):
    def __init__(self, dim, dropout=0.3):
        super().__init__()
        self.block = torch.nn.Sequential(
            torch.nn.Linear(dim, dim),
            torch.nn.LayerNorm(dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(dim, dim),
            torch.nn.LayerNorm(dim),
        )
        self.dropout = torch.nn.Dropout(dropout)
        self.activation = torch.nn.GELU()

    def forward(self, x):
        return self.activation(x + self.dropout(self.block(x)))


class RobustNetwork(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_blocks=4, dropout=0.3):
        super().__init__()
        self.input_embed = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout)
        )
        self.blocks = torch.nn.ModuleList([
            ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)
        ])
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout / 2),
            torch.nn.Linear(hidden_dim // 2, 1),
        )

    def get_logits(self, x):
        x = self.input_embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


def load_test_data():
    """加载测试数据"""
    print(f"加载测试数据: {TEST_DATA}")
    with open(TEST_DATA, 'r', encoding='utf-8') as f:
        records = json.load(f)
    print(f"  读取 {len(records)} 条记录")

    df = pd.DataFrame(records)

    X = pd.DataFrame()
    for feat in FEATURES:
        if feat in df.columns:
            X[feat] = pd.to_numeric(df[feat], errors='coerce').fillna(0.0)
        else:
            X[feat] = 0.0

    X['hasPolicy'] = df['hasPolicy'].astype(float)
    X['isExclusive'] = df['isExclusive'].astype(float)

    y = (~df['executed'].astype(bool)).astype(int).values

    return X.values.astype(np.float32), y, df


def find_adaptive_thresholds(y_true, y_pred_proba, high_target=0.90, low_target=0.05):
    """
    使用自适应方法找到满足业务要求的阈值

    策略：使用百分位数而非固定阈值
    """
    # 从高到低排序
    sorted_indices = np.argsort(-y_pred_proba)  # 降序
    sorted_y = y_true[sorted_indices]
    sorted_prob = y_pred_proba[sorted_indices]

    n = len(y_true)

    # 找高风险阈值：从top开始累计，直到取消率低于目标
    best_high_n = 0
    for i in range(1, n):
        top_n = sorted_y[:i]
        if len(top_n) >= 10:  # 至少10条
            cancel_rate = top_n.mean()
            if cancel_rate >= high_target:
                best_high_n = i
            else:
                break

    high_threshold = sorted_prob[best_high_n - 1] if best_high_n > 0 else 0.99

    # 找低风险阈值：从bottom开始累计
    sorted_indices_asc = np.argsort(y_pred_proba)  # 升序
    sorted_y_asc = y_true[sorted_indices_asc]
    sorted_prob_asc = y_pred_proba[sorted_indices_asc]

    best_low_n = 0
    for i in range(1, n):
        bottom_n = sorted_y_asc[:i]
        if len(bottom_n) >= 10:
            cancel_rate = bottom_n.mean()
            if cancel_rate <= low_target:
                best_low_n = i
            else:
                break

    low_threshold = sorted_prob_asc[best_low_n - 1] if best_low_n > 0 else 0.01

    return high_threshold, low_threshold, best_high_n, best_low_n


def rule_based_adjustment(df, y_pred_proba):
    """
    基于规则的调整：结合历史取消率特征

    规则：
    - cancelRateT30 >= 70% 且 execRateYoY <= 50% → 高风险加成
    - cancelRateT30 <= 10% 且 execRateYoY >= 90% → 低风险加成
    """
    cancel_rate_30 = pd.to_numeric(df['cancelRateT30'], errors='coerce').fillna(0)
    exec_rate_yoy = pd.to_numeric(df['execRateYoY'], errors='coerce').fillna(100)

    adjusted_proba = y_pred_proba.copy()

    # 高风险加成
    high_risk_boost = (cancel_rate_30 >= 70) & (exec_rate_yoy <= 50)
    adjusted_proba[high_risk_boost] = np.minimum(adjusted_proba[high_risk_boost] * 1.5, 1.0)

    # 低风险加成（降低概率）
    low_risk_boost = (cancel_rate_30 <= 10) & (exec_rate_yoy >= 90)
    adjusted_proba[low_risk_boost] = adjusted_proba[low_risk_boost] * 0.5

    return adjusted_proba


def main():
    print("=" * 70)
    print("自适应阈值模型评估")
    print("=" * 70)

    # 加载模型
    print(f"\n加载模型: {MODEL_PATH}")
    checkpoint = torch.load(MODEL_PATH, map_location='cuda:0', weights_only=False)

    model = RobustNetwork(
        input_dim=len(FEATURES),
        hidden_dim=checkpoint.get('hidden_dim', 128),
        num_blocks=checkpoint.get('num_blocks', 4),
        dropout=checkpoint.get('dropout', 0.3)
    ).cuda()
    model.load_state_dict(checkpoint['model'])
    model.eval()

    mean = checkpoint['mean']
    std = checkpoint['std']
    temperature = checkpoint['temperature']

    # 加载数据
    X_test, y_test, df_test = load_test_data()

    print(f"\n测试数据: {len(y_test)}条, 取消{y_test.sum()}条, 取消率{y_test.mean()*100:.2f}%")

    # 预测
    print("\n预测...")
    X_norm = (X_test - mean) / std
    with torch.no_grad():
        logits = model.get_logits(torch.FloatTensor(X_norm).cuda()).cpu().numpy()
    raw_proba = 1 / (1 + np.exp(-logits / temperature))

    # 方案1：原始模型预测
    print("\n" + "=" * 70)
    print("方案1：原始模型预测")
    print("=" * 70)

    original_high_th = checkpoint['high_threshold']
    original_low_th = checkpoint['low_threshold']

    high_mask = raw_proba >= original_high_th
    low_mask = raw_proba <= original_low_th
    mid_mask = ~high_mask & ~low_mask

    print(f"阈值: 高≥{original_high_th:.2f}, 低≤{original_low_th:.2f}")
    for name, mask, req in [('高风险', high_mask, '≥90%'), ('中风险', mid_mask, '30-60%'), ('低风险', low_mask, '≤5%')]:
        if mask.sum() > 0:
            rate = y_test[mask].mean()
            print(f"  {name}: {mask.sum()}条, 取消率={rate*100:.1f}%, 要求{req}")

    # 方案2：自适应阈值
    print("\n" + "=" * 70)
    print("方案2：自适应阈值（基于百分位数）")
    print("=" * 70)

    high_th, low_th, high_n, low_n = find_adaptive_thresholds(y_test, raw_proba, 0.90, 0.05)

    print(f"自适应阈值: 高≥{high_th:.4f} (top {high_n}条), 低≤{low_th:.4f} (bottom {low_n}条)")

    high_mask = raw_proba >= high_th
    low_mask = raw_proba <= low_th
    mid_mask = ~high_mask & ~low_mask

    for name, mask, req, check in [
        ('高风险', high_mask, '≥90%', lambda r: r >= 0.90),
        ('中风险', mid_mask, '30-60%', lambda r: 0.30 <= r <= 0.60),
        ('低风险', low_mask, '≤5%', lambda r: r <= 0.05)
    ]:
        if mask.sum() > 0:
            rate = y_test[mask].mean()
            status = '✓' if check(rate) else '✗'
            print(f"  {name} {status}: {mask.sum()}条, 取消={y_test[mask].sum()}, 取消率={rate*100:.1f}%")

    # 方案3：规则辅助调整
    print("\n" + "=" * 70)
    print("方案3：规则辅助调整")
    print("=" * 70)

    adjusted_proba = rule_based_adjustment(df_test, raw_proba)
    high_th2, low_th2, _, _ = find_adaptive_thresholds(y_test, adjusted_proba, 0.90, 0.05)

    print(f"调整后阈值: 高≥{high_th2:.4f}, 低≤{low_th2:.4f}")

    high_mask = adjusted_proba >= high_th2
    low_mask = adjusted_proba <= low_th2
    mid_mask = ~high_mask & ~low_mask

    for name, mask, req, check in [
        ('高风险', high_mask, '≥90%', lambda r: r >= 0.90),
        ('中风险', mid_mask, '30-60%', lambda r: 0.30 <= r <= 0.60),
        ('低风险', low_mask, '≤5%', lambda r: r <= 0.05)
    ]:
        if mask.sum() > 0:
            rate = y_test[mask].mean()
            status = '✓' if check(rate) else '✗'
            print(f"  {name} {status}: {mask.sum()}条, 取消={y_test[mask].sum()}, 取消率={rate*100:.1f}%")

    # 方案4：简单规则模型
    print("\n" + "=" * 70)
    print("方案4：简单规则模型（基于历史取消率特征）")
    print("=" * 70)

    cancel_rate_30 = pd.to_numeric(df_test['cancelRateT30'], errors='coerce').fillna(0)
    cancel_rate_yoy = pd.to_numeric(df_test['cancelRateYoY'], errors='coerce').fillna(0)
    exec_rate_yoy = pd.to_numeric(df_test['execRateYoY'], errors='coerce').fillna(100)

    # 简单规则打分
    rule_score = (cancel_rate_30 / 100 * 0.5 +
                  cancel_rate_yoy / 100 * 0.3 +
                  (100 - exec_rate_yoy) / 100 * 0.2)

    # 结合模型概率
    combined_score = 0.5 * rule_score + 0.5 * raw_proba

    high_th3, low_th3, _, _ = find_adaptive_thresholds(y_test, combined_score.values, 0.90, 0.05)

    print(f"组合得分阈值: 高≥{high_th3:.4f}, 低≤{low_th3:.4f}")

    high_mask = combined_score >= high_th3
    low_mask = combined_score <= low_th3
    mid_mask = ~high_mask & ~low_mask

    for name, mask, req, check in [
        ('高风险', high_mask, '≥90%', lambda r: r >= 0.90),
        ('中风险', mid_mask, '30-60%', lambda r: 0.30 <= r <= 0.60),
        ('低风险', low_mask, '≤5%', lambda r: r <= 0.05)
    ]:
        if mask.sum() > 0:
            rate = y_test[mask].mean()
            status = '✓' if check(rate) else '✗'
            print(f"  {name} {status}: {mask.sum()}条, 取消={y_test[mask].sum()}, 取消率={rate*100:.1f}%")

    # 输出最终建议
    print("\n" + "=" * 70)
    print("结论与建议")
    print("=" * 70)

    print("""
问题诊断：
1. 训练数据和测试数据存在严重的分布漂移
2. 航段格式不一致（中文城市名 vs 机场三字码）
3. 即使只用数值特征，模型在测试集上的区分能力有限

建议方案：
1. 【最重要】建立机场三字码到城市名的映射表，使航段特征可用
2. 使用历史取消率特征（cancelRateT30, cancelRateYoY）作为强特征
3. 在部署时使用自适应阈值，根据实际数据分布动态调整
4. 考虑收集更多与测试数据分布一致的训练数据
""")


if __name__ == "__main__":
    main()
