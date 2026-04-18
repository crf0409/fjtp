# 航班取消概率深度学习预测方案

## 业务目标

预测航班是否会取消，分为三档：
- **高风险**: 取消率 ≥ 90%
- **中风险**: 取消率 30%-60%
- **低风险**: 取消率 ≤ 5%

## 当前问题诊断

### 1. 数据漂移问题 (最关键)

训练数据和测试数据存在**严重的分布漂移**：

| 问题 | 影响 |
|------|------|
| 航段格式不一致 | 训练数据用中文城市名(西安=北京)，测试数据用机场三字码(XIY-PEK) |
| 同一航段取消率差异巨大 | 如"西安=沈阳"训练取消率10.9%，测试取消率93.3% |
| 时间/季节差异 | 测试数据可能来自取消高发时段 |

### 2. 模型表现

| 模型 | 验证集AUC | 测试集AUC | 问题 |
|------|----------|----------|------|
| 原XGBoost | 0.86 | - | Recall低 |
| PyTorch MLP | 0.97 | 0.59 | 严重过拟合 |
| 带航段映射的深度网络 | 0.97 | 0.56 | 数据漂移 |
| 无航段特征的鲁棒网络 | 0.93 | 0.64 | 数据漂移 |

**结论**: 无论用什么模型，只要训练数据和测试数据分布不一致，模型都无法泛化。

## 解决方案建议

### 方案A: 获取一致的训练数据 (推荐)

1. **使用与测试数据同时期的历史数据进行训练**
2. 确保训练数据和预测数据来自相同的：
   - 时间段（同一季节、同一月份）
   - 航线网络
   - 业务规则

### 方案B: 实时校准系统

```python
# 根据近期数据动态调整阈值
def adaptive_thresholds(recent_data, model_predictions):
    # 使用最近7天的数据校准阈值
    high_th, low_th = find_optimal_thresholds(
        recent_data['actual_cancel'],
        model_predictions,
        high_target=0.90,
        low_target=0.05
    )
    return high_th, low_th
```

### 方案C: 基于规则的辅助系统

利用直接相关的特征构建规则：

```python
def rule_based_risk(row):
    cancel_rate_30 = row['cancelRateT30']  # 近30日取消率
    cancel_rate_yoy = row['cancelRateYoY']  # 历史同期取消率
    exec_rate = row['execRateYoY']  # 同比执行率

    # 高风险规则
    if cancel_rate_30 >= 70 and exec_rate <= 30:
        return '高'
    # 低风险规则
    if cancel_rate_30 <= 5 and exec_rate >= 95:
        return '低'
    return '中'
```

## 已创建的文件

### 模型代码
- `src/flight_predictor/ml/models/deep_calibrated_model.py` - 带概率校准的深度学习模型

### 训练脚本
- `scripts/train_robust_model.py` - 不依赖航段特征的鲁棒模型
- `scripts/train_with_segment_mapping.py` - 带航段映射的模型
- `scripts/adaptive_threshold_model.py` - 自适应阈值评估

### 数据工具
- `data/airport_mapping.py` - 机场三字码到城市名映射表

### 模型文件
- `models/robust_model.pt` - 鲁棒模型（验证集AUC=0.93）
- `models/segment_aware_model.pt` - 航段感知模型（验证集AUC=0.97）

## 使用方法

### 训练模型
```bash
cd flight-cancel-predictor

# 训练鲁棒模型（不依赖航段）
python scripts/train_robust_model.py

# 训练带航段映射的模型
python scripts/train_with_segment_mapping.py
```

### 预测示例
```python
import torch
import numpy as np

# 加载模型
checkpoint = torch.load('models/robust_model.pt')
model.load_state_dict(checkpoint['model'])

# 预测
X_norm = (X - checkpoint['mean']) / checkpoint['std']
with torch.no_grad():
    logits = model.get_logits(torch.FloatTensor(X_norm))
proba = 1 / (1 + np.exp(-logits / checkpoint['temperature']))

# 分类
high_th = checkpoint['high_threshold']
low_th = checkpoint['low_threshold']
risk_level = np.where(proba >= high_th, '高',
                      np.where(proba <= low_th, '低', '中'))
```

## 核心建议

1. **数据一致性是关键** - 训练数据必须与预测场景保持一致
2. **不要依赖单一航段特征** - 航段取消率变化太大
3. **使用近期数据校准** - 取消模式随时间变化
4. **结合规则和模型** - 利用`cancelRateT30`等直接相关特征

## 技术架构

```
输入特征 (20个数值特征)
    ↓
深度残差网络 [256→256→128→64]
    ↓
Focal Loss训练 (处理不平衡)
    ↓
Temperature Scaling校准
    ↓
自适应阈值分类
    ↓
输出: 高/中/低 风险等级
```

## 下一步行动

1. **获取与测试数据同期的训练数据**
2. 或者**使用测试数据的一部分作为校准集**
3. 部署时启用**实时阈值校准机制**
