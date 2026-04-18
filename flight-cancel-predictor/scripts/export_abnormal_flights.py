#!/usr/bin/env python
"""
导出异常航段的航班详细信息到CSV
"""

import json
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "data"))
from airport_mapping import convert_segment

PROJECT_ROOT = Path(__file__).parent.parent.parent
TRAIN_DATA = PROJECT_ROOT / "flight-xgboots" / "merged.csv"
TEST_DATA = PROJECT_ROOT / "测试数据(2).txt"
OUTPUT_CSV = PROJECT_ROOT / "abnormal_flights.csv"

DIFF_THRESHOLD = 30  # 差异阈值 (%)
MIN_TEST_SAMPLES = 5

print("=" * 60)
print("导出异常航段航班信息")
print("=" * 60)

# 1. 加载数据
print("\n加载数据...")
train_df = pd.read_csv(TRAIN_DATA, low_memory=False)
train_df = train_df[train_df['是否取消'].isin(['执行', '取消'])].copy()
train_df['label'] = train_df['是否取消'].map({'执行': 0, '取消': 1})

with open(TEST_DATA, 'r', encoding='utf-8') as f:
    test_records = json.load(f)
test_df = pd.DataFrame(test_records)
test_df['label'] = (~test_df['executed'].astype(bool)).astype(int)
test_df['segment_chinese'] = test_df['segment'].apply(convert_segment)

print(f"  测试数据: {len(test_df)} 条")

# 2. 计算航段差异
train_stats = train_df.groupby('航段')['label'].agg(['count', 'mean']).reset_index()
train_stats.columns = ['segment', 'train_count', 'train_rate']

test_stats = test_df.groupby('segment_chinese').agg({
    'label': ['count', 'mean'],
    'segment': 'first'
}).reset_index()
test_stats.columns = ['segment', 'test_count', 'test_rate', 'segment_code']

merged = pd.merge(train_stats, test_stats, on='segment', how='inner')
merged = merged[merged['test_count'] >= MIN_TEST_SAMPLES]
merged['rate_diff'] = abs(merged['test_rate'] - merged['train_rate']) * 100

# 3. 找出异常航段
abnormal_segments = merged[merged['rate_diff'] >= DIFF_THRESHOLD]
abnormal_codes = abnormal_segments['segment_code'].tolist()

print(f"\n异常航段数: {len(abnormal_segments)} (差异 >= {DIFF_THRESHOLD}%)")

# 4. 提取异常航班详情
abnormal_flights = test_df[test_df['segment'].isin(abnormal_codes)].copy()

# 添加航段统计信息
segment_info = abnormal_segments.set_index('segment_code')[['segment', 'train_rate', 'test_rate', 'rate_diff']]
abnormal_flights['segment_chinese'] = abnormal_flights['segment'].map(segment_info['segment'])
abnormal_flights['train_cancel_rate'] = abnormal_flights['segment'].map(segment_info['train_rate']) * 100
abnormal_flights['test_cancel_rate'] = abnormal_flights['segment'].map(segment_info['test_rate']) * 100
abnormal_flights['rate_diff'] = abnormal_flights['segment'].map(segment_info['rate_diff'])

# 5. 整理输出列
output_cols = [
    'fnum',           # 航班号
    'fdate',          # 航班日期
    'depTime',        # 起飞时刻
    'segment',        # 航段(三字码)
    'segment_chinese', # 航段(中文)
    'executed',       # 是否执行
    'train_cancel_rate',  # 训练取消率
    'test_cancel_rate',   # 测试取消率
    'rate_diff',      # 差异
]

# 只保留存在的列
output_cols = [c for c in output_cols if c in abnormal_flights.columns]
result = abnormal_flights[output_cols].copy()

# 排序
result = result.sort_values(['rate_diff', 'segment', 'fdate'], ascending=[False, True, True])

# 6. 保存CSV
result.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')

print(f"\n已保存到: {OUTPUT_CSV}")
print(f"异常航班总数: {len(result)}")

# 7. 显示统计
print("\n" + "-" * 60)
print("各异常航段航班数量:")
print("-" * 60)

summary = result.groupby(['segment_chinese', 'segment']).agg({
    'fnum': 'count',
    'executed': lambda x: (~x.astype(bool)).sum(),
    'rate_diff': 'first'
}).reset_index()
summary.columns = ['航段', '三字码', '航班数', '取消数', '差异%']
summary = summary.sort_values('差异%', ascending=False)

print(summary.to_string(index=False))
