#!/usr/bin/env python
"""
检测训练数据和测试数据中取消率差异异常的航段

输出:
1. 所有差异超过阈值的航段列表
2. 按严重程度分级
3. 问题航段的详细统计
"""

import json
import sys
from pathlib import Path
import pandas as pd

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))
from airport_mapping import convert_segment

PROJECT_ROOT = Path(__file__).parent.parent.parent
TRAIN_DATA = PROJECT_ROOT / "flight-xgboots" / "merged.csv"
TEST_DATA = PROJECT_ROOT / "测试数据(2).txt"

# 阈值配置
DIFF_THRESHOLD_CRITICAL = 50  # 严重差异阈值 (%)
DIFF_THRESHOLD_WARNING = 30   # 警告差异阈值 (%)
MIN_TEST_SAMPLES = 5          # 测试数据最小样本数（太少的不具参考价值）


def load_data():
    """加载训练和测试数据"""
    print("加载数据...")

    # 训练数据
    train_df = pd.read_csv(TRAIN_DATA, low_memory=False)
    train_df = train_df[train_df['是否取消'].isin(['执行', '取消'])].copy()
    train_df['label'] = train_df['是否取消'].map({'执行': 0, '取消': 1})
    train_df['segment'] = train_df['航段']

    # 测试数据
    with open(TEST_DATA, 'r', encoding='utf-8') as f:
        test_records = json.load(f)
    test_df = pd.DataFrame(test_records)
    test_df['label'] = (~test_df['executed'].astype(bool)).astype(int)
    test_df['segment_chinese'] = test_df['segment'].apply(convert_segment)

    print(f"  训练数据: {len(train_df)} 条")
    print(f"  测试数据: {len(test_df)} 条")

    return train_df, test_df


def analyze_segments(train_df, test_df):
    """分析各航段的取消率差异"""

    # 训练数据航段统计
    train_stats = train_df.groupby('segment').agg({
        'label': ['count', 'sum', 'mean']
    })
    train_stats.columns = ['train_count', 'train_cancel', 'train_rate']
    train_stats = train_stats.reset_index()

    # 测试数据航段统计（使用转换后的中文航段）
    test_valid = test_df[test_df['segment_chinese'].notna()].copy()
    test_stats = test_valid.groupby('segment_chinese').agg({
        'label': ['count', 'sum', 'mean'],
        'segment': 'first'
    })
    test_stats.columns = ['test_count', 'test_cancel', 'test_rate', 'segment_code']
    test_stats = test_stats.reset_index()
    test_stats.rename(columns={'segment_chinese': 'segment'}, inplace=True)

    # 合并
    merged = pd.merge(train_stats, test_stats, on='segment', how='outer')

    # 只保留两边都有数据的航段
    both = merged[
        (merged['train_count'].notna()) & (merged['train_count'] > 0) &
        (merged['test_count'].notna()) & (merged['test_count'] >= MIN_TEST_SAMPLES)
    ].copy()

    # 计算差异
    both['train_rate_pct'] = both['train_rate'] * 100
    both['test_rate_pct'] = both['test_rate'] * 100
    both['rate_diff'] = abs(both['test_rate_pct'] - both['train_rate_pct'])

    return both.sort_values('rate_diff', ascending=False)


def print_problem_segments(df):
    """打印问题航段"""

    critical = df[df['rate_diff'] >= DIFF_THRESHOLD_CRITICAL]
    warning = df[(df['rate_diff'] >= DIFF_THRESHOLD_WARNING) & (df['rate_diff'] < DIFF_THRESHOLD_CRITICAL)]
    normal = df[df['rate_diff'] < DIFF_THRESHOLD_WARNING]

    print("\n" + "=" * 90)
    print(f"严重差异航段 (差异 >= {DIFF_THRESHOLD_CRITICAL}%) - 共 {len(critical)} 个")
    print("=" * 90)

    if len(critical) > 0:
        print("\n{:<18} {:<12} {:>8} {:>8} {:>12} {:>12} {:>10}".format(
            '航段', '三字码', '训练', '测试', '训练取消率', '测试取消率', '差异'
        ))
        print("-" * 90)

        for _, row in critical.iterrows():
            print("{:<18} {:<12} {:>8.0f} {:>8.0f} {:>12.1f}% {:>12.1f}% {:>10.1f}%".format(
                str(row['segment'])[:18],
                str(row['segment_code'])[:12] if pd.notna(row['segment_code']) else '',
                row['train_count'],
                row['test_count'],
                row['train_rate_pct'],
                row['test_rate_pct'],
                row['rate_diff']
            ))
    else:
        print("\n无严重差异航段")

    print("\n" + "=" * 90)
    print(f"警告差异航段 ({DIFF_THRESHOLD_WARNING}% <= 差异 < {DIFF_THRESHOLD_CRITICAL}%) - 共 {len(warning)} 个")
    print("=" * 90)

    if len(warning) > 0:
        print("\n{:<18} {:<12} {:>8} {:>8} {:>12} {:>12} {:>10}".format(
            '航段', '三字码', '训练', '测试', '训练取消率', '测试取消率', '差异'
        ))
        print("-" * 90)

        for _, row in warning.iterrows():
            print("{:<18} {:<12} {:>8.0f} {:>8.0f} {:>12.1f}% {:>12.1f}% {:>10.1f}%".format(
                str(row['segment'])[:18],
                str(row['segment_code'])[:12] if pd.notna(row['segment_code']) else '',
                row['train_count'],
                row['test_count'],
                row['train_rate_pct'],
                row['test_rate_pct'],
                row['rate_diff']
            ))
    else:
        print("\n无警告差异航段")

    # 汇总统计
    print("\n" + "=" * 90)
    print("汇总统计")
    print("=" * 90)

    total = len(df)
    print(f"\n分析航段总数: {total} (测试样本 >= {MIN_TEST_SAMPLES})")
    print(f"\n差异分布:")
    print(f"  严重 (>={DIFF_THRESHOLD_CRITICAL}%): {len(critical):>4} 个 ({len(critical)/total*100:>5.1f}%)")
    print(f"  警告 ({DIFF_THRESHOLD_WARNING}%-{DIFF_THRESHOLD_CRITICAL}%): {len(warning):>4} 个 ({len(warning)/total*100:>5.1f}%)")
    print(f"  正常 (<{DIFF_THRESHOLD_WARNING}%):  {len(normal):>4} 个 ({len(normal)/total*100:>5.1f}%)")

    print(f"\n统计指标:")
    print(f"  平均差异: {df['rate_diff'].mean():.1f}%")
    print(f"  中位数差异: {df['rate_diff'].median():.1f}%")
    print(f"  最大差异: {df['rate_diff'].max():.1f}%")

    return critical, warning


def analyze_problem_patterns(critical, warning, test_df):
    """分析问题航段的模式"""

    problem_segments = pd.concat([critical, warning])
    if len(problem_segments) == 0:
        return

    print("\n" + "=" * 90)
    print("问题航段模式分析")
    print("=" * 90)

    # 分析测试数据中高取消率 vs 低取消率
    high_cancel_in_test = problem_segments[problem_segments['test_rate_pct'] > problem_segments['train_rate_pct']]
    low_cancel_in_test = problem_segments[problem_segments['test_rate_pct'] <= problem_segments['train_rate_pct']]

    print(f"\n测试取消率 > 训练取消率: {len(high_cancel_in_test)} 个航段")
    print(f"测试取消率 <= 训练取消率: {len(low_cancel_in_test)} 个航段")

    # 分析测试数据样本量
    print(f"\n问题航段的测试样本量统计:")
    print(f"  平均: {problem_segments['test_count'].mean():.1f}")
    print(f"  中位数: {problem_segments['test_count'].median():.1f}")
    print(f"  最小: {problem_segments['test_count'].min():.0f}")
    print(f"  最大: {problem_segments['test_count'].max():.0f}")

    # 检查是否有特定时间段导致的问题
    if 'fdate' in test_df.columns:
        problem_codes = problem_segments['segment_code'].dropna().tolist()
        problem_test = test_df[test_df['segment'].isin(problem_codes)]

        if len(problem_test) > 0 and 'fdate' in problem_test.columns:
            print(f"\n问题航段的航班日期分布:")
            dates = pd.to_datetime(problem_test['fdate'], errors='coerce')
            if dates.notna().any():
                print(f"  最早: {dates.min()}")
                print(f"  最晚: {dates.max()}")


def main():
    print("=" * 90)
    print("航段取消率差异检测")
    print("=" * 90)

    train_df, test_df = load_data()

    result = analyze_segments(train_df, test_df)

    critical, warning = print_problem_segments(result)

    analyze_problem_patterns(critical, warning, test_df)

    # 返回问题航段列表供后续使用
    print("\n" + "=" * 90)
    print("结论")
    print("=" * 90)

    if len(critical) > 0:
        print(f"\n发现 {len(critical)} 个严重差异航段，建议:")
        print("  1. 检查测试数据的采样是否有偏差")
        print("  2. 考虑在训练时对这些航段做特殊处理")
        print("  3. 或在评估时排除这些航段")

    if len(warning) > 0:
        print(f"\n发现 {len(warning)} 个警告差异航段，建议关注")

    return result


if __name__ == "__main__":
    main()
