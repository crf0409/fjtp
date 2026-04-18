"""命令行入口"""

import argparse
import json
import sys
from pathlib import Path

from .core.config import settings


def run_train():
    """训练模型"""
    parser = argparse.ArgumentParser(description="训练航班取消预测模型")
    parser.add_argument("--csv", default=str(settings.data_path), help="训练数据 CSV 路径")
    parser.add_argument("--model", default=str(settings.model_path), help="模型保存路径")
    parser.add_argument("--meta", default=str(settings.meta_path), help="元数据保存路径")
    parser.add_argument("--model-type", default="xgboost", help="模型类型")
    parser.add_argument("--loader-type", default="flight", help="数据加载器类型")
    parser.add_argument("--test-size", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--no-oversample", action="store_true", help="禁用过采样")
    parser.add_argument("--list-models", action="store_true", help="列出可用模型")
    parser.add_argument("--list-loaders", action="store_true", help="列出可用数据加载器")
    args = parser.parse_args()

    if args.list_models:
        from .ml.registry import ModelRegistry
        from .ml import models  # noqa: 触发注册
        print("可用模型:", ", ".join(ModelRegistry.list_models()))
        return

    if args.list_loaders:
        from .data.registry import DataLoaderRegistry
        from .data import flight_loader  # noqa: 触发注册
        print("可用数据加载器:", ", ".join(DataLoaderRegistry.list_loaders()))
        return

    from .ml.training import train

    result = train(
        data_path=Path(args.csv),
        model_path=Path(args.model),
        meta_path=Path(args.meta),
        model_type=args.model_type,
        loader_type=args.loader_type,
        test_size=args.test_size,
        oversample=not args.no_oversample
    )

    print("训练完成:")
    print(f"  模型: {result.model_path}")
    print(f"  元数据: {result.meta_path}")
    for k, v in result.metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    if result.extra:
        print(f"  训练样本: {result.extra.get('train_samples', 'N/A')}")
        print(f"  验证样本: {result.extra.get('val_samples', 'N/A')}")


def run_predict():
    """执行预测"""
    parser = argparse.ArgumentParser(description="航班取消预测")
    parser.add_argument("--input", "-i", required=True, help="输入 CSV 文件路径")
    parser.add_argument("--output", "-o", help="输出 CSV 文件路径")
    parser.add_argument("--model", default=str(settings.model_path), help="模型文件路径")
    parser.add_argument("--meta", default=str(settings.meta_path), help="元数据文件路径")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    parser.add_argument("--model-type", help="指定模型类型（默认自动检测）")
    args = parser.parse_args()

    from .ml.model import Predictor

    predictor = Predictor()
    if not predictor.load(Path(args.model), Path(args.meta), args.model_type):
        print("错误: 无法加载模型文件", file=sys.stderr)
        sys.exit(1)

    result_df = predictor.predict_from_csv(Path(args.input))

    if args.output:
        result_df.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"预测结果已保存: {args.output}")
    elif args.json:
        records = result_df[["predict_prob", "predict_pct", "predict_level"]].to_dict(orient="records")
        print(json.dumps(records, ensure_ascii=False, indent=2))
    else:
        print(result_df[["predict_pct", "predict_level"]].to_string())


def main():
    """主入口"""
    parser = argparse.ArgumentParser(
        description="航班取消预测工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  训练模型:
    python -m flight_predictor train --csv data/merged.csv

  预测:
    python -m flight_predictor predict -i input.csv -o output.csv

  列出可用模型:
    python -m flight_predictor train --list-models
"""
    )
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    subparsers.add_parser("train", help="训练模型")
    subparsers.add_parser("predict", help="执行预测")

    args, remaining = parser.parse_known_args()

    if args.command == "train":
        sys.argv = [sys.argv[0]] + remaining
        run_train()
    elif args.command == "predict":
        sys.argv = [sys.argv[0]] + remaining
        run_predict()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
