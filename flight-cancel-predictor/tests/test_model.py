"""模型测试"""

import sys
from pathlib import Path

# 添加 src 到路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_model_registry():
    """测试模型注册"""
    from flight_predictor.ml.registry import ModelRegistry
    from flight_predictor.ml import models  # noqa

    assert "xgboost" in ModelRegistry.list_models()


def test_data_loader_registry():
    """测试数据加载器注册"""
    from flight_predictor.data.registry import DataLoaderRegistry
    from flight_predictor.data import flight_loader  # noqa

    assert "flight" in DataLoaderRegistry.list_loaders()


def test_predictor_load():
    """测试模型加载"""
    from flight_predictor.ml.model import Predictor
    from flight_predictor.core.config import settings

    predictor = Predictor()
    loaded = predictor.load()

    # 如果模型文件存在则应该加载成功
    if settings.model_path.exists() and settings.meta_path.exists():
        assert loaded
        assert predictor.is_loaded


def test_prediction():
    """测试预测功能"""
    from flight_predictor.ml.model import Predictor
    from flight_predictor.core.config import settings

    if not (settings.model_path.exists() and settings.meta_path.exists()):
        return  # 跳过

    predictor = Predictor()
    predictor.load()

    results = predictor.predict([{
        "segment": "西安=深圳",
        "seatNum": 180,
        "advDays": 7,
        "bkdNum": 120,
        "loadFactor": 66.7,
        "tktPrice": 980,
        "compPrice": 920,
        "priceDiff": 60,
        "estIncome": 100000,
        "estCost": 70000,
        "estMargContr": 30000,
        "hasPolicy": True,
        "isExclusive": False,
        "loadFactorYoY": 5.0,
        "loadFactorMoM": 2.0,
        "loadFactorT7": 62.0,
        "loadFactorT15": 60.0,
        "execRateYoY": 98.0,
        "execRateMoM": 0.5,
        "cancelRateT30": 1.2,
        "cancelRateYoY": 1.0
    }])

    assert len(results) == 1
    assert 0 <= results[0].percent <= 100
    assert results[0].level in ("高", "中", "低")
