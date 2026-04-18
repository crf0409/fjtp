"""模型实现（GPU 加速）"""

# XGBoost - pip 版本支持 GPU
from .xgboost_model import XGBoostModel

# PyTorch - 需要 cuda 版本
try:
    from .pytorch_model import PyTorchMLPModel
except ImportError:
    pass

# 深度学习校准模型
try:
    from .deep_calibrated_model import (
        DeepCalibratedModel,
        DeepCalibratedLarge,
        DeepCalibratedEnsemble,
    )
except ImportError:
    pass

# LightGBM - pip 版本不支持 GPU，需要单独编译
# try:
#     from .lightgbm_model import LightGBMModel
# except ImportError:
#     pass

__all__ = ["XGBoostModel"]
