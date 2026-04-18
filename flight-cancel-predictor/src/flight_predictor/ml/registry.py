"""模型注册表 - 管理所有可用的模型实现"""

from typing import Dict, Type

from .base import BaseModel


class ModelRegistry:
    """
    模型注册表

    使用方法：
        # 注册模型
        @ModelRegistry.register("xgboost")
        class XGBoostModel(BaseModel):
            ...

        # 获取模型
        model = ModelRegistry.get("xgboost")
    """

    _models: Dict[str, Type[BaseModel]] = {}

    @classmethod
    def register(cls, name: str):
        """装饰器：注册模型类"""
        def decorator(model_class: Type[BaseModel]):
            model_class.name = name
            cls._models[name] = model_class
            return model_class
        return decorator

    @classmethod
    def get(cls, name: str) -> BaseModel:
        """获取模型实例"""
        if name not in cls._models:
            available = ", ".join(cls._models.keys()) or "无"
            raise ValueError(f"未知模型: {name}。可用模型: {available}")
        return cls._models[name]()

    @classmethod
    def list_models(cls) -> list:
        """列出所有可用模型"""
        return list(cls._models.keys())


def get_model(name: str) -> BaseModel:
    """获取模型实例的快捷方法"""
    return ModelRegistry.get(name)
