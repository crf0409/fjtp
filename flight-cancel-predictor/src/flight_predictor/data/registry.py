"""数据加载器注册表"""

from typing import Dict, Type

from .base import BaseDataLoader


class DataLoaderRegistry:
    """数据加载器注册表"""

    _loaders: Dict[str, Type[BaseDataLoader]] = {}

    @classmethod
    def register(cls, name: str):
        """装饰器：注册数据加载器"""
        def decorator(loader_class: Type[BaseDataLoader]):
            loader_class.name = name
            cls._loaders[name] = loader_class
            return loader_class
        return decorator

    @classmethod
    def get(cls, name: str) -> BaseDataLoader:
        """获取数据加载器实例"""
        if name not in cls._loaders:
            available = ", ".join(cls._loaders.keys()) or "无"
            raise ValueError(f"未知数据加载器: {name}。可用: {available}")
        return cls._loaders[name]()

    @classmethod
    def list_loaders(cls) -> list:
        """列出所有可用数据加载器"""
        return list(cls._loaders.keys())


def get_loader(name: str) -> BaseDataLoader:
    """获取数据加载器的快捷方法"""
    return DataLoaderRegistry.get(name)
