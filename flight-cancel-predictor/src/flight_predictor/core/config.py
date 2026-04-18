"""配置管理"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    """应用配置"""

    # 项目根目录
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent.parent.parent)

    # 模型文件路径
    @property
    def model_path(self) -> Path:
        return self.base_dir / "models" / "model.xgb.json"

    @property
    def meta_path(self) -> Path:
        return self.base_dir / "models" / "model_meta.json"

    @property
    def data_path(self) -> Path:
        return self.base_dir / "data" / "merged.csv"

    # 预测阈值
    high_threshold: float = 0.75
    low_threshold: float = 0.20


settings = Settings()
