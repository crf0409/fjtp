"""工具函数"""

import numpy as np


def to_bool(v) -> bool | float:
    """
    将多种可能的布尔表示统一为 True/False：
    - Python 布尔/数字：True/False 或 1/0
    - 英文字符串：'true'/'false'/'yes'/'no'/'1'/'0'
    - 兼容中文：'有政策'/'无政策'、'是'/'否'
    若无法解析，返回 np.nan（后续将被填充处理）。
    """
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(int(v))
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes", "y"):
            return True
        if s in ("false", "0", "no", "n"):
            return False
        # 兼容中文值
        if s in ("有政策", "是"):
            return True
        if s in ("无政策", "否"):
            return False
    return np.nan
