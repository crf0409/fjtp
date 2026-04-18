import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ===============================
# 0) 模型与元数据文件路径
# ===============================
# 这些文件由离线训练脚本生成：
# - model.xgb.json：XGBoost 训练好的 Booster
# - model_meta.json：记录特征名顺序与航段取值列表(seg_levels)
MODEL_PATH = Path("model.xgb.json")
META_PATH  = Path("model_meta.json")

# ===============================
# 1) 与训练阶段一致的基础特征
# ===============================
# 注意：真实的 FEATURES = BASE_FEATS + 所有 one-hot 的 seg_xxx；
# FEATURES 的完整列表将从 model_meta.json 中加载并严格对齐。
BASE_FEATS = [
    "seatNum","advDays","bkdNum","loadFactor",
    "tktPrice","compPrice","priceDiff","estIncome",
    "estCost","estMargContr","hasPolicy","isExclusive",
    "loadFactorYoY","loadFactorMoM","loadFactorT7",
    "loadFactorT15","execRateYoY","execRateMoM",
    "cancelRateT30","cancelRateYoY"
]

# 全局状态：服务启动时加载并常驻内存
bst: Optional[xgb.Booster] = None          # 训练好的模型
FEATURES: Optional[List[str]] = None       # 训练时使用的完整特征名顺序（含 seg_xxx）
SEG_LEVELS: Optional[List[str]] = None     # 训练集中出现过的 segment 取值列表


# ===============================
# 2) 工具函数：宽松的布尔值解析
# ===============================
def _to_bool(v):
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
        if s in ("true","1","yes","y"):
            return True
        if s in ("false","0","no","n"):
            return False
        # 兼容中文值（尽管服务端主打英文输入，这里做鲁棒性处理）
        if s in ("有政策","是"):
            return True
        if s in ("无政策","否"):
            return False
    return np.nan


# ===============================
# 3) 预测前特征预处理（英文输入）
# ===============================
def preprocess_english(df: pd.DataFrame, seg_levels: List[str]):
    """
    将客户端英文 JSON 转成与训练一致的特征矩阵 X：
    1) 确保存在 segment、hasPolicy、isExclusive 等列
    2) 将 hasPolicy/isExclusive 解析为布尔并转数值
    3) 按“训练时记录的 seg_levels”固定生成 one-hot 列 seg_*
    4) 构造完整 feats = BASE_FEATS + seg_*
    5) 统一转为 float，缺失填 0
    """
    df = df.copy()

    # segment 缺失则置空串（后续 one-hot 时全为 0）
    if "segment" not in df.columns:
        df["segment"] = ""

    # 两个布尔字段的鲁棒解析；若缺失则给默认值
    if "hasPolicy" in df.columns:
        df["hasPolicy"] = df["hasPolicy"].apply(_to_bool)
    else:
        df["hasPolicy"] = False

    if "isExclusive" in df.columns:
        df["isExclusive"] = df["isExclusive"].apply(_to_bool)
    else:
        df["isExclusive"] = False

    # 依据训练时的 seg_levels 固定 one-hot 列集合，保证特征维度与顺序一致
    for s in seg_levels:
        df[f"seg_{s}"] = (df["segment"].astype(str) == str(s)).astype(int)

    # 组合完整的特征名列表（顺序稍后会以元数据中的 FEATURES 为准）
    feats = BASE_FEATS + [f"seg_{s}" for s in seg_levels]

    # 缺失列补齐为 0（防止客户端漏传某些数值字段）
    for c in feats:
        if c not in df.columns:
            df[c] = 0

    # 取特征列并做类型统一（bool->float，object 尽量解析为数值）
    X = df[feats].copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(float)
        elif X[c].dtype == "object":
            X[c] = pd.to_numeric(X[c], errors="coerce")

    # 缺失值统一填 0，并转 float
    X = X.fillna(0.0).astype(float)
    return X


# ===============================
# 4) 模型加载
# ===============================
def load_model():
    """
    从本地加载 Booster 与元数据：
    - model.xgb.json：模型参数
    - model_meta.json：包括 'features'（完整特征顺序）与 'seg_levels'
    成功则把全局变量 bst/FEATURES/SEG_LEVELS 赋值。
    """
    global bst, FEATURES, SEG_LEVELS
    if not (MODEL_PATH.exists() and META_PATH.exists()):
        return False

    # 载入 Booster
    booster = xgb.Booster()
    booster.load_model(str(MODEL_PATH))

    # 载入元数据：固定的特征顺序与 seg_levels
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    bst = booster
    FEATURES = meta["features"]
    SEG_LEVELS = meta["seg_levels"]
    return True


# ===============================
# 5) FastAPI 应用定义
# ===============================
app = FastAPI(title="Flight Cancelation API (Predict Only)", version="1.1.0")

# ------- Pydantic 请求/响应模型 -------
class PredictRequest(BaseModel):
    # 客户端传入 records：每条记录是一个字典（英文键名）
    records: List[Dict[str, Any]]

class PredictItem(BaseModel):
    # 返回给客户端的单条预测结果：
    # - result：取消概率百分数整数（四舍五入）
    # - desc：基于阈值的等级标签（高/中/低）
    result: int
    desc: str

class PredictList(BaseModel):
    # 多条记录时，返回列表包装
    predictions: List[PredictItem]


# ------- 应用事件：启动时加载模型 -------
@app.on_event("startup")
def _startup():
    ok = load_model()
    if not ok:
        # 仅打印警告，真正报错放到 /predict 里做（返回 400）
        print("WARNING: model or meta not found. Place model.xgb.json and model_meta.json next to server.py")


# ------- 健康检查 -------
@app.get("/health")
def health():
    """
    简单健康检查：
    - ok：服务启动正常
    - model_loaded：是否已成功加载模型与元数据
    """
    return {"ok": True, "model_loaded": bst is not None}


# ------- 预测接口 -------
@app.post("/predict", response_model=Union[PredictItem, PredictList])
def predict(req: PredictRequest):
    """
    预测入口：
    1) 检查模型是否已加载
    2) 将输入 JSON 转 DataFrame 并预处理（英文字段）
    3) 依据训练时的 FEATURES 对齐列顺序
    4) XGBoost 预测（输出 0~1 概率）
    5) 概率转百分数与等级标签：
       - p >= 0.75 -> "高"
       - p <= 0.20 -> "低"
       - 其余      -> "中"
    6) 若只有一条记录，直接返回对象；多条则返回 {predictions: [...]}
    """
    # 1) 防御：模型/特征未加载则拒绝
    if bst is None or FEATURES is None or SEG_LEVELS is None:
        raise HTTPException(status_code=400, detail="Model not loaded. Please place model.xgb.json & model_meta.json.")

    # 2) JSON -> DataFrame，并做与训练一致的特征工程
    df = pd.DataFrame(req.records)
    X = preprocess_english(df, SEG_LEVELS)

    # 3) 非常关键：严格按训练时的 FEATURES 顺序重排特征列
    #    缺失列填 0，避免客户端漏传引发维度错位
    X = X.reindex(columns=FEATURES, fill_value=0.0)

    # 4) 构造 DMatrix 并预测概率
    dtest = xgb.DMatrix(X, feature_names=FEATURES)
    probs = bst.predict(dtest)

    # 5) 概率 -> {result, desc}
    def to_item(p: float) -> Dict[str, Any]:
        # 百分数整数（四舍五入）
        pct = int(round(float(p) * 100))
        # 等级标签阈值（与业务约定一致；如需改为 0-0.10/0.30-0.60/0.80-1.00，请告知）
        if p >= 0.75:
            desc = "高"
        elif p <= 0.20:
            desc = "低"
        else:
            desc = "中"
        return {"result": pct, "desc": desc}

    items = [to_item(p) for p in probs]

    # 6) 单条输入 -> 直接返回对象；多条 -> 返回列表包装
    if len(items) == 1:
        return PredictItem(**items[0])
    return PredictList(predictions=[PredictItem(**it) for it in items])
