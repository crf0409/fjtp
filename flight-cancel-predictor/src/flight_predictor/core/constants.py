"""常量定义"""

# 基础数值/布尔特征（除去航段 one-hot）
BASE_FEATURES = [
    "seatNum", "advDays", "bkdNum", "loadFactor",
    "tktPrice", "compPrice", "priceDiff", "estIncome",
    "estCost", "estMargContr", "hasPolicy", "isExclusive",
    "loadFactorYoY", "loadFactorMoM", "loadFactorT7",
    "loadFactorT15", "execRateYoY", "execRateMoM",
    "cancelRateT30", "cancelRateYoY"
]

# 原始 CSV 中文列名到英文的映射
COLUMN_MAPPING = {
    "预测日期": "cdate",
    "航班日期": "fdate",
    "航班号": "fnum",
    "时刻": "depTime",
    "航段": "segment",
    "可用座位数": "seatNum",
    "提前天数": "advDays",
    "已售人数": "bkdNum",
    "客座率%": "loadFactor",
    "价格": "tktPrice",
    "价格.1": "compPrice",
    "价格.2": "priceDiff",
    "预估收入": "estIncome",
    "预估成本": "estCost",
    "预估边贡": "estMargContr",
    "政策状态": "hasPolicy",
    "是否独飞": "isExclusive",
    "同比客座%": "loadFactorYoY",
    "环比客座%": "loadFactorMoM",
    "历史T-7客座%": "loadFactorT7",
    "历史T-15客座%": "loadFactorT15",
    "同比执行率%": "execRateYoY",
    "环比执行率%": "execRateMoM",
    "近30日取消率%": "cancelRateT30",
    "历史同期取消率%": "cancelRateYoY",
    "是否取消": "label"
}

# 风险等级描述
RISK_LEVELS = {
    "high": "高",
    "medium": "中",
    "low": "低"
}
