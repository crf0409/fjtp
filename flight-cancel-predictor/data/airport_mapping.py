"""
机场三字码到城市名的映射表

用于将测试数据中的机场三字码（如 XIY-PEK）
转换为训练数据中的城市名格式（如 西安=北京）
"""

# 常见中国机场三字码 -> 城市名映射
AIRPORT_TO_CITY = {
    # 华北
    "PEK": "首都", "PKX": "大兴",  # 首都/大兴机场
    "TSN": "天津",
    "TYN": "太原",
    "SJW": "石家庄",
    "HET": "呼和浩特",

    # 东北
    "SHE": "沈阳",
    "DLC": "大连",
    "CGQ": "长春",
    "HRB": "哈尔滨",

    # 华东
    "SHA": "虹桥", "PVG": "浦东",  # 虹桥/浦东机场
    "NKG": "南京",
    "HGH": "杭州",
    "CZX": "常州",
    "NGB": "宁波",
    "WUX": "无锡",
    "HFE": "合肥",
    "FOC": "福州",
    "XMN": "厦门",
    "JJN": "泉州",
    "TNA": "济南",
    "TAO": "青岛",
    "YNT": "烟台",
    "WEH": "威海",
    "LYI": "临沂",
    "YTY": "扬州泰州",
    "HYN": "台州",

    # 华中
    "CGO": "郑州",
    "WUH": "武汉",
    "CSX": "长沙",
    "NNG": "南宁",
    "KWL": "桂林",
    "XFN": "襄阳",
    "SHS": "荆州",
    "WDS": "十堰",

    # 华南
    "CAN": "广州",
    "SZX": "深圳",
    "ZUH": "珠海",
    "HAK": "海口",
    "SYX": "三亚",
    "SWA": "揭阳",
    "HUZ": "惠州",

    # 西南
    "CTU": "成都", "TFU": "天府",  # 双流/天府（天府机场单独映射）
    "CKG": "重庆",
    "KMG": "昆明",
    "LPF": "六盘水",
    "KWE": "贵阳",
    "BPX": "昌都",
    "LXA": "拉萨",
    "PZI": "攀枝花",
    "RKZ": "日喀则",

    # 西北
    "XIY": "西安",
    "LHW": "兰州",
    "INC": "银川",
    "XNN": "西宁",
    "URC": "乌鲁木齐",
    "YIW": "义乌",
    "GYU": "固原",
    "YZY": "张掖",
    "KRL": "库尔勒",
    "KRY": "克拉玛依",
    "HTN": "和田",
    "BPL": "博乐",
    "XY": "信阳",  # 信阳明港机场

    # 其他
    "TVS": "唐山",
    "YBP": "宜宾",
    "JZH": "九寨沟",
    "NAO": "南充",
    "DSN": "鄂尔多斯",
    "WNZ": "温州",
    "NTG": "南通",
    "JDZ": "景德镇",
    "LYA": "洛阳",
    "WDS": "武当山",
    "ENH": "恩施",
    "ZYI": "遵义",
    "AKU": "阿克苏",
    "HYN": "黄岩",
    "JUZ": "衢州",
    "KHN": "南昌",
    "NNY": "南阳",
    "SHP": "秦皇岛",
    "TEN": "铜仁",
    "WEF": "潍坊",
    "WXN": "万州",
    "XFN": "襄阳",
    "XIL": "锡林浩特",
    "YCU": "运城",
    "YNZ": "盐城",
    "YUS": "玉树",
    "ZHA": "湛江",
    "ZHY": "中卫",
    "BSD": "保山",
    "DAT": "大同",
    "DYG": "张家界",
    "JGN": "嘉峪关",
    "JNG": "济宁",
    "JZG": "九寨沟",
    "LLV": "吕梁",
    "NZH": "满洲里",
    "SHS": "荆州",
    "TNH": "通化",
    "YIH": "宜昌",
    "YIN": "伊宁",
    "YNJ": "延吉",
    "BHY": "北海",
    "DLU": "大理",
    "DNH": "敦煌",
    "HEK": "黑河",
    "HLD": "呼伦贝尔",
    "JHG": "西双版纳",
    "JIU": "九江",
    "LJG": "丽江",
    "LYG": "连云港",
    "MDG": "牡丹江",
    "MIG": "绵阳",
    "NLH": "宁蒗",
    "RIZ": "日照",
    "TGO": "通辽",
    "WUS": "武夷山",
    "XIC": "西昌",
    "XUZ": "徐州",
    "YIC": "宜春",
    "ZAT": "昭通",

    # 补充的机场
    "CIH": "长治",
    "LZH": "柳州",
    "TCZ": "腾冲",
    "ENY": "延安",
    "HJJ": "怀化",
    "SQD": "上饶",
    "UYN": "榆林",
    "LLF": "永州",
    "DQA": "大庆",
    "BFJ": "毕节",
    "HCZ": "黄山",
    "GXH": "广汉",
    "QSZ": "且末",
    "YYA": "岳阳",
    "LZO": "泸州",
    "TXN": "黄山",
    "HMI": "哈密",
    "HNY": "衡阳",
    "BAV": "包头",
    "YLX": "忻州",
    "ACX": "兴义",
    "AQG": "安庆",
    "KCA": "库车",
    "LHR": "希思罗",  # 伦敦希思罗
    "CDG": "戴高乐",  # 巴黎
    "KUL": "吉隆坡",
    "DMK": "廊曼",  # 曼谷廊曼
    "SGN": "新山一",  # 胡志明市
    "WGN": "文山",
    "KRL": "库尔勒",
    "CIF": "赤峰",
    "HSC": "韶关",
    "BZX": "巴中",
    "JUH": "池州",
    "WMT": "渭南",
    "KOW": "赣州",
    "DOY": "东营",
    "JGS": "井冈山",
    "DXJ": "夏河",
    "KHG": "喀什",
    "UCB": "二连浩特",
}

# 反向映射：城市名 -> 机场三字码列表
CITY_TO_AIRPORTS = {}
for airport, city in AIRPORT_TO_CITY.items():
    if city not in CITY_TO_AIRPORTS:
        CITY_TO_AIRPORTS[city] = []
    CITY_TO_AIRPORTS[city].append(airport)


def convert_segment(segment_code: str) -> str:
    """
    将机场三字码格式的航段转换为城市名格式

    Args:
        segment_code: 如 "XIY-PEK" 或 "HFE-XIY"

    Returns:
        如 "西安=北京" 或 None（如果无法转换）
    """
    if "-" in segment_code:
        parts = segment_code.split("-")
        if len(parts) == 2:
            dep, arr = parts
            dep_city = AIRPORT_TO_CITY.get(dep)
            arr_city = AIRPORT_TO_CITY.get(arr)
            if dep_city and arr_city:
                return f"{dep_city}={arr_city}"
    return None


def convert_segment_reverse(segment_city: str) -> list:
    """
    将城市名格式的航段转换为可能的机场三字码格式列表

    Args:
        segment_city: 如 "西安=北京"

    Returns:
        如 ["XIY-PEK", "XIY-PKX"] 或空列表
    """
    if "=" in segment_city:
        parts = segment_city.split("=")
        if len(parts) == 2:
            dep_city, arr_city = parts
            dep_airports = CITY_TO_AIRPORTS.get(dep_city, [])
            arr_airports = CITY_TO_AIRPORTS.get(arr_city, [])
            results = []
            for dep in dep_airports:
                for arr in arr_airports:
                    results.append(f"{dep}-{arr}")
            return results
    return []


if __name__ == "__main__":
    # 测试
    print("测试航段转换:")
    test_cases = ["XIY-PEK", "HFE-XIY", "HAK-XIY", "YTY-XIY", "PKX-XIY"]
    for code in test_cases:
        city = convert_segment(code)
        print(f"  {code} -> {city}")
