"""
法律文本通用工具函数。

被 data_processing/parser.py, app/tools/, app/rag/ 等多个模块共用。
"""

from __future__ import annotations

import re

# ============================================================================
# 中文数字 ↔ 阿拉伯数字
# ============================================================================

_CN_NUM_MAP: dict[str, int] = {
    "零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
    "十": 10, "百": 100, "千": 1000,
}

_ARABIC_TO_CN: dict[int, str] = {
    0: "零", 1: "一", 2: "二", 3: "三", 4: "四",
    5: "五", 6: "六", 7: "七", 8: "八", 9: "九",
    10: "十", 100: "百", 1000: "千",
}


def cn_to_arabic(cn: str) -> int:
    """中文数字 → 阿拉伯数字。

    支持: "一"→1, "十二"→12, "一百零一"→101, "四百五十二"→452
    """
    cn = cn.strip().replace(" ", "").replace("　", "")
    if not cn:
        return 0

    if len(cn) == 1:
        return _CN_NUM_MAP.get(cn, 0)

    result, current = 0, 0
    for ch in cn:
        val = _CN_NUM_MAP.get(ch, 0)
        if val >= 10:
            if current == 0:
                current = 1
            result += current * val
            current = 0
        else:
            if val == 0:
                current = 0
            else:
                current = val
    result += current
    return result


def arabic_to_cn(num: int) -> str:
    """阿拉伯数字 → 中文数字（用于法条编号生成）。

    支持: 1→"一", 12→"十二", 101→"一百零一", 452→"四百五十二"
    """
    if num <= 0:
        return "零"
    if num <= 10:
        return _ARABIC_TO_CN.get(num, str(num))

    parts = []
    if num >= 1000:
        q = num // 1000
        parts.append(_ARABIC_TO_CN[q] + "千")
        num %= 1000
    if num >= 100:
        b = num // 100
        parts.append(_ARABIC_TO_CN[b] + "百")
        num %= 100
        if num > 0 and num < 10:
            parts.append("零")
    if num >= 10:
        s = num // 10
        if s > 1:
            parts.append(_ARABIC_TO_CN[s])
        parts.append("十")
        num %= 10
    if num > 0:
        parts.append(_ARABIC_TO_CN[num])

    return "".join(parts)


# ============================================================================
# 法律文档结构识别
# ============================================================================

# 中文数字字符类（用于正则）
_CN_CHAR_CLASS = r"[零一二三四五六七八九十百千]+"

# 法条编号匹配: "第一条", "第十二条", "第二百三十二条", "第十七条之一"
ARTICLE_PATTERN = re.compile(
    r"第\s*(" + _CN_CHAR_CLASS + r")\s*条(?:之[" + _CN_CHAR_CLASS[1:-1] + r"])?"
)

# 编/章/节
PART_PATTERN = re.compile(r"第\s*(" + _CN_CHAR_CLASS + r")\s*编")
CHAPTER_PATTERN = re.compile(r"第\s*(" + _CN_CHAR_CLASS + r")\s*章")
SECTION_PATTERN = re.compile(r"^\s*第\s*(" + _CN_CHAR_CLASS + r")\s*节")


def extract_article_number(text: str) -> int:
    """从法条标签中提取阿拉伯数字编号。

    "第一条" → 1, "第二百三十二条" → 232
    """
    m = re.match(r"第(.+?)条", text)
    if not m:
        return 0
    return cn_to_arabic(m.group(1))


def is_article_start(text: str) -> bool:
    """判断文本是否为一条法律条文的开头。"""
    return bool(ARTICLE_PATTERN.match(text.strip()))


def is_chapter_start(text: str) -> bool:
    """判断文本是否为章标题。"""
    return bool(CHAPTER_PATTERN.match(text.strip()))


# ============================================================================
# 法律文本清洗
# ============================================================================

# 全角空格、中文标点规范化
_FULLWIDTH_SPACE = "　"


def normalize_legal_text(text: str) -> str:
    """法律文本标准化处理。"""
    # 全角空格 → 半角空格
    text = text.replace(_FULLWIDTH_SPACE, " ")
    # 统一换行
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 多余空白
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def truncate_for_display(text: str, max_chars: int = 200) -> str:
    """截断文本用于展示（保留完整句子）。"""
    if len(text) <= max_chars:
        return text
    # 尽量在句号处截断
    truncated = text[:max_chars]
    last_period = max(truncated.rfind("。"), truncated.rfind("；"), truncated.rfind("."))
    if last_period > max_chars // 2:
        return truncated[:last_period + 1] + "…"
    return truncated + "…"
