"""
工具函数模块。

text_utils.py       — 中文数字转换、法条结构正则、文本清洗
embedding_utils.py  — Embedding 模型单例、批量编码、设备检测
"""

from app.utils.text_utils import (
    cn_to_arabic,
    arabic_to_cn,
    extract_article_number,
    is_article_start,
    is_chapter_start,
    normalize_legal_text,
    truncate_for_display,
    ARTICLE_PATTERN,
    CHAPTER_PATTERN,
    SECTION_PATTERN,
)

from app.utils.embedding_utils import (
    detect_device,
    get_embedding_model,
    encode_batch,
    encode_query,
    encode_documents,
)

__all__ = [
    # text_utils
    "cn_to_arabic", "arabic_to_cn",
    "extract_article_number", "is_article_start", "is_chapter_start",
    "normalize_legal_text", "truncate_for_display",
    "ARTICLE_PATTERN", "CHAPTER_PATTERN", "SECTION_PATTERN",
    # embedding_utils
    "detect_device", "get_embedding_model",
    "encode_batch", "encode_query", "encode_documents",
]
