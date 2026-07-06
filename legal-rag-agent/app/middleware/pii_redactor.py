"""
个人信息（PII）脱敏中间件。

在请求日志和审计记录中自动脱敏:
  - 身份证号: 440106199001011234 → [REDACTED_ID_CARD]
  - 手机号:   13800138000 → [REDACTED_PHONE]
  - 电子邮箱: user@example.com → [REDACTED_EMAIL]

不作为 HTTP 中间件（不修改请求/响应体），而是作为工具函数供各处调用。
"""

from __future__ import annotations

import re

# --- PII 正则可配置 ---

PII_PATTERNS: dict[str, re.Pattern] = {
    "ID_CARD": re.compile(r"\b\d{17}[\dXx]\b"),
    "PHONE": re.compile(r"\b1[3-9]\d{9}\b"),
    "EMAIL": re.compile(r"\b[\w.\-]+@[\w.\-]+\.\w{2,}\b"),
}


def redact_text(text: str) -> str:
    """对文本中的 PII 进行脱敏处理。

    注意: 在法律场景中，用户可能在案情描述中包含真实个人信息。
    这些信息不应出现在日志、审计记录或 LLM 请求中。

    Args:
        text: 原始文本

    Returns:
        脱敏后的文本
    """
    for pii_type, pattern in PII_PATTERNS.items():
        text = pattern.sub(f"[REDACTED_{pii_type}]", text)
    return text


def redact_dict(data: dict) -> dict:
    """递归脱敏字典中所有字符串值。"""
    result = {}
    for key, value in data.items():
        if isinstance(value, str):
            result[key] = redact_text(value)
        elif isinstance(value, dict):
            result[key] = redact_dict(value)
        elif isinstance(value, list):
            result[key] = [
                redact_dict(item) if isinstance(item, dict)
                else redact_text(item) if isinstance(item, str)
                else item
                for item in value
            ]
        else:
            result[key] = value
    return result
