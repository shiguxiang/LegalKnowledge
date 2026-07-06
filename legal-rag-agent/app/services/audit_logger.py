"""
审计日志服务。

记录所有问答交互（脱敏后），用于合规审计和质量监控。

每条审计记录包含:
  - 请求时间、用户标识
  - 脱敏后的问题和答案
  - 引用的法条列表
  - 检索耗时、LLM 耗时
  - 意图分类结果、检索文档数量

输出: logs/audit.log（JSON 格式，每行一条记录）
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Optional

from app.core.logging import get_audit_logger


async def log_qa_interaction(
    question: str,
    answer: str,
    citations: list[dict],
    intent: str = "",
    retrieved_count: int = 0,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    retrieval_ms: float = 0,
    generation_ms: float = 0,
) -> None:
    """记录一次问答交互到审计日志。

    所有 PII 在执行脱敏后记录。
    """
    from app.middleware.pii_redactor import redact_text

    audit = get_audit_logger()

    audit.info(
        "",
        extra={
            "event": "qa_interaction",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_id": user_id or "anonymous",
            "session_id": session_id or "",
            "question": redact_text(question),
            "answer_preview": redact_text(answer[:500]),
            "answer_length": len(answer),
            "citations_count": len(citations),
            "cited_articles": [
                f"{c.get('law_name', '')} {c.get('article_label', '')}"
                for c in citations[:10]
            ],
            "intent": intent,
            "retrieved_count": retrieved_count,
            "retrieval_ms": round(retrieval_ms, 1),
            "generation_ms": round(generation_ms, 1),
        },
    )


class AuditTimer:
    """审计计时器 — 用于测量检索和生成阶段的耗时。"""

    def __init__(self):
        self._start = time.time()
        self._marks: dict[str, float] = {}

    def mark(self, name: str) -> None:
        self._marks[name] = (time.time() - self._start) * 1000

    @property
    def elapsed_ms(self) -> float:
        return (time.time() - self._start) * 1000
