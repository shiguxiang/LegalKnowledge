"""
工具: 法律条文语义/关键词检索。

这是 Agent 最常用的工具 — 用户描述一个法律问题，Agent 用它搜索相关法条。
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

logger = logging.getLogger("legal_rag_agent.tools")


class SearchLawInput(BaseModel):
    """search_law 工具的输入 schema — LLM 看到这个来决定传什么参数。"""
    query: str = Field(
        description="检索查询文本。应包含关键法律概念或术语，"
                    "例如 '故意杀人罪量刑标准' 或 '劳动合同解除的条件'"
    )
    law_category: Optional[str] = Field(
        default=None,
        description="法律类别过滤。可选值: 刑事, 民事, 劳动, 行政, 诉讼程序。"
                    "如果不确定，留空表示不限制类别。"
    )
    top_k: int = Field(
        default=5,
        ge=1, le=20,
        description="返回的法条数量。简单问题用3-5条，复杂问题用5-10条。"
    )


@tool(args_schema=SearchLawInput)
async def search_law(
    query: str,
    law_category: Optional[str] = None,
    top_k: int = 5,
) -> str:
    """检索与中国法律相关的条文。

    使用场景:
      - 用户问 "XX行为犯法吗？" → 用问题核心概念搜索
      - 用户描述一个案情 → 搜索可能适用的法条
      - 用户问某个法律领域的通用规则 → 搜索该领域相关条款

    注意: 如果你已经知道具体的法条编号（如"刑法第232条"），
    请使用 lookup_article 工具直接查原文，而不是用本工具搜索。
    """
    try:
        from app.rag.base import get_rag_pipeline

        pipeline = await get_rag_pipeline()
        results = await pipeline.retrieve(query, top_k=top_k)

        if not results:
            return "未找到相关法律条文。请尝试调整检索词或用其他工具辅助查询。"

        # 格式化为 LLM 友好的文本
        output_parts = [f"检索到 {len(results)} 条相关法律条文:\n"]
        for i, r in enumerate(results, start=1):
            meta = r.get("metadata", {})
            output_parts.append(
                f"--- 结果 {i} (相关度: {r.get('score', 0):.4f}) ---\n"
                f"法律: {meta.get('doc_title', '')}\n"
                f"条款: {meta.get('article_label', '')}\n"
                f"章节: {meta.get('chapter_title', '')}\n"
                f"类别: {meta.get('law_category', '')}\n"
                f"原文: {r.get('content', '')}\n"
            )

        return "\n".join(output_parts)

    except Exception as e:
        logger.error("search_law 工具调用失败: %s", e)
        return f"检索失败: {str(e)}。请告知用户当前检索服务不可用。"
