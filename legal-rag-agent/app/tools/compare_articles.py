"""
工具: 多法条对比分析。

当案件涉及多条法律的竞合或需要对比分析时使用。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field

logger = logging.getLogger("legal_rag_agent.tools")

_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "parsed"


class CompareArticlesInput(BaseModel):
    """compare_articles 工具的输入 schema。"""
    article_refs: list[dict] = Field(
        description="要对比的法条列表。每项包含 law_name (法律简称) 和 article_number (条款号)。"
                    "例如: [{'law_name': '刑法', 'article_number': 232}, "
                    "{'law_name': '刑法', 'article_number': 233}]"
    )


def _find_article(law_name: str, article_number: int) -> dict | None:
    """查找指定法条。"""
    for f in _DATA_DIR.glob("*.json"):
        if f.name.startswith("_"):
            continue
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)

        if law_name not in data.get("title", "") and data.get("title", "") not in law_name:
            continue

        for chapter in data.get("chapters", []):
            for article in chapter["articles"]:
                if article["article_no"] == article_number:
                    return {
                        "law_title": data["title"],
                        "article_label": article["article_label"],
                        "content": article.get("content", ""),
                        "chapter_title": chapter.get("chapter_title", ""),
                        "effective_date": data.get("effective_date", ""),
                    }
    return None


@tool(args_schema=CompareArticlesInput)
def compare_articles(article_refs: list[dict]) -> str:
    """并排对比多条法律条文，分析异同和适用关系。

    使用场景:
      - 同一行为可能触犯多条法律（法条竞合）
      - 对比刑法中相似罪名的构成要件（如 盗窃 vs 抢劫 vs 抢夺）
      - 对比不同法律对同一事项的规定

    注意: 对比 2-4 条为宜，太多会降低分析质量。
    """
    try:
        if not article_refs:
            return "未指定要对比的法条。请提供至少两条法条的引用。"

        found_articles = []
        not_found = []

        for ref in article_refs:
            law_name = ref.get("law_name", "")
            article_number = ref.get("article_number", 0)
            result = _find_article(law_name, article_number)

            if result:
                found_articles.append(result)
            else:
                not_found.append(f"{law_name} 第{article_number}条")

        if not_found:
            return f"以下法条未找到: {', '.join(not_found)}"

        if len(found_articles) < 2:
            return "至少需要两条法条才能对比。请使用 lookup_article 查询单条法条。"

        # 格式化对比输出
        output_parts = ["=== 法条对比分析 ===\n"]

        for i, art in enumerate(found_articles, start=1):
            output_parts.append(
                f"┌─ 法条 {i} ─────────────────────────────\n"
                f"│ 法律: {art['law_title']} ({art['effective_date']})\n"
                f"│ 条款: {art['article_label']}\n"
                f"│ 章节: {art['chapter_title']}\n"
                f"│ 原文:\n"
                f"│   {art['content'][:500]}\n"
                f"└──────────────────────────────────────────\n"
            )

        output_parts.append(
            "\n对比提示:\n"
            "- 请从构成要件、法律后果、适用条件三个维度对比以上条文\n"
            "- 注意各条文之间的竞合关系（特别法优于一般法 / 重法优于轻法）\n"
            "- 明确适用的优先级顺序"
        )

        return "\n".join(output_parts)

    except Exception as e:
        logger.error("compare_articles 工具调用失败: %s", e)
        return f"对比失败: {str(e)}"
