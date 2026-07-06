"""
工具: 精确查询指定法律条款的原文。

当 Agent 已经知道法律名称和条款号时，用此工具直接获取原文。
比 search_law 更精确，适合验证引用、对比条文。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field

logger = logging.getLogger("legal_rag_agent.tools")

# 预加载解析后的法律数据（只读，不占内存）
_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "parsed"
_ARTICLE_CACHE: dict[str, dict] = {}


def _load_law_data(law_name: str) -> dict | None:
    """按法律名称加载解析后的 JSON 数据。"""
    if law_name in _ARTICLE_CACHE:
        return _ARTICLE_CACHE[law_name]

    # 模糊匹配文件名
    for f in _DATA_DIR.glob("*.json"):
        if f.name.startswith("_"):
            continue
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        title = data.get("title", "")
        # 支持简写匹配："刑法" → "中华人民共和国刑法"
        if law_name in title or title in law_name:
            _ARTICLE_CACHE[law_name] = data
            return data

    return None


class LookupArticleInput(BaseModel):
    """lookup_article 工具的输入 schema。"""
    law_name: str = Field(
        description="法律名称。支持全称或简称，如 '中华人民共和国刑法' 或 '刑法'"
    )
    article_number: int = Field(
        description="条款编号（阿拉伯数字），如 232 表示第232条"
    )
    include_neighbors: bool = Field(
        default=False,
        description="是否同时返回相邻条款（前一条和后一条），用于理解上下文"
    )


@tool(args_schema=LookupArticleInput)
def lookup_article(
    law_name: str,
    article_number: int,
    include_neighbors: bool = False,
) -> str:
    """精确查询指定法律条款的完整原文。

    使用场景:
      - Agent 需要验证某条法律的准确措辞
      - 用户问 "刑法第232条是什么？"
      - Agent 从 search_law 知道了条款号，需要看完整原文
      - 需要对比两条相邻法条的区别

    与 search_law 的区别:
      search_law 是模糊搜索（可能返回不相关的结果）
      lookup_article 是精确查询（只返回指定条款）
    """
    try:
        data = _load_law_data(law_name)
        if not data:
            return (
                f"未找到法律 '{law_name}'。\n"
                f"可用的法律包括: 刑法, 劳动合同法, 民事诉讼法, 监狱法, 社会救助法。\n"
                f"请先使用 search_law 确认正确的法律名称。"
            )

        target_article = None
        all_articles = []

        for chapter in data.get("chapters", []):
            for article in chapter["articles"]:
                all_articles.append({
                    "article_no": article["article_no"],
                    "article_label": article["article_label"],
                    "content": article.get("content", ""),
                    "chapter_title": chapter.get("chapter_title", ""),
                })
                if article["article_no"] == article_number:
                    target_article = all_articles[-1]

        if not target_article:
            # 给出最近的条款编号提示
            nearby = sorted(all_articles, key=lambda a: abs(a["article_no"] - article_number))[:3]
            hints = "\n".join(
                f"  - {a['article_label']} ({a['chapter_title']})"
                for a in nearby
            )
            return (
                f"未找到 '{law_name}' 第{article_number}条。\n"
                f"该法律最近的条款:\n{hints}\n"
                f"请核实条款编号后重试。"
            )

        output = (
            f"【{data['title']}】\n"
            f"章节: {target_article['chapter_title']}\n"
            f"条款: {target_article['article_label']}\n"
            f"原文:\n{target_article['content']}\n"
        )

        # 可选：附加相邻条款
        if include_neighbors:
            for a in all_articles:
                if a["article_no"] == article_number - 1:
                    output += f"\n--- 前一条 ({a['article_label']}) ---\n{a['content'][:300]}\n"
                if a["article_no"] == article_number + 1:
                    output += f"\n--- 后一条 ({a['article_label']}) ---\n{a['content'][:300]}\n"

        return output

    except Exception as e:
        logger.error("lookup_article 工具调用失败: %s", e)
        return f"查询失败: {str(e)}"
