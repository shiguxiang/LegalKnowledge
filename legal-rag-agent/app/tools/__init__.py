"""
Agent 工具集 — LLM 可调用的法律工具。

工具设计原则:
  1. 每个工具做一件事，描述清晰（LLM 通过 description 理解何时调用）
  2. 输入参数有类型约束（Pydantic schema）
  3. 返回结构化结果 + 人类可读的摘要
  4. 工具之间独立，不互相依赖

LangChain 工具注册:
  使用 @tool 装饰器自动生成 OpenAI function-calling 兼容的 schema。
"""

from app.tools.search_law import search_law
from app.tools.lookup_article import lookup_article
from app.tools.check_timeliness import check_timeliness
from app.tools.compare_articles import compare_articles

# Agent 可用的工具清单
ALL_TOOLS = [search_law, lookup_article, check_timeliness, compare_articles]

__all__ = ["ALL_TOOLS", "search_law", "lookup_article", "check_timeliness", "compare_articles"]
