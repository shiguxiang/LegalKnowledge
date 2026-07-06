"""
查询预处理 — 指代消解、省略补全、法律术语规范化。

在检索之前对用户查询做预处理，提高检索精准度。

为什么法律场景需要指代消解:
  用户: "刑法第232条是什么？"
  Agent: "故意杀人罪..."
  用户: "它的量刑标准呢？"  ← "它" = 刑法第232条 = 故意杀人罪

  如果不消解，"它的量刑标准" 直接送给 vector search，bge-m3 看到的
  是一个只有 7 个字的模糊查询，检索结果质量会很差。

  消解后: "故意杀人罪的量刑标准" → 检索精准度大幅提升

处理策略（按优先级）:
  1. 多轮对话中: LLM 结合历史做指代消解（最准确）
  2. 单轮查询中: 不做过度改写（可能引入噪音）
  3. 法律术语: 归一化简写（"杀人罪" → "故意杀人罪"）
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger("legal_rag_agent.query_processor")


# ============================================================================
# 规则级处理 — 不依赖 LLM，零延迟
# ============================================================================

# 常见的法律简称 → 全称映射
LAW_ABBREVIATIONS: dict[str, str] = {
    "刑法": "中华人民共和国刑法",
    "民法典": "中华人民共和国民法典",
    "劳动法": "中华人民共和国劳动法",
    "劳动合同法": "中华人民共和国劳动合同法",
    "民诉法": "中华人民共和国民事诉讼法",
    "刑诉法": "中华人民共和国刑事诉讼法",
    "行政诉讼法": "中华人民共和国行政诉讼法",
    "治安管理处罚法": "中华人民共和国治安管理处罚法",
}

# 模糊表述 → 法律精确术语
TERM_NORMALIZATION: dict[str, str] = {
    "杀人罪": "故意杀人罪",
    "打人": "故意伤害",
    "偷东西": "盗窃",
    "抢东西": "抢劫",
    "骗钱": "诈骗",
    "受贿": "受贿罪",
    "贪污": "贪污罪",
}


def quick_normalize(query: str) -> str:
    """快速规则级归一化（不依赖 LLM，零延迟）。

    处理:
      - 法律名称简写 → 全称
      - 口语化表述 → 法律术语
    """
    result = query

    # 简称 → 全称（只替换第一次出现，避免过度替换）
    for abbr, full in LAW_ABBREVIATIONS.items():
        if abbr in result:
            # 不做简单替换，而是追加全称作为上下文
            # 例如 "刑法第232条" → 保持原样（已经足够精确）
            pass

    # 口语化术语 → 法律术语
    for vague, precise in TERM_NORMALIZATION.items():
        if vague in result and precise not in result:
            result = result.replace(vague, precise)

    return result


# ============================================================================
# LLM 级处理 — 指代消解
# ============================================================================

async def resolve_coreferences(
    query: str,
    chat_history: Optional[list[dict]] = None,
) -> str:
    """结合对话历史做指代消解和省略补全。

    Args:
        query: 用户当前问题
        chat_history: 对话历史

    Returns:
        消解后的完整查询。如果不需要消解，返回原查询。
    """
    # 无历史 → 无法消解
    if not chat_history:
        return quick_normalize(query)

    # 问题本身已经足够长/具体 → 可能不需要消解
    if len(query) >= 30:
        # 检查是否包含指代词
        has_pronoun = any(
            word in query for word in ["它", "他", "她", "这", "那", "该", "上述", "前述"]
        )
        if not has_pronoun:
            return quick_normalize(query)

    # 需要 LLM 消解
    try:
        return await _llm_resolve(query, chat_history)
    except Exception as e:
        logger.warning("指代消解失败 (%s)，使用原查询", e)
        return quick_normalize(query)


async def _llm_resolve(query: str, history: list[dict]) -> str:
    """用 LLM 做指代消解。"""
    # 取最近 3 轮对话
    recent = history[-6:]  # 3轮 = 6条消息 (user + assistant 交替)

    history_text = "\n".join(
        f"{'用户' if m['role'] == 'user' else '助手'}: {m['content'][:300]}"
        for m in recent
    )

    prompt = f"""你是一个查询改写助手。给定对话历史和用户当前问题，将问题中的指代词和省略补全。

规则:
1. "它"/"他"/"她" → 替换为具体指向的法律或概念
2. "该条款"/"上述规定"/"前述" → 替换为具体的法条编号
3. 补全省略的主语和宾语
4. 保持法律术语的准确性
5. 只输出改写后的问题，不要解释

对话历史:
{history_text}

用户当前问题: {query}

改写后的问题:"""

    from langchain_openai import ChatOpenAI
    from app.core.config import settings

    llm = ChatOpenAI(
        api_key=settings.llm.api_key,
        base_url=settings.llm.api_base,
        model=settings.llm.model_name,
        temperature=0.0,
        max_tokens=200,
        timeout=15,
    )

    resp = await llm.ainvoke(prompt)
    rewritten = (resp.content or "").strip()

    # 安全检查: 如果 LLM 返回了太长的内容或包含解释，取第一行
    if len(rewritten) > len(query) * 5:
        rewritten = rewritten.split("\n")[0].strip()

    if rewritten and rewritten != query:
        logger.info("指代消解: '%s' → '%s'", query[:60], rewritten[:60])
        return rewritten

    return quick_normalize(query)


# ============================================================================
# 完整预处理管道
# ============================================================================

async def preprocess_query(
    query: str,
    chat_history: Optional[list[dict]] = None,
    use_llm: bool = True,
) -> str:
    """查询预处理完整管道: 规则归一化 + 指代消解。

    这是 RAG Pipeline 在检索前应调用的唯一入口。
    """
    # Step 1: 快速规则归一化
    query = quick_normalize(query)

    # Step 2: LLM 指代消解（如果有历史对话）
    if use_llm and chat_history:
        query = await resolve_coreferences(query, chat_history)

    return query
