"""
Cross-Encoder 精排模块。

RRF 融合是粗排（只看多路检索的排名位置），Cross-Encoder 是精排——
把 (query, document) 拼起来过一遍完整的 transformer，输出精确的相关性分数。

为什么法律场景必须 Rerank:
  - 粗排可能把"关键词匹配但不相关"的法条排到前面
  - 例如: 搜"故意杀人"，BM25 可能把"过失致人死亡"排得很高（共享"人""死亡"等词）
  - Cross-Encoder 能理解语义差异，把"故意杀人罪(第232条)"排在"过失致人死亡罪(第233条)"前面

模型选择:
  - 生产: BAAI/bge-reranker-v2-m3 (与 bge-m3 embedding 同一系列，中文效果好)
  - 开发: cross-encoder/ms-marco-MiniLM-L-6-v2 (轻量，但中文效果一般)
  - 也可用 LLM 做 rerank（成本高但最精准，通过 Agent 的 System Prompt 实现）

管道位置:
  用户问题 → 指代消解 → 向量化 → 三路粗排 → RRF 融合(取 top 20-30)
  → [Cross-Encoder Rerank] → 最终 Top-K
"""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger("legal_rag_agent.rerank")

# 默认模型
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

# 全局模型单例
_rerank_model = None
_rerank_model_name = None


def _get_rerank_model(model_name: str = DEFAULT_RERANK_MODEL, device: str = "cpu"):
    """懒加载 Cross-Encoder 模型（单例）。"""
    global _rerank_model, _rerank_model_name

    if _rerank_model is not None and _rerank_model_name == model_name:
        return _rerank_model

    from sentence_transformers import CrossEncoder

    logger.info("加载 Cross-Encoder 精排模型: %s", model_name)
    _rerank_model = CrossEncoder(model_name, device=device)
    _rerank_model_name = model_name

    return _rerank_model


# ============================================================================
# 核心 Rerank 逻辑
# ============================================================================

def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    model_name: str = DEFAULT_RERANK_MODEL,
    device: str = "cpu",
    batch_size: int = 16,
) -> list[dict]:
    """对候选文档做 Cross-Encoder 精排。

    流程:
      1. 构建 (query, document_content) 对
      2. Cross-Encoder 批量打分
      3. 按分数降序排列，取 top_k
      4. 保留原始元数据，加上 rerank_score

    Args:
        query: 用户问题（已做指代消解）
        candidates: RRF 融合后的候选文档列表
        top_k: 最终返回的文档数
        model_name: Cross-Encoder 模型名
        device: "cpu" 或 "cuda"
        batch_size: 批量打分大小

    Returns:
        精排后的 top_k 文档列表，每项包含 rerank_score
    """
    if not candidates:
        return []

    if len(candidates) <= top_k:
        # 候选数不多，直接返回（但仍做一次打分用于调试）
        for c in candidates:
            c["rerank_score"] = c.get("rrf_score", c.get("score", 0))
        return candidates

    try:
        model = _get_rerank_model(model_name, device)

        # 构建 query-doc 对
        pairs = [(query, c.get("content", "")) for c in candidates]

        # Cross-Encoder 批量打分
        scores = model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )

        # 附加分数
        for c, score in zip(candidates, scores):
            c["rerank_score"] = round(float(score), 6)

        # 按 rerank 分数降序排列
        candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)

        reranked = candidates[:top_k]

        logger.debug(
            "Rerank: %d candidates → %d results (top score=%.4f, bottom score=%.4f)",
            len(candidates), len(reranked),
            reranked[0].get("rerank_score", 0) if reranked else 0,
            reranked[-1].get("rerank_score", 0) if reranked else 0,
        )

        return reranked

    except ImportError:
        logger.warning("sentence_transformers 未安装，跳过 Rerank。安装: pip install sentence-transformers")
        # 回退: 保留原始排序
        return candidates[:top_k]
    except Exception as e:
        logger.warning("Rerank 失败 (%s)，使用原始排序", e)
        return candidates[:top_k]


# ============================================================================
# 异步封装
# ============================================================================

async def rerank_async(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    model_name: str = DEFAULT_RERANK_MODEL,
    device: str = "cpu",
) -> list[dict]:
    """异步版 Rerank（在线程池中运行，避免阻塞事件循环）。"""
    return await asyncio.to_thread(
        rerank, query, candidates, top_k, model_name, device
    )


# ============================================================================
# LLM-based Rerank (可选高级方案)
# ============================================================================

async def llm_rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """使用 LLM 做精排（最高精度，但成本高、速度慢）。

    适用场景: 法律案件中极度需要精准引用的场合。
    原理: 让 LLM 逐个判断候选法条与问题的相关性，给出 1-10 分的评分。

    注意: 这是高级选项，默认使用 Cross-Encoder 已足够。
    """
    if len(candidates) <= top_k:
        return candidates

    from app.graph.graph import _call_llm  # noqa: F401 — 复用 LLM 调用

    # 批量评估（每次最多 5 条，避免 prompt 过长）
    scored = []
    batch_size = 5

    for i in range(0, len(candidates), batch_size):
        batch = candidates[i : i + batch_size]
        items_text = "\n\n".join(
            f"[{j}] 法律: {c.get('metadata', {}).get('doc_title', '')} "
            f"{c.get('metadata', {}).get('article_label', '')}\n"
            f"原文: {c.get('content', '')[:300]}"
            for j, c in enumerate(batch)
        )

        prompt = f"""评估以下法条与用户问题的相关性。对每条法条给出 1-10 分。

用户问题: {query}

{items_text}

返回 JSON 数组: [{{"index": 0, "score": 8, "reason": "..."}}, ...]
只返回 JSON，不要其他文字。"""

        from langchain_openai import ChatOpenAI
        from app.core.config import settings

        llm = ChatOpenAI(
            api_key=settings.llm.api_key,
            base_url=settings.llm.api_base,
            model=settings.llm.model_name,
            temperature=0.0,
        )
        import json
        try:
            resp = await llm.ainvoke(prompt)
            scores = json.loads(resp.content)
            for s in scores:
                idx = s.get("index", 0)
                if idx < len(batch):
                    batch[idx]["rerank_score"] = float(s.get("score", 5))
                    batch[idx]["rerank_reason"] = s.get("reason", "")
            scored.extend(batch)
        except Exception:
            # 解析失败，保留原始排序
            for c in batch:
                c.setdefault("rerank_score", c.get("rrf_score", 0))
            scored.extend(batch)

    scored.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
    return scored[:top_k]
