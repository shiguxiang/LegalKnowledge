"""
RAG 检索管道 — 多路召回 + RRF 融合排序。

检索流程:
  用户问题 → 向量化
    ├→ ES 关键词检索 (BM25 + ik 分词)     → 候选集 A
    ├→ ES 语义向量检索 (dense_vector kNN) → 候选集 B
    └→ pgvector ANN 检索 (HNSW)           → 候选集 C
    ↓
  RRF 融合排序 (Reciprocal Rank Fusion)
    ↓
  Top-K 结果 ← Redis 缓存

设计原则:
  - 三路召回互补: 关键词精确匹配 + 语义相似匹配
  - RRF 不依赖原始分数的量纲，适合多源异构检索结果融合
  - 全链路异步 (async/await)，匹配 FastAPI 的异步模型
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Optional

from app.core.config import settings, yaml_config

logger = logging.getLogger("legal_rag_agent.rag")


# ============================================================================
# RRF 融合算法
# ============================================================================

def reciprocal_rank_fusion(
    results_by_source: dict[str, list[dict]],
    k: int = 60,
    top_n: int = 10,
) -> list[dict]:
    """Reciprocal Rank Fusion — 多路检索结果融合。

    原理:
      对每个结果，其 RRF 分数 = Σ 1/(k + rank_i)
      其中 rank_i 是该结果在第 i 路检索中的排名（从 1 开始）

    为什么用 RRF 而不是加权求和？
      - ES BM25 分数是词频统计 (0-100+)
      - ES kNN 分数是余弦相似度 (0-1)
      - pgvector 分数也是余弦相似度 (0-1)
      三路分数的量纲不同，不能直接加权。RRF 只看排名，不依赖分数绝对值。

    Args:
        results_by_source: {"es_keyword": [...], "es_vector": [...], "pgvector": [...]}
        k: RRF 常数 (默认 60)，越大越倾向于"平均主义"
        top_n: 最终返回的文档数

    Returns:
        融合排序后的结果列表，每个元素包含 rrf_score
    """
    # chunk_id → 累加的 RRF 分数
    rrf_scores: dict[str, float] = {}
    # chunk_id → 原始文档（保留内容用于返回）
    id_to_item: dict[str, dict] = {}

    for source, results in results_by_source.items():
        for rank, item in enumerate(results, start=1):
            cid = item.get("chunk_id", "")
            if not cid:
                continue

            # RRF 分数累加
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

            # 保存文档（首次出现时保存，后续出现不覆盖）
            if cid not in id_to_item:
                id_to_item[cid] = item

    # 按 RRF 分数降序排列
    sorted_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    # 取 top_n，附加分数
    fused_results: list[dict] = []
    for cid, rrf_score in sorted_ids[:top_n]:
        item = id_to_item[cid].copy()
        item["rrf_score"] = round(rrf_score, 6)
        # 保留原始来源和排名（调试用）
        item["fusion_score"] = round(rrf_score, 6)
        fused_results.append(item)

    return fused_results


# ============================================================================
# RAG Pipeline
# ============================================================================

class RAGPipeline:
    """法律知识 RAG 检索管道。

    使用方式:
        pipeline = RAGPipeline()
        await pipeline.initialize()           # 连接后端服务
        results = await pipeline.retrieve("故意杀人罪量刑标准")
        await pipeline.close()                # 释放连接
    """

    def __init__(self) -> None:
        self._es_client = None
        self._db_pool = None
        self._redis_client = None
        self._embed_model = None
        self._local_store = None       # FAISS 本地回退
        self._use_local_fallback = False
        self._initialized = False

    # ------------------------------------------------------------------
    # 初始化 / 销毁
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """初始化所有后端连接和 Embedding 模型。

        这是一个重型操作，应在应用启动时调用一次。
        """
        if self._initialized:
            return

        # --- Elasticsearch ---
        try:
            from elasticsearch import AsyncElasticsearch

            es_cfg = settings.elasticsearch
            self._es_client = AsyncElasticsearch(
                hosts=[es_cfg.url],
                basic_auth=(es_cfg.username, es_cfg.password) if es_cfg.username else None,
                verify_certs=es_cfg.verify_certs,
                request_timeout=10,
            )
            # 验证连接
            if await self._es_client.ping():
                logger.info("ES 连接成功: %s", es_cfg.url)
            else:
                logger.warning("ES ping 失败: %s", es_cfg.url)
        except ImportError:
            logger.warning("elasticsearch 未安装，跳过 ES 连接")
        except Exception as e:
            logger.warning("ES 连接失败: %s", e)

        # --- PostgreSQL / pgvector ---
        try:
            import asyncpg

            db_cfg = settings.postgres
            self._db_pool = await asyncpg.create_pool(
                dsn=db_cfg.dsn,
                min_size=db_cfg.pool_min_size,
                max_size=db_cfg.pool_max_size,
            )
            logger.info("PostgreSQL 连接池就绪: %s:%d", db_cfg.host, db_cfg.port)
        except ImportError:
            logger.warning("asyncpg 未安装，跳过 pgvector 连接")
        except Exception as e:
            logger.warning("PostgreSQL 连接失败: %s", e)

        # --- Redis ---
        try:
            import redis.asyncio as aioredis

            redis_cfg = settings.redis
            self._redis_client = aioredis.from_url(
                redis_cfg.url, decode_responses=True
            )
            await self._redis_client.ping()
            logger.info("Redis 连接成功: %s", redis_cfg.url)
        except ImportError:
            logger.warning("redis 未安装，跳过缓存")
        except Exception as e:
            logger.warning("Redis 连接失败: %s", e)

        # --- Embedding 模型 ---
        try:
            from sentence_transformers import SentenceTransformer

            emb_cfg = settings.embedding
            # 在线程池中加载模型（避免阻塞事件循环）
            self._embed_model = await asyncio.to_thread(
                SentenceTransformer, emb_cfg.model_name, emb_cfg.device
            )
            dim = self._embed_model.get_sentence_embedding_dimension()
            logger.info(
                "Embedding 模型加载完成: %s (dim=%d, device=%s)",
                emb_cfg.model_name, dim, emb_cfg.device,
            )
        except ImportError:
            logger.warning("sentence_transformers 未安装，无法向量化")
        except Exception as e:
            logger.warning("Embedding 模型加载失败: %s", e)

        # --- 本地 FAISS 回退 ---
        # 当 ES 和 pgvector 都不可用时，自动使用本地 FAISS 索引
        has_remote = self._es_client is not None or self._db_pool is not None
        if not has_remote:
            logger.info("未检测到 ES/pgvector，启用本地 FAISS 回退模式")
            try:
                from app.rag.local_store import get_local_store
                self._local_store = get_local_store()
                self._use_local_fallback = True
                logger.info("本地 FAISS 向量存储就绪 (开发模式)")
            except ImportError:
                logger.warning("faiss-cpu 未安装，本地回退不可用。安装: pip install faiss-cpu")
            except Exception as e:
                logger.warning("本地向量存储初始化失败: %s", e)

        self._initialized = True

    async def close(self) -> None:
        """释放所有连接。"""
        if self._es_client:
            await self._es_client.close()
        if self._db_pool:
            await self._db_pool.close()
        if self._redis_client:
            await self._redis_client.close()
        self._initialized = False
        logger.info("RAG Pipeline 已关闭")

    # ------------------------------------------------------------------
    # 主检索入口
    # ------------------------------------------------------------------

    async def retrieve(
        self,
        question: str,
        top_k: Optional[int] = None,
        use_cache: bool = True,
        chat_history: Optional[list[dict]] = None,
        use_rerank: bool = True,
    ) -> list[dict]:
        """检索主入口 — 完整管道: 指代消解 → 多路检索 → RRF 融合 → Cross-Encoder 精排。

        Args:
            question: 用户问题（可能包含指代词）
            top_k: 最终返回的文档数
            use_cache: 是否使用 Redis 缓存
            chat_history: 对话历史（用于指代消解）
            use_rerank: 是否启用 Cross-Encoder 精排

        Returns:
            [{
                "chunk_id": "刑法_art232",
                "content": "故意杀人的，处死刑...",
                "score": 0.032787,         # 最终分数 (rerank_score 或 rrf_score)
                "rerank_score": 0.92,      # Cross-Encoder 分数 (如果启用了 rerank)
                "metadata": {...},
            }, ...]
        """
        if top_k is None:
            top_k = settings.retrieval.top_k

        # ---- Step 0: 查询预处理 (指代消解 + 术语归一化) ----
        from app.rag.query_processor import preprocess_query

        processed_question = await preprocess_query(
            question, chat_history=chat_history, use_llm=bool(chat_history),
        )

        # ---- 本地 FAISS 回退 ----
        if self._use_local_fallback and self._local_store:
            instruction = settings.embedding.query_instruction
            results = self._local_store.retrieve(
                processed_question, top_k=top_k * 3, query_instruction=instruction,
            )
            return self._apply_rerank(processed_question, results, top_k, use_rerank)

        # --- 生产模式: 多路检索 + RRF ---

        # 1. 查询缓存
        if use_cache and self._redis_client:
            cache_key = f"rag:{hashlib.md5(processed_question.encode()).hexdigest()}"
            try:
                cached = await self._redis_client.get(cache_key)
                if cached:
                    logger.debug("缓存命中: %s", cache_key[:16])
                    return json.loads(cached)
            except Exception:
                pass  # 缓存不可用，继续检索

        # --- 2. 向量化查询 (使用消解后的问题) ---
        query_embedding = await self._embed_query(processed_question)

        # --- 3. 三路并行检索 ---
        results_by_source: dict[str, list[dict]] = {}

        tasks = []
        if self._es_client:
            tasks.append(self._es_keyword_search(processed_question, top_k))
            if query_embedding:
                tasks.append(self._es_vector_search(query_embedding, top_k))
        if self._db_pool and query_embedding:
            tasks.append(self._pgvector_search(query_embedding, top_k))

        if not tasks:
            logger.warning("没有可用的检索后端!")
            return []

        # 并行执行所有检索
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        # 收集结果
        source_names = self._get_source_names()
        for i, result in enumerate(raw_results):
            if isinstance(result, Exception):
                logger.warning("检索失败 (%s): %s", source_names[i], result)
                continue
            if result:
                results_by_source[source_names[i]] = result

        if not results_by_source:
            return []

        # --- 4. RRF 粗排 (多取一些供 Rerank 使用) ---
        rrf_k = yaml_config.retrieval.fusion.get("rrf_k", 60)
        rrf_top_n = top_k * 3 if use_rerank else top_k  # Rerank 时需要更多候选
        fused = reciprocal_rank_fusion(results_by_source, k=rrf_k, top_n=rrf_top_n)

        # --- 5. Cross-Encoder 精排 ---
        fused = self._apply_rerank(processed_question, fused, top_k, use_rerank)

        # --- 6. 写缓存 ---
        if use_cache and self._redis_client and fused:
            try:
                ttl = yaml_config.retrieval.cache.get("ttl_seconds", 3600)
                await self._redis_client.setex(
                    cache_key, ttl, json.dumps(fused, ensure_ascii=False)
                )
            except Exception:
                pass

        return fused

    # ------------------------------------------------------------------
    # 三路检索实现
    # ------------------------------------------------------------------

    async def _es_keyword_search(
        self, question: str, top_k: int
    ) -> list[dict]:
        """ES BM25 关键词检索（ik_max_word 分词）。

        适用场景: 精确法条号查询 ("第232条")、法律术语匹配
        """
        index = settings.elasticsearch.index_name
        body = {
            "query": {
                "multi_match": {
                    "query": question,
                    "fields": ["content^3", "doc_title^2", "chapter_title"],
                    "type": "best_fields",
                }
            },
            "size": top_k * 3,  # 多取一些，给 RRF 融合留空间
        }

        resp = await self._es_client.search(index=index, body=body)
        return self._parse_es_hits(resp, source="es_keyword")

    async def _es_vector_search(
        self, query_embedding: list[float], top_k: int
    ) -> list[dict]:
        """ES dense_vector kNN 语义检索。

        适用场景: 自然语言描述 → 匹配语义相近的法条
        （"把人杀了" → 匹配到"故意杀人罪"相关条文）
        """
        index = settings.elasticsearch.index_name
        num_candidates = min(top_k * 10, 200)

        body = {
            "knn": {
                "field": "embedding",
                "query_vector": query_embedding,
                "k": top_k * 3,
                "num_candidates": num_candidates,
            },
            "_source": [
                "chunk_id", "content", "doc_id", "doc_title",
                "article_no", "article_label", "chapter_title", "law_category",
            ],
        }

        resp = await self._es_client.search(index=index, body=body)
        return self._parse_es_hits(resp, source="es_vector")

    async def _pgvector_search(
        self, query_embedding: list[float], top_k: int
    ) -> list[dict]:
        """pgvector HNSW 向量检索。

        使用余弦距离 (<=>)，取 top_k * 3 条给 RRF 融合。
        """
        async with self._db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT chunk_id, content, doc_id, doc_title,
                       article_no, article_label, chapter_title,
                       law_category, effective_date, char_count,
                       1 - (embedding <=> $1) AS similarity
                FROM legal_chunks
                ORDER BY embedding <=> $1
                LIMIT $2
                """,
                query_embedding,
                top_k * 3,
            )

        results: list[dict] = []
        for row in rows:
            results.append({
                "chunk_id": row["chunk_id"],
                "content": row["content"],
                "score": round(row["similarity"], 6),
                "source": "pgvector",
                "metadata": {
                    "doc_id": row["doc_id"],
                    "doc_title": row["doc_title"],
                    "article_no": row["article_no"],
                    "article_label": row["article_label"],
                    "chapter_title": row["chapter_title"],
                    "law_category": row["law_category"],
                    "effective_date": str(row["effective_date"]) if row["effective_date"] else None,
                    "char_count": row["char_count"],
                },
            })
        return results

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_rerank(
        query: str,
        candidates: list[dict],
        top_k: int,
        use_rerank: bool,
    ) -> list[dict]:
        """对候选文档应用 Cross-Encoder 精排（如启用）。

        抽取为独立方法，FAISS 本地模式和生产模式共用同一段逻辑。
        """
        if not use_rerank or len(candidates) <= top_k:
            return candidates[:top_k]

        from app.rag.rerank import rerank as cross_encoder_rerank

        result = cross_encoder_rerank(query, candidates, top_k=top_k)
        logger.info("Rerank: %d candidates → %d final", len(candidates), len(result))
        return result

    async def _embed_query(self, question: str) -> Optional[list[float]]:
        """将用户问题向量化。

        使用 bge-m3 的 query instruction prefix（与文档编码的 prefix 不同）。
        """
        if not self._embed_model:
            return None

        instruction = settings.embedding.query_instruction
        text = instruction + question

        # 在线程池中运行（避免阻塞事件循环）
        embedding = await asyncio.to_thread(
            self._embed_model.encode,
            [text],
            normalize_embeddings=True,
        )
        return embedding[0].tolist()

    @staticmethod
    def _parse_es_hits(resp: dict, source: str) -> list[dict]:
        """解析 ES 返回的 hits。"""
        results: list[dict] = []
        for hit in resp.get("hits", {}).get("hits", []):
            src = hit.get("_source", {})
            results.append({
                "chunk_id": src.get("chunk_id", hit.get("_id", "")),
                "content": src.get("content", ""),
                "score": hit.get("_score", 0.0),
                "source": source,
                "metadata": {
                    "doc_id": src.get("doc_id", ""),
                    "doc_title": src.get("doc_title", ""),
                    "article_no": src.get("article_no"),
                    "article_label": src.get("article_label", ""),
                    "chapter_title": src.get("chapter_title", ""),
                    "law_category": src.get("law_category", ""),
                    "effective_date": src.get("effective_date"),
                },
            })
        return results

    def _get_source_names(self) -> list[str]:
        """根据已启用的后端返回来源名称列表（用于日志和调试）。"""
        names = []
        if self._es_client:
            names.extend(["es_keyword", "es_vector"])
        if self._db_pool:
            names.append("pgvector")
        return names


# ============================================================================
# 全局单例
# ============================================================================

_global_pipeline: Optional[RAGPipeline] = None


async def get_rag_pipeline() -> RAGPipeline:
    """获取全局 RAG Pipeline 实例（懒初始化）。"""
    global _global_pipeline
    if _global_pipeline is None:
        _global_pipeline = RAGPipeline()
        await _global_pipeline.initialize()
    return _global_pipeline


async def close_rag_pipeline() -> None:
    """关闭全局 RAG Pipeline。"""
    global _global_pipeline
    if _global_pipeline:
        await _global_pipeline.close()
        _global_pipeline = None
