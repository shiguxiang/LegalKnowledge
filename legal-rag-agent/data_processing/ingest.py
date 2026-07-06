"""
知识库向量化与入库脚本。

功能：
  1. 加载 bge-m3 Embedding 模型
  2. 读取 splitter 输出的 chunks
  3. 批量生成 1024 维向量
  4. 双写：Elasticsearch（关键词+语义检索） + pgvector（向量检索）
  5. 维护版本表，支持后续增量更新

前置条件：
  - Elasticsearch 8.x+ 已启动（需要安装 ik 中文分词插件）
  - PostgreSQL 15+ 已启动（需要 pgvector 扩展）
  - Redis 已启动（可选，用于缓存）

用法：
  python ingest.py                          # 默认路径
  python ingest.py --rebuild                # 清空索引后重建
  python ingest.py --dry-run                # 试运行，不实际写入
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ============================================================================
# 日志
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ingest")


# ============================================================================
# Embedding 模型加载（单例）
# ============================================================================

_embed_model = None


def get_embed_model(model_name: str = "BAAI/bge-m3", device: str = "cpu"):
    """延迟加载 bge-m3 模型（单例模式，避免重复加载 ~2GB 模型）。"""
    global _embed_model
    if _embed_model is None:
        logger.info(f"加载 Embedding 模型: {model_name} (device={device}) ...")
        from sentence_transformers import SentenceTransformer

        _embed_model = SentenceTransformer(model_name, device=device)
        logger.info(
            "模型加载完成, 维度=%d, max_seq_length=%d",
            _embed_model.get_sentence_embedding_dimension(),
            _embed_model.max_seq_length,
        )
    return _embed_model


# ============================================================================
# Elasticsearch 操作
# ============================================================================

ES_INDEX_MAPPING = {
    "settings": {
        "number_of_shards": 2,
        "number_of_replicas": 1,
        "analysis": {
            "analyzer": {
                "ik_max_word_analyzer": {"type": "custom", "tokenizer": "ik_max_word"},
                "ik_smart_analyzer": {"type": "custom", "tokenizer": "ik_smart"},
            }
        },
    },
    "mappings": {
        "properties": {
            "chunk_id": {"type": "keyword"},
            "content": {
                "type": "text",
                "analyzer": "ik_max_word_analyzer",
                "search_analyzer": "ik_smart_analyzer",
            },
            "embedding": {
                "type": "dense_vector",
                "dims": 1024,
                "index": True,
                "similarity": "cosine",
            },
            "doc_id": {"type": "keyword"},
            "doc_title": {
                "type": "text",
                "analyzer": "ik_smart_analyzer",
            },
            "article_no": {"type": "integer"},
            "article_label": {"type": "keyword"},
            "chapter_title": {
                "type": "text",
                "analyzer": "ik_smart_analyzer",
            },
            "law_category": {"type": "keyword"},
            "effective_date": {"type": "date"},
            "char_count": {"type": "integer"},
            "version_hash": {"type": "keyword"},
            "ingested_at": {"type": "date"},
        }
    },
}


def _connect_es(host: str, port: int, username: str, password: str):
    """连接 Elasticsearch。"""
    from elasticsearch import Elasticsearch

    es = Elasticsearch(
        hosts=[f"http://{host}:{port}"],
        basic_auth=(username, password) if username else None,
        verify_certs=False,
        request_timeout=30,
    )

    if not es.ping():
        raise ConnectionError(f"无法连接到 Elasticsearch {host}:{port}")

    info = es.info()
    logger.info("ES 连接成功: %s (version %s)", info["cluster_name"], info["version"]["number"])
    return es


def create_es_index(es, index_name: str, rebuild: bool = False) -> None:
    """创建或验证 ES 索引。"""
    if es.indices.exists(index=index_name):
        if rebuild:
            logger.info("删除旧索引: %s", index_name)
            es.indices.delete(index=index_name)
        else:
            logger.info("索引 %s 已存在，跳过创建", index_name)
            return

    es.indices.create(index=index_name, body=ES_INDEX_MAPPING)
    logger.info("索引 %s 创建成功 (ik_max_word + dense_vector)", index_name)


def bulk_index_chunks(es, index_name: str, chunks: list[dict], embeddings: list) -> int:
    """批量写入 chunks 到 ES。

    Args:
        es: Elasticsearch 客户端
        index_name: 索引名
        chunks: 文档 chunks
        embeddings: 对应的向量列表

    Returns:
        成功写入的文档数
    """
    from elasticsearch.helpers import bulk

    actions = []
    for chunk, embedding in zip(chunks, embeddings):
        doc = {
            "_index": index_name,
            "_id": chunk["chunk_id"],
            "_source": {
                **chunk["metadata"],
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "content": chunk["content"],
                "embedding": embedding,
                "version_hash": hashlib.md5(
                    chunk["content"].encode()
                ).hexdigest(),
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            },
        }
        actions.append(doc)

    success, errors = bulk(es, actions, raise_on_error=False, refresh=True)
    if errors:
        logger.warning("ES 写入有 %d 个错误", len(errors))
    return success


# ============================================================================
# pgvector 操作
# ============================================================================

PGVECTOR_CREATE_TABLE = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS legal_chunks (
    id              SERIAL PRIMARY KEY,
    chunk_id        VARCHAR(255) UNIQUE NOT NULL,
    content         TEXT NOT NULL,
    embedding       vector(1024),
    doc_id          VARCHAR(255) NOT NULL,
    doc_title       VARCHAR(500),
    article_no      INTEGER,
    article_label   VARCHAR(50),
    chapter_title   TEXT,
    law_category    VARCHAR(50),
    effective_date  DATE,
    char_count      INTEGER,
    version_hash    VARCHAR(64),
    ingested_at     TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_legal_chunks_doc_id ON legal_chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_legal_chunks_article_no ON legal_chunks(article_no);
CREATE INDEX IF NOT EXISTS idx_legal_chunks_law_category ON legal_chunks(law_category);
"""

PGVECTOR_HNSW_INDEX = """
CREATE INDEX IF NOT EXISTS idx_legal_chunks_embedding
    ON legal_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 200);
"""


async def _connect_db(dsn: str):
    """连接 PostgreSQL。"""
    import asyncpg

    conn = await asyncpg.connect(dsn)
    version = await conn.fetchval("SELECT version()")
    logger.info("PostgreSQL 连接成功: %s", version.split(",")[0])
    return conn


async def setup_pgvector(conn, rebuild: bool = False) -> None:
    """创建 pgvector 表和索引。"""
    if rebuild:
        await conn.execute("DROP TABLE IF EXISTS legal_chunks CASCADE")

    await conn.execute(PGVECTOR_CREATE_TABLE)
    logger.info("pgvector 表 legal_chunks 就绪")

    # HNSW 索引（加速 ANN 检索）
    try:
        await conn.execute(PGVECTOR_HNSW_INDEX)
        logger.info("HNSW 向量索引创建成功")
    except Exception as e:
        logger.warning("HNSW 索引创建失败（可能已存在）: %s", e)


async def bulk_insert_pgvector(conn, chunks: list[dict], embeddings: list) -> int:
    """批量写入 chunks 到 pgvector。

    使用 asyncpg 的 COPY 协议高效批量插入。
    """
    rows = []
    for chunk, embedding in zip(chunks, embeddings):
        meta = chunk["metadata"]
        rows.append((
            chunk["chunk_id"],
            chunk["content"],
            embedding,                # pgvector 接受 list[float]
            chunk["doc_id"],
            meta.get("doc_title", ""),
            meta.get("article_no"),
            meta.get("article_label", ""),
            meta.get("chapter_title", ""),
            meta.get("law_category", ""),
            meta.get("effective_date") or None,
            meta.get("char_count", 0),
            hashlib.md5(chunk["content"].encode()).hexdigest(),
        ))

    result = await conn.executemany(
        """
        INSERT INTO legal_chunks
            (chunk_id, content, embedding, doc_id, doc_title,
             article_no, article_label, chapter_title, law_category,
             effective_date, char_count, version_hash)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
        ON CONFLICT (chunk_id) DO UPDATE SET
            content = EXCLUDED.content,
            embedding = EXCLUDED.embedding,
            version_hash = EXCLUDED.version_hash,
            ingested_at = NOW()
        """,
        rows,
    )
    return len(rows)


# ============================================================================
# 主流程
# ============================================================================

def load_chunks(chunks_dir: Path) -> list[dict]:
    """从 chunks 目录加载所有 chunks。"""
    all_chunks: list[dict] = []
    for f in sorted(chunks_dir.glob("*_chunks.json")):
        with open(f, "r", encoding="utf-8") as fp:
            all_chunks.extend(json.load(fp))
    return all_chunks


def generate_embeddings(
    chunks: list[dict],
    model,
    batch_size: int = 32,
    doc_instruction: str = "",
) -> list[list[float]]:
    """批量生成 embedding 向量。

    Args:
        chunks: chunk 列表
        model: SentenceTransformer 模型
        batch_size: 批处理大小
        doc_instruction: bge-m3 文档编码前缀

    Returns:
        向量列表，每个是 1024 维 float 列表
    """
    texts = [doc_instruction + c["content"] for c in chunks]
    total = len(texts)

    logger.info("开始向量化, 共 %d 条 (batch_size=%d)", total, batch_size)

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    logger.info("向量化完成: %d 条 → %d 维", len(embeddings), embeddings.shape[1])
    # 转换为 Python list 以便 JSON 序列化和数据库写入
    return embeddings.tolist()


async def run_ingest(
    chunks_dir: str | Path = None,
    es_host: str = "localhost",
    es_port: int = 9200,
    es_user: str = "elastic",
    es_pass: str = "",
    es_index: str = "legal_knowledge_v1",
    db_dsn: str = None,
    model_name: str = "BAAI/bge-m3",
    device: str = "cpu",
    batch_size: int = 32,
    rebuild: bool = False,
    dry_run: bool = False,
    skip_es: bool = False,
    skip_db: bool = False,
) -> dict:
    """执行完整的向量化与入库流程。"""
    start_time = time.time()

    # 路径
    if chunks_dir is None:
        chunks_dir = Path(__file__).resolve().parent.parent / "data" / "chunks"
    else:
        chunks_dir = Path(chunks_dir)

    # --- 1. 加载 chunks ---
    logger.info("=" * 50)
    logger.info("Step 1/4: 加载 chunks ...")
    chunks = load_chunks(chunks_dir)
    logger.info("加载 %d 个 chunks", len(chunks))

    if not chunks:
        logger.warning("没有找到任何 chunks!")
        return {"status": "empty", "total": 0}

    # --- 2. 加载模型 ---
    logger.info("Step 2/4: 加载 Embedding 模型 ...")
    model = get_embed_model(model_name, device)

    # --- 3. 向量化 ---
    logger.info("Step 3/4: 批量向量化 ...")
    embeddings = generate_embeddings(chunks, model, batch_size)

    if dry_run:
        elapsed = time.time() - start_time
        logger.info("DRY RUN 完成 (%.1fs), 实际未写入", elapsed)
        return {"status": "dry_run", "total": len(chunks), "elapsed": elapsed}

    # --- 4. 双写入库 ---
    logger.info("Step 4/4: 写入向量库 ...")
    stats: dict = {"total": len(chunks), "es_written": 0, "db_written": 0}

    # 4a. Elasticsearch
    if not skip_es:
        try:
            es = _connect_es(es_host, es_port, es_user, es_pass)
            create_es_index(es, es_index, rebuild)
            es_count = bulk_index_chunks(es, es_index, chunks, embeddings)
            stats["es_written"] = es_count
            logger.info("ES 写入: %d 条 → 索引 %s", es_count, es_index)
            es.close()
        except Exception as e:
            logger.error("ES 写入失败: %s", e)
            stats["es_error"] = str(e)
    else:
        logger.info("跳过 ES 写入 (--skip-es)")

    # 4b. pgvector
    if not skip_db:
        try:
            if db_dsn is None:
                db_dsn = "postgresql://postgres:changeme@localhost:5432/legal_rag"

            conn = await _connect_db(db_dsn)
            await setup_pgvector(conn, rebuild)
            db_count = await bulk_insert_pgvector(conn, chunks, embeddings)
            stats["db_written"] = db_count
            logger.info("pgvector 写入: %d 条 → legal_chunks", db_count)
            await conn.close()
        except Exception as e:
            logger.error("pgvector 写入失败: %s", e)
            stats["db_error"] = str(e)
    else:
        logger.info("跳过 pgvector 写入 (--skip-db)")

    elapsed = time.time() - start_time
    logger.info("=" * 50)
    logger.info("入库完成! 总耗时 %.1fs", elapsed)
    logger.info("  ES:  %d 条", stats.get("es_written", 0))
    logger.info("  DB:  %d 条", stats.get("db_written", 0))

    stats["elapsed"] = round(elapsed, 1)
    return stats


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="法律知识库向量化与入库")
    parser.add_argument("--chunks-dir", help="chunks 目录路径")
    parser.add_argument("--es-host", default="localhost")
    parser.add_argument("--es-port", type=int, default=9200)
    parser.add_argument("--es-user", default="elastic")
    parser.add_argument("--es-pass", default="")
    parser.add_argument("--es-index", default="legal_knowledge_v1")
    parser.add_argument("--db-dsn", help="PostgreSQL DSN")
    parser.add_argument("--model-name", default="BAAI/bge-m3")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rebuild", action="store_true", help="清空现有索引后重建")
    parser.add_argument("--dry-run", action="store_true", help="试运行（不实际写入）")
    parser.add_argument("--skip-es", action="store_true")
    parser.add_argument("--skip-db", action="store_true")

    args = parser.parse_args()

    import asyncio
    stats = asyncio.run(run_ingest(
        chunks_dir=args.chunks_dir,
        es_host=args.es_host,
        es_port=args.es_port,
        es_user=args.es_user,
        es_pass=args.es_pass,
        es_index=args.es_index,
        db_dsn=args.db_dsn,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        rebuild=args.rebuild,
        dry_run=args.dry_run,
        skip_es=args.skip_es,
        skip_db=args.skip_db,
    ))

    # 返回状态码
    if stats.get("es_error") or stats.get("db_error"):
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
