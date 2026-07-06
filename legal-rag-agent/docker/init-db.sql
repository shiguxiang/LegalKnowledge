-- PostgreSQL 初始化脚本 — 容器首次启动时自动执行
-- 创建 pgvector 扩展和法律知识库表结构

-- 启用 pgvector 扩展
CREATE EXTENSION IF NOT EXISTS vector;

-- 法律条款表（与 ingest.py 中的定义一致）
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

-- 索引
CREATE INDEX IF NOT EXISTS idx_legal_chunks_doc_id ON legal_chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_legal_chunks_article_no ON legal_chunks(article_no);
CREATE INDEX IF NOT EXISTS idx_legal_chunks_law_category ON legal_chunks(law_category);

-- HNSW 向量索引（加速 ANN 检索）
CREATE INDEX IF NOT EXISTS idx_legal_chunks_embedding
    ON legal_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 200);
