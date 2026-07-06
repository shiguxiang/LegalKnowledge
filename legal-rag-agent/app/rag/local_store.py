"""
本地向量存储 — 开发模式下的 FAISS 内存检索。

当 ES / pgvector 不可用时（本地开发、CI 环境），使用此模块作为回退。
不需要任何外部服务，纯 Python + FAISS 即可运行。

依赖: pip install faiss-cpu sentence-transformers
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("legal_rag_agent.rag.local")

# 项目数据目录
CHUNKS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "chunks"


class LocalVectorStore:
    """基于 FAISS 的本地向量存储。

    设计为与 ES/pgvector 兼容的接口，上层 Tool 和 Agent 不需要知道
    底层用的是 ES 还是 FAISS。

    工作流程:
      1. 从 chunks JSON 文件加载所有法律条文
      2. 用 bge-m3 生成 embedding
      3. 构建 FAISS 索引
      4. retrieve() 返回 Top-K 结果
    """

    def __init__(self):
        self._index = None          # FAISS 索引
        self._chunks: list[dict] = []  # 原始 chunk 数据
        self._embeddings = None     # numpy array of embeddings
        self._embed_model = None
        self._loaded = False

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def load(
        self,
        chunks_dir: Optional[Path] = None,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
    ) -> None:
        """加载数据、生成向量、构建索引。

        这是一个重型操作（~30s-2min，取决于数据量和设备），
        只在应用启动时执行一次。
        """
        if self._loaded:
            return

        chunks_path = chunks_dir or CHUNKS_DIR

        # 1. 加载 chunks
        logger.info("[LocalStore] 加载 chunks 从 %s ...", chunks_path)
        self._chunks = self._load_all_chunks(chunks_path)
        logger.info("[LocalStore] 加载了 %d 个 chunks", len(self._chunks))

        if not self._chunks:
            logger.warning("[LocalStore] 没有 chunks 数据！请先运行 data_processing/parser.py 和 splitter.py")
            return

        # 2. 加载 embedding 模型
        logger.info("[LocalStore] 加载模型 %s ...", model_name)
        from sentence_transformers import SentenceTransformer
        self._embed_model = SentenceTransformer(model_name, device=device)

        # 3. 批量生成 embedding
        logger.info("[LocalStore] 生成 %d 个向量 ...", len(self._chunks))
        doc_instruction = "为这段法律文本生成向量表示: "
        texts = [doc_instruction + c["content"] for c in self._chunks]

        embeddings = self._embed_model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        self._embeddings = embeddings.astype(np.float32)

        # 4. 构建 FAISS 索引
        logger.info("[LocalStore] 构建 FAISS 索引 ...")
        import faiss

        dim = self._embeddings.shape[1]
        # IndexFlatIP = 内积索引（因为向量已归一化，内积 = 余弦相似度）
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(self._embeddings)

        self._loaded = True
        logger.info(
            "[LocalStore] 就绪! %d chunks, dim=%d, 索引大小=%.1f MB",
            len(self._chunks), dim,
            self._embeddings.nbytes / (1024 * 1024),
        )

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        query_instruction: str = "",
    ) -> list[dict]:
        """检索与查询最相关的法律条文。

        Args:
            query: 搜索查询
            top_k: 返回数量
            query_instruction: bge-m3 查询指令前缀

        Returns:
            [{"chunk_id": ..., "content": ..., "score": ..., "metadata": {...}}, ...]
        """
        if not self._loaded or self._index is None:
            return []

        # 向量化查询
        text = query_instruction + query if query_instruction else query
        query_vec = self._embed_model.encode(
            [text],
            normalize_embeddings=True,
        ).astype(np.float32)

        # FAISS 检索
        actual_k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(query_vec, actual_k)

        # 组装结果
        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            results.append({
                "chunk_id": chunk.get("chunk_id", ""),
                "content": chunk.get("content", ""),
                "score": round(float(score), 6),  # 余弦相似度 (0-1)
                "source": "local_faiss",
                "metadata": chunk.get("metadata", {}),
            })

        return results

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------

    @staticmethod
    def _load_all_chunks(chunks_dir: Path) -> list[dict]:
        """从 chunks JSON 文件加载所有数据。跳过汇总文件（以 _ 开头）。"""
        all_chunks: list[dict] = []
        json_files = sorted(
            f for f in chunks_dir.glob("*_chunks.json")
            if not f.name.startswith("_")
        )

        if not json_files:
            all_file = chunks_dir / "_all_chunks.json"
            if all_file.exists():
                return json.loads(all_file.read_text(encoding="utf-8"))
            return []

        for f in json_files:
            data = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(data, list):
                all_chunks.extend(data)

        return all_chunks


# ============================================================================
# 全局单例
# ============================================================================

_local_store: Optional[LocalVectorStore] = None


def get_local_store() -> LocalVectorStore:
    """获取全局本地向量存储实例（懒加载）。"""
    global _local_store
    if _local_store is None:
        _local_store = LocalVectorStore()
        _local_store.load()
    return _local_store
