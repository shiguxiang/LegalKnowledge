"""
Embedding 模型工具 — 单例加载、设备检测、批量编码。

被 RAG 管道和 ingest 脚本共用，确保整个进程只加载一次模型 (~2GB)。
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger("legal_rag_agent.embedding")

# 全局模型单例
_embedding_model = None
_embedding_model_name: Optional[str] = None
_embedding_device: Optional[str] = None


# ============================================================================
# 设备检测
# ============================================================================

def detect_device() -> str:
    """自动检测最佳计算设备。

    优先级: CUDA > MPS (Apple Silicon) > CPU
    """
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


# ============================================================================
# 模型单例
# ============================================================================

def get_embedding_model(
    model_name: str = "BAAI/bge-m3",
    device: Optional[str] = None,
) -> "SentenceTransformer":
    """获取全局 Embedding 模型实例（懒加载单例）。

    首次调用时加载模型，后续调用直接返回已加载的实例。
    切换 model_name 或 device 会重新加载。

    Args:
        model_name: HuggingFace 模型名
        device: 计算设备。None = 自动检测

    Returns:
        SentenceTransformer 模型实例
    """
    global _embedding_model, _embedding_model_name, _embedding_device

    if device is None:
        device = detect_device()

    # 如果模型已加载且参数未变化，直接返回
    if (_embedding_model is not None
            and _embedding_model_name == model_name
            and _embedding_device == device):
        return _embedding_model

    from sentence_transformers import SentenceTransformer

    logger.info("加载 Embedding 模型: %s (device=%s)", model_name, device)
    _embedding_model = SentenceTransformer(model_name, device=device)
    _embedding_model_name = model_name
    _embedding_device = device

    dim = _embedding_model.get_sentence_embedding_dimension()
    logger.info("模型就绪: dim=%d, max_seq_len=%d", dim, _embedding_model.max_seq_length)

    return _embedding_model


# ============================================================================
# 批量编码
# ============================================================================

def encode_batch(
    texts: list[str],
    model_name: str = "BAAI/bge-m3",
    device: Optional[str] = None,
    batch_size: int = 32,
    normalize: bool = True,
    instruction: str = "",
    show_progress: bool = True,
) -> np.ndarray:
    """批量生成 Embedding 向量。

    Args:
        texts: 待编码的文本列表
        model_name: 模型名
        device: 计算设备
        batch_size: 批大小
        normalize: 是否 L2 归一化
        instruction: bge-m3 指令前缀（查询用/文档用不同前缀）
        show_progress: 是否显示进度条

    Returns:
        shape=(len(texts), dim) 的 numpy 数组
    """
    model = get_embedding_model(model_name, device)

    if instruction:
        texts = [instruction + t for t in texts]

    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=normalize,
    )


def encode_query(
    query: str,
    model_name: str = "BAAI/bge-m3",
    device: Optional[str] = None,
) -> np.ndarray:
    """编码查询文本（使用查询指令前缀）。

    bge-m3 的查询编码和文档编码使用不同的指令前缀，
    这是其效果优于普通 Embedding 模型的关键原因。
    """
    query_instruction = "为这个句子生成表示以用于检索相关文章："
    return encode_batch(
        [query],
        model_name=model_name,
        device=device,
        batch_size=1,
        instruction=query_instruction,
        show_progress=False,
    )[0]


def encode_documents(
    docs: list[str],
    model_name: str = "BAAI/bge-m3",
    device: Optional[str] = None,
    batch_size: int = 32,
) -> np.ndarray:
    """编码文档文本（使用文档指令前缀）。"""
    doc_instruction = "为这段法律文本生成向量表示: "
    return encode_batch(
        docs,
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        instruction=doc_instruction,
    )
