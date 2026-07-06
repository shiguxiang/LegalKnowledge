"""
会话管理 — 基于 Redis 的多轮对话存储。

功能:
  - 创建/获取会话
  - 追加对话消息
  - 获取历史（支持截断，避免 token 溢出）
  - 自动过期（TTL）
  - 会话列表/删除

存储结构 (Redis Hash):
  session:{session_id} → {
    "created_at": "2024-01-01T00:00:00",
    "updated_at": "2024-01-01T00:05:00",
    "message_count": "6",
    "user_id": "anonymous",
  }

  session:{session_id}:messages → JSON List
    [{"role":"user","content":"..."}, {"role":"assistant","content":"..."}, ...]
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger("legal_rag_agent.session")

# 默认会话过期时间: 24 小时
DEFAULT_TTL = 86400
# 最大存储消息数（防止无限增长）
MAX_MESSAGES = 50
# 返回给 Agent 的最大历史轮次
MAX_HISTORY_TURNS = 5


class SessionManager:
    """Redis 会话管理器。"""

    def __init__(self, redis_client):
        self._redis = redis_client

    # ------------------------------------------------------------------
    # 会话 CRUD
    # ------------------------------------------------------------------

    async def create_session(
        self,
        user_id: str = "anonymous",
        ttl: int = DEFAULT_TTL,
    ) -> str:
        """创建新会话，返回 session_id。"""
        session_id = str(uuid.uuid4())[:12]
        now = datetime.now(timezone.utc).isoformat()

        meta_key = f"session:{session_id}"
        await self._redis.hset(meta_key, mapping={
            "created_at": now,
            "updated_at": now,
            "message_count": "0",
            "user_id": user_id,
        })
        await self._redis.expire(meta_key, ttl)

        logger.debug("创建会话: %s", session_id)
        return session_id

    async def get_or_create(
        self,
        session_id: Optional[str] = None,
        ttl: int = DEFAULT_TTL,
    ) -> str:
        """获取已有会话或创建新会话。"""
        if session_id:
            meta_key = f"session:{session_id}"
            exists = await self._redis.exists(meta_key)
            if exists:
                return session_id
        return await self.create_session(ttl=ttl)

    async def delete_session(self, session_id: str) -> bool:
        """删除会话及其消息。"""
        meta_key = f"session:{session_id}"
        msg_key = f"session:{session_id}:messages"

        deleted = await self._redis.delete(meta_key, msg_key)
        return deleted > 0

    # ------------------------------------------------------------------
    # 消息操作
    # ------------------------------------------------------------------

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> None:
        """追加一条消息到会话。"""
        msg_key = f"session:{session_id}:messages"
        meta_key = f"session:{session_id}"

        message = json.dumps({
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }, ensure_ascii=False)

        # 追加消息
        await self._redis.rpush(msg_key, message)

        # 裁剪（只保留最近 N 条）
        count = await self._redis.llen(msg_key)
        if count > MAX_MESSAGES:
            await self._redis.ltrim(msg_key, count - MAX_MESSAGES, -1)

        # 更新元数据
        await self._redis.hset(meta_key, mapping={
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "message_count": str(min(count + 1, MAX_MESSAGES)),
        })

        # 续期
        await self._redis.expire(meta_key, DEFAULT_TTL)
        await self._redis.expire(msg_key, DEFAULT_TTL)

    async def get_history(
        self,
        session_id: str,
        max_turns: int = MAX_HISTORY_TURNS,
    ) -> list[dict]:
        """获取会话历史（最近 N 轮对话）。

        返回格式: [{"role": "user", "content": "..."}, ...]
        适配 LangGraph / OpenAI message 格式。
        """
        msg_key = f"session:{session_id}:messages"
        raw_messages = await self._redis.lrange(msg_key, -max_turns * 2, -1)

        messages: list[dict] = []
        for raw in raw_messages:
            try:
                msg = json.loads(raw)
                messages.append({"role": msg["role"], "content": msg["content"]})
            except json.JSONDecodeError:
                continue

        return messages

    async def get_session_info(self, session_id: str) -> Optional[dict]:
        """获取会话元数据。"""
        meta_key = f"session:{session_id}"
        data = await self._redis.hgetall(meta_key)
        if not data:
            return None
        return {
            "session_id": session_id,
            "created_at": data.get("created_at", ""),
            "updated_at": data.get("updated_at", ""),
            "message_count": int(data.get("message_count", 0)),
        }


# ============================================================================
# 全局单例
# ============================================================================

_session_manager: Optional[SessionManager] = None


async def get_session_manager() -> SessionManager:
    """获取全局会话管理器。"""
    global _session_manager
    if _session_manager is None:
        import redis.asyncio as aioredis
        from app.core.config import settings

        redis_client = aioredis.from_url(
            settings.redis.url, decode_responses=True
        )
        _session_manager = SessionManager(redis_client)
    return _session_manager
