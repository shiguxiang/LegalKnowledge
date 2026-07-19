"""
API 路由 — 法律 Agent 问答系统。

接口:
  GET  /api/v1/health        — 健康检查
  POST /api/v1/ask            — Agent 问答 (非流式)
  POST /api/v1/ask/stream     — Agent 问答 (SSE 流式, 逐 token 输出)
  GET  /api/v1/sessions/{id}  — 会话历史
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import AsyncGenerator, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("legal_rag_agent.api")

router = APIRouter(prefix="/api/v1")


# ============================================================================
# 数据模型
# ============================================================================

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default=None)


class AskResponse(BaseModel):
    answer: str
    tool_calls_made: int = 0
    tools_used: list[str] = Field(default_factory=list)
    session_id: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    tools_available: list[str]


class SessionInfo(BaseModel):
    session_id: str
    message_count: int
    created_at: str
    updated_at: str


# ============================================================================
# 依赖注入
# ============================================================================

_graph_orchestrator = None


async def get_orchestrator():
    global _graph_orchestrator
    if _graph_orchestrator is None:
        from app.graph.graph import GraphOrchestrator
        _graph_orchestrator = GraphOrchestrator()
    return _graph_orchestrator


# 内存会话回退（Redis 不可用时使用）
_memory_sessions: dict[str, list[dict]] = {}


async def _get_or_create_session(session_id: Optional[str]) -> tuple[str, list[dict]]:
    """获取或创建会话，返回 (session_id, chat_history)。"""
    # 尝试 Redis
    try:
        from app.services.session_manager import get_session_manager
        manager = await get_session_manager()
        session_id = await manager.get_or_create(session_id)
        history = await manager.get_history(session_id)
        return session_id, history
    except Exception:
        pass

    # 内存回退
    import uuid
    if not session_id:
        session_id = str(uuid.uuid4())[:12]
    if session_id not in _memory_sessions:
        _memory_sessions[session_id] = []
    return session_id, list(_memory_sessions[session_id])


async def _save_to_session(session_id: str, role: str, content: str) -> None:
    """保存消息到会话。"""
    try:
        from app.services.session_manager import get_session_manager
        manager = await get_session_manager()
        await manager.add_message(session_id, role, content)
        return
    except Exception:
        pass

    if session_id in _memory_sessions:
        _memory_sessions[session_id].append({"role": role, "content": content})


# ============================================================================
# 接口
# ============================================================================

@router.get("/health", response_model=HealthResponse)
async def health_check():
    from app.core.config import settings
    from app.tools import ALL_TOOLS

    return HealthResponse(
        status="ok",
        version=settings.app.version,
        tools_available=[t.name for t in ALL_TOOLS],
    )


@router.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest, orchestrator=Depends(get_orchestrator)):
    """非流式问答 — 安全护栏 + Agent + 事实校验。"""
    session_id, history = await _get_or_create_session(request.session_id)

    # ---- 输入端安全护栏 ----
    from app.middleware.content_guard import guard_input

    guard_result = await guard_input(request.question)
    if not guard_result.passed:
        logger.warning("[%s] 输入被拦截: %s", session_id, guard_result.reason)
        return AskResponse(
            answer=guard_result.reason,
            session_id=session_id,
        )

    logger.info("[%s] 问题: '%s' (历史 %d 条)", session_id, request.question[:60], len(history))

    result = await orchestrator.run(
        question=request.question,
        chat_history=history,
    )

    # ---- 输出端事实校验 ----
    from app.services.fact_checker import check_facts, NO_EVIDENCE_REFUSAL

    fact_result = check_facts(
        result.get("answer", ""),
        result.get("messages", []),  # 从 Agent 结果中提取检索文档
    )
    if not fact_result.passed and fact_result.unverified_claims:
        logger.warning("事实校验未通过，触发拒答: %s", fact_result.unverified_claims[:2])
        result["answer"] = NO_EVIDENCE_REFUSAL

    # 存储本轮对话
    await _save_to_session(session_id, "user", request.question)
    await _save_to_session(session_id, "assistant", result["answer"])

    return AskResponse(
        answer=result["answer"],
        tool_calls_made=result["tool_calls_made"],
        tools_used=result["tools_used"],
        session_id=session_id,
    )


@router.post("/ask/stream")
async def ask_stream(request: AskRequest, orchestrator=Depends(get_orchestrator)):
    """流式问答 (SSE) — 实时推送 Agent 的思考过程和答案。

    事件类型:
      - `thinking`   : Agent 正在思考
      - `tool_start` : 开始调用工具 {tool_name}
      - `tool_end`   : 工具调用完成 {tool_name, result_preview}
      - `token`      : 答案的文本片段 (逐 token)
      - `done`       : 完成 {tool_calls_made, tools_used, session_id}
      - `error`      : 错误 {message}
    """
    session_id, history = await _get_or_create_session(request.session_id)

    async def event_generator() -> AsyncGenerator[str, None]:
        full_answer = ""
        try:
            async for event in orchestrator.run_stream(
                question=request.question,
                chat_history=history,
            ):
                event_type = event.get("type", "unknown")
                payload = json.dumps(event, ensure_ascii=False)
                yield f"event: {event_type}\ndata: {payload}\n\n"

                if event_type == "token":
                    full_answer += event.get("content", "")
                elif event_type == "done":
                    await _save_to_session(session_id, "user", request.question)
                    await _save_to_session(session_id, "assistant", full_answer)

        except Exception as e:
            logger.error("流式响应异常: %s", e)
            error_payload = json.dumps({"message": str(e)}, ensure_ascii=False)
            yield f"event: error\ndata: {error_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",   # 禁用 nginx 缓冲
        },
    )


@router.get("/sessions/{session_id}", response_model=SessionInfo)
async def get_session(session_id: str):
    """获取会话信息。"""
    from app.services.session_manager import get_session_manager
    manager = await get_session_manager()
    info = await manager.get_session_info(session_id)
    if not info:
        raise HTTPException(status_code=404, detail="会话不存在或已过期")
    return SessionInfo(**info)
