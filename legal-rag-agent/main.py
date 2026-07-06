"""
LegalKnowledge — 法律 RAG Agent 系统入口。

启动:
  python main.py
  → API:  http://localhost:8000/api/v1/health
  → 前端: http://localhost:8000/
  → 文档: http://localhost:8000/docs
"""

from __future__ import annotations

import uuid
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse

from app.api.routes import router as api_router
from app.core.config import settings, PROJECT_ROOT
from app.core.logging import configure_logging

# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------

logger = configure_logging(settings.app.log_level)

# ---------------------------------------------------------------------------
# 生命周期
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """应用启动/关闭时的资源管理。"""
    # === 启动 ===
    logger.info("=" * 50)
    logger.info("LegalKnowledge Agent 启动中...")
    logger.info("环境: %s | 调试: %s", settings.app.environment, settings.app.debug)
    logger.info("LLM: %s @ %s", settings.llm.model_name, settings.llm.api_base)
    logger.info("=" * 50)

    # 预热 RAG Pipeline（连接 ES/pgvector/Redis 或加载 FAISS）
    try:
        from app.rag.base import get_rag_pipeline
        await get_rag_pipeline()
        logger.info("RAG Pipeline 预热完成")
    except Exception as e:
        logger.warning("RAG Pipeline 预热跳过: %s (服务仍可启动，检索功能不可用)", e)

    yield

    # === 关闭 ===
    logger.info("正在关闭...")
    try:
        from app.rag.base import close_rag_pipeline
        await close_rag_pipeline()
    except Exception:
        pass
    logger.info("LegalKnowledge Agent 已关闭")


# ---------------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------------

app = FastAPI(
    title=settings.app.name,
    version=settings.app.version,
    debug=settings.app.debug,
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# 中间件: 请求追踪
# ---------------------------------------------------------------------------

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
    start_time = time.time()

    response = await call_next(request)

    elapsed_ms = (time.time() - start_time) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-ms"] = f"{elapsed_ms:.1f}"
    logger.info("%s %s → %s (%.0fms)", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


# ---------------------------------------------------------------------------
# 中间件: CORS
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.app.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# API 路由
# ---------------------------------------------------------------------------

app.include_router(api_router)


# ---------------------------------------------------------------------------
# 前端静态文件
# ---------------------------------------------------------------------------

FRONTEND_DIR = PROJECT_ROOT / "frontend"

if FRONTEND_DIR.exists():
    @app.get("/", response_class=FileResponse)
    async def serve_frontend():
        return FileResponse(FRONTEND_DIR / "index.html")

    logger.info("前端已挂载: http://localhost:%d/", settings.app.port)
else:
    @app.get("/")
    async def root():
        return {
            "service": settings.app.name,
            "version": settings.app.version,
            "docs": "/docs",
            "health": "/api/v1/health",
        }


# ---------------------------------------------------------------------------
# 全局异常处理
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error_type": type(exc).__name__},
    )


# ---------------------------------------------------------------------------
# 启动入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=settings.app.debug,
    )
