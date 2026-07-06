"""
API 认证中间件。

支持两种认证方式:
  1. API Key — X-API-Key header（机器对机器）
  2. JWT Token — Authorization: Bearer <token>（用户登录场景）

在路由中通过 Depends 注入使用:
  @router.post("/ask")
  async def ask(request: AskRequest, auth=Depends(verify_auth)):
"""

from __future__ import annotations

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings

# --- 认证方案 ---

api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)
bearer_scheme = HTTPBearer(auto_error=False)


async def verify_api_key(api_key: str | None = Security(api_key_scheme)) -> str:
    """验证 API Key。"""
    if not api_key:
        raise HTTPException(status_code=401, detail="缺少 API Key (X-API-Key header)")

    expected = settings.security.api_key
    if not expected:
        # 未配置 API Key = 认证关闭（开发模式）
        return api_key

    if api_key != expected:
        raise HTTPException(status_code=403, detail="无效的 API Key")

    return api_key


async def verify_jwt(
    credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
) -> dict:
    """验证 JWT Token。"""
    if not credentials:
        raise HTTPException(status_code=401, detail="缺少 Authorization header")

    import jwt

    try:
        payload = jwt.decode(
            credentials.credentials,
            settings.security.jwt_secret,
            algorithms=["HS256"],
        )
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token 已过期")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="无效的 Token")


async def verify_auth(
    api_key: str | None = Security(api_key_scheme),
    credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
) -> str:
    """统一认证入口 — API Key 或 JWT 任一有效即可。

    优先级: JWT > API Key
    """
    # 如果都没配置，允许无认证访问（开发模式）
    if not settings.security.api_key and not settings.security.jwt_secret:
        return "anonymous"

    # 尝试 JWT
    if credentials:
        try:
            await verify_jwt(credentials)
            return "jwt"
        except HTTPException:
            pass

    # 尝试 API Key
    if api_key:
        return await verify_api_key(api_key)

    raise HTTPException(status_code=401, detail="请提供有效的 API Key 或 JWT Token")
