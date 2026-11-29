"""AgriVLM API 中间件（缓存 + 日志）"""

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from src.utils.logging import get_logger

logger = get_logger("api.middleware")


class CacheMiddleware(BaseHTTPMiddleware):
    """Redis 缓存中间件（高频 GET 请求）。

    仅缓存 GET 请求，POST 不缓存。
    """

    def __init__(self, app, redis_url: str = "redis://localhost:6379/0", ttl: int = 3600):
        super().__init__(app)
        self.redis_url = redis_url
        self.ttl = ttl

    async def dispatch(self, request: Request, call_next) -> Response:
        # 只缓存 GET
        if request.method != "GET":
            return await call_next(request)

        cache_key = f"agrivlm:{request.url.path}?{request.url.query}"

        # 尝试从缓存读取
        try:
            import redis as redis_lib
            client = redis_lib.Redis.from_url(self.redis_url, socket_connect_timeout=1)
            cached = client.get(cache_key)
            if cached:
                logger.info(f"Cache hit: {cache_key}")
                return Response(
                    content=cached,
                    status_code=200,
                    media_type="application/json",
                )
        except Exception:
            pass  # Redis 不可用则跳过

        response = await call_next(request)
        return response
