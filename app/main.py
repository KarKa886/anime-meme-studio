"""FastAPI 应用主入口

启动方式:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.middleware.rate_limit import limiter
from app.middleware.request_id import RequestIDMiddleware
from app.api.v1 import anime, meme, task
from app.services.model_registry import get_model_registry
from app.utils.file_storage import ensure_directories

# ====== 日志配置 ======
# 修复 Windows GBK 编码问题
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ====== 应用生命周期 ======
@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时加载模型，关闭时释放资源"""
    logger.info("=" * 50)
    logger.info("AnimeMemeStudio starting...")

    # 确保目录结构
    ensure_directories()

    # 加载所有 ONNX 模型
    registry = get_model_registry()
    registry.load_all()

    if registry.loaded_count == 0:
        logger.warning("WARNING: No ONNX models loaded!")
        logger.warning("   Run: python scripts/download_models.py")
    else:
        logger.info(f"[OK] {registry.loaded_count} models ready")

    logger.info(f"   URL: http://localhost:{get_settings().port}")
    logger.info(f"   Docs: http://localhost:{get_settings().port}/docs")
    logger.info("=" * 50)

    yield

    logger.info("AnimeMemeStudio shutdown")


# ====== 创建应用 ======
settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="动漫化表情包生成站 — 基于 AnimeGANv2/v3 ONNX",
    lifespan=lifespan,
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
)

# 将 limiter 挂载到 app.state（slowapi 要求）
app.state.limiter = limiter

# ====== 中间件注册（顺序重要！） ======

# 1. Request ID
app.add_middleware(RequestIDMiddleware)

# 2. CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. 静态文件服务
static_dir = str(settings.resolve_path(settings.static_dir))
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# ====== 路由注册 ======
app.include_router(anime.router)
app.include_router(meme.router)
app.include_router(task.router)

# TODO: Phase 5
# app.include_router(caption.router)


# ====== 限流异常处理 ======
from slowapi.errors import RateLimitExceeded

@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    request_id = getattr(request.state, "request_id", None)
    return JSONResponse(
        status_code=429,
        content={
            "code": 42900,
            "message": "请求太频繁了，请稍后再试",
            "data": None,
            "request_id": request_id,
        },
    )


# ====== 全局异常处理 ======
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """统一异常处理 → 标准 JSON 错误响应"""
    request_id = getattr(request.state, "request_id", None)
    logger.exception(f"未处理的异常 [request_id={request_id}]")

    return JSONResponse(
        status_code=500,
        content={
            "code": 50000,
            "message": "服务器内部错误",
            "data": None,
            "request_id": request_id,
        },
    )


# ====== 健康检查 ======
@app.get("/api/v1/health")
async def health_check():
    """健康检查端点"""
    import time
    registry = get_model_registry()
    return {
        "code": 0,
        "data": {
            "status": "ok",
            "version": settings.app_version,
            "models_loaded": registry.loaded_count,
            "models_total": registry.total_count,
        },
    }
