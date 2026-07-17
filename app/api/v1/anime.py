"""API 路由 — 单图动漫化"""

import logging

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app.config import get_settings
from app.middleware.rate_limit import limiter
from app.schemas.anime import (
    AnimePhotoResponse,
    StyleInfo,
    StyleListResponse,
)
from app.schemas.common import ApiResponse
from app.services.anime_diffusion import get_diffusion_service
from app.services.anime_gan import get_anime_gan_service
from app.services.model_registry import get_model_registry
from app.utils.file_storage import save_image
from app.utils.image_utils import validate_image

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/anime", tags=["Anime 动漫化"])


@router.get("/styles", response_model=ApiResponse[StyleListResponse])
async def list_styles(request: Request):
    """获取所有可用的动漫化风格"""
    registry = get_model_registry()
    models = registry.get_available_styles()

    styles = [
        StyleInfo(
            id=key,
            name=m.name,
            model_version=m.version,
            description=_get_style_description(key),
            best_for=m.best_for,
        )
        for key, m in registry._models.items()
        if m.is_loaded
    ]

    default = registry.get_default_style()
    return ApiResponse.ok(StyleListResponse(styles=styles, default=default))


@router.post("/photo", response_model=ApiResponse[AnimePhotoResponse])
@limiter.limit("20/minute")
async def anime_photo(
    request: Request,
    image: UploadFile = File(...),
    style: str = Form(default="auto"),
    auto_face: bool = Form(default=True),
):
    """
    上传图片 → 动漫化 → 返回结果

    - **image**: 图片文件 (jpg/png/webp, ≤10MB)
    - **style**: 动漫风格 (默认 "auto" 自动选择)
    - **auto_face**: 是否自动检测人脸并选择最佳模型
    """
    # 1. 验证文件
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件")

    content = await image.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="上传的图片为空")

    try:
        pil_image = validate_image(content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 2. 动漫化
    service = get_anime_gan_service()
    try:
        result = service.infer(pil_image, style=style, auto_face=auto_face)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("推理失败")
        raise HTTPException(status_code=500, detail=f"推理服务异常: {e}")

    # 3. 保存结果
    url, path = save_image(result["image"], prefix="anime")
    logger.info(f"图片已保存: {url}")

    return ApiResponse.ok(AnimePhotoResponse(
        image_url=url,
        style_used=result["style_used"],
        model_version=result["model_version"],
        has_face=result["has_face"],
        width=result["image"].width,
        height=result["image"].height,
        processing_time_ms=round(result["processing_time_ms"], 1),
    ))


@router.post("/photo/enhanced", response_model=ApiResponse[AnimePhotoResponse])
@limiter.limit("10/minute")
async def anime_photo_enhanced(
    request: Request,
    image: UploadFile = File(...),
    style: str = Form(default="auto"),
    prompt: str = Form(default="anime style, studio ghibli, high quality, clean lines"),
):
    """
    ⭐ AI 增强动漫化 — Z-Anime 6B 扩散模型 (最新 SOTA)

    流程: Z-Anime云端 → 失败则降级 AnimeGANv3 本地

    - **image**: 图片文件
    - **style**: 动漫风格 (云端模式下作为 prompt 补充)
    - **prompt**: 自定义提示词 (英文效果更好)
    """
    # 1. 验证
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件")
    content = await image.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="上传的图片为空")
    try:
        pil_image = validate_image(content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    settings = get_settings()

    # 2. 尝试 Z-Anime 云端
    z_anime_used = False
    try:
        # 根据风格选择 prompt
        style_prompts = {
            "v3_hayao": "anime style, studio ghibli, hayao miyazaki, soft colors, hand-drawn, masterpiece",
            "v3_shinkai": "anime style, makoto shinkai, beautiful sky, vibrant lighting, cinematic, masterpiece",
            "v3_jp_face": "anime portrait, japanese manga style, clean lines, cel shaded, high quality",
            "v3_portrait_sketch": "anime sketch style, pencil drawing, portrait, artistic",
        }
        final_prompt = style_prompts.get(style, prompt)

        diffusion = get_diffusion_service()
        result = await diffusion.infer(pil_image, prompt=final_prompt)
        z_anime_used = True
        logger.info(f"Z-Anime success: {result['elapsed_ms']:.0f}ms")

    except Exception as e:
        logger.warning(f"Z-Anime failed, falling back to local AnimeGANv3: {e}")

        # 3. 降级到本地 AnimeGANv3
        gan = get_anime_gan_service()
        try:
            gan_result = gan.infer(pil_image, style=style, auto_face=True)
            pil_image = gan_result["image"]
            style_used = gan_result["style_used"]
            model_ver = gan_result["model_version"]
            has_face = gan_result["has_face"]
            elapsed = gan_result["processing_time_ms"]
            source = "local"
        except Exception as gan_e:
            raise HTTPException(status_code=500, detail=f"本地推理也失败了: {gan_e}")

    if z_anime_used:
        pil_image = result["image"]
        style_used = "AI Enhanced (Z-Anime 6B)"
        model_ver = "z-anime"
        has_face = True
        elapsed = result["elapsed_ms"]
        source = "huggingface"

    # 4. 保存
    url, path = save_image(pil_image, prefix=f"anime_{source}")
    logger.info(f"图片已保存 ({source}): {url}")

    return ApiResponse.ok(AnimePhotoResponse(
        image_url=url,
        style_used=style_used,
        model_version=model_ver,
        has_face=has_face,
        width=pil_image.width,
        height=pil_image.height,
        processing_time_ms=round(elapsed, 1),
    ))


def _get_style_description(style_id: str) -> str:
    """获取风格的描述文本"""
    descriptions = {
        # v3 高质量
        "v3_hayao": "⭐ 宫崎骏 v3 — 质量最好的通用动漫化，温暖治愈",
        "v3_shinkai": "⭐ 新海诚 v3 — 唯美光影，天空质感绝佳",
        "v3_jp_face": "⭐ 日漫人像 v3 — 最优人像动漫化，面部自然",
        "v3_portrait_sketch": "V3 人像素描 — 手绘线稿质感",
        "v3_paprika": "V3 今敏风格 — 绚丽奇幻色彩",
        # v2 备选
        "hayao": "V2 宫崎骏风景 (256px)",
        "shinkai": "V2 新海诚风景 (256px)",
        "paprika": "V2 今敏风景 (256px)",
        "face_v2": "V2 人像专用 (512px)",
    }
    return descriptions.get(style_id, "动漫风格转换")
