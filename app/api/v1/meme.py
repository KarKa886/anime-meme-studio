"""API 路由 — 表情包模板 & 生成 & 文案 & 热梗"""

import json
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Body, File, Form, HTTPException, Query, Request, UploadFile

from app.middleware.rate_limit import limiter
from app.schemas.common import ApiResponse
from app.schemas.meme import (
    CaptionGenerateRequest,
    CaptionGenerateResponse,
    CaptionItem,
    HotWordsRefreshResponse,
    MemeGenerateResponse,
    MemeTemplateInfo,
    MemeTemplateImageSlot,
    MemeTemplateListResponse,
    MemeTemplateTextSlot,
)
from app.services.anime_gan import get_anime_gan_service
from app.services.caption_generator import get_caption_generator
from app.services.meme_generator import MemeTemplate, get_meme_generator
from app.utils.file_storage import save_image
from app.utils.image_utils import validate_image

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/meme", tags=["Meme 表情包"])


# ============================================================
# 内置热梗词库（启动时加载，可手动刷新）
# ============================================================
_HOT_WORDS: list[dict] = [
    {"word": "精神状态美丽", "heat": 98, "category": "发疯文学", "example": "精神状态：极度美丽"},
    {"word": "发疯文学", "heat": 96, "category": "万能句式", "example": "上班哪有不疯的，硬撑罢了"},
    {"word": "家人们谁懂啊", "heat": 94, "category": "万能开头", "example": "家人们谁懂啊，周一太痛苦了"},
    {"word": "主打一个", "heat": 92, "category": "万能句式", "example": "主打一个心态好"},
    {"word": "这很难评", "heat": 90, "category": "阴阳怪气", "example": "这很难评，祝他成功吧"},
    {"word": "纯爱战士", "heat": 89, "category": "恋爱", "example": "纯爱战士应声倒地"},
    {"word": "搭子", "heat": 88, "category": "社交", "example": "寻找饭搭子，在线等"},
    {"word": "特种兵式", "heat": 86, "category": "生活方式", "example": "特种兵式旅游，24小时走遍XX"},
    {"word": "crush", "heat": 85, "category": "暧昧", "example": "今天的crush回我消息了！"},
    {"word": "i人/e人", "heat": 84, "category": "MBTI", "example": "i人社交续航：2小时"},
    {"word": "松弛感", "heat": 83, "category": "生活方式", "example": "松弛感拉满的一天"},
    {"word": "显眼包", "heat": 82, "category": "社交", "example": "今天在朋友圈当了一下显眼包"},
    {"word": "已读不回", "heat": 81, "category": "社交", "example": "已读不回也是一种回复"},
    {"word": "遥遥领先", "heat": 80, "category": "万能句式", "example": "这波操作遥遥领先"},
    {"word": "命运的齿轮", "heat": 78, "category": "人生感悟", "example": "命运的齿轮开始转动"},
    {"word": "尊嘟假嘟", "heat": 77, "category": "可爱", "example": "尊嘟假嘟，这也太好笑了"},
    {"word": "泰裤辣", "heat": 76, "category": "夸人", "example": "这个真的太裤辣"},
    {"word": "电子", "heat": 75, "category": "生活方式", "example": "吃点电子榨菜"},
    {"word": "passion", "heat": 74, "category": "打鸡血", "example": "人生就是要有 passion！"},
    {"word": "摆烂", "heat": 73, "category": "心态", "example": "今天也认真地在摆烂"},
    {"word": "怨气比鬼重", "heat": 72, "category": "打工人", "example": "周一的我怨气比鬼还重"},
    {"word": "已老实", "heat": 71, "category": "万能结尾", "example": "不说了，已老实"},
    {"word": "人生易如反掌", "heat": 70, "category": "装逼", "example": "搞定！人生易如反掌"},
    {"word": "淡淡综合征", "heat": 68, "category": "心态", "example": "淡淡综合征晚期，对一切都淡淡的"},
    {"word": "那咋了", "heat": 67, "category": "万能回复", "example": "那咋了？"},
]
_HOT_WORDS_UPDATED_AT = datetime.now(timezone.utc)


# ---- 模板查询 ----

@router.get("/templates", response_model=ApiResponse[MemeTemplateListResponse])
async def list_templates(
    request: Request,
    category: str = Query(default="all", description="分类筛选: all/trending/classic/funny"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=50),
):
    """获取可用的表情包模板列表"""
    gen = get_meme_generator()
    templates, total = gen.list_templates(category=category, page=page, page_size=page_size)

    items = [_template_to_schema(t) for t in templates]

    return ApiResponse.ok(MemeTemplateListResponse(
        templates=items,
        total=total,
        page=page,
        page_size=page_size,
    ))


# ---- 表情包生成 ----

@router.post("/generate", response_model=ApiResponse[MemeGenerateResponse])
@limiter.limit("15/minute")
async def generate_meme(
    request: Request,
    image: UploadFile = File(...),
    template_id: str = Form(...),
    custom_texts: str = Form(default="{}"),
    style: str = Form(default="auto"),
):
    """
    上传照片 → 动漫化 → 合成表情包

    - **image**: 照片文件 (jpg/png/webp, ≤10MB)
    - **template_id**: 模板 ID，从 /meme/templates 获取
    - **custom_texts**: 自定义文字 JSON，如 `{"main_text": "周五了！", "sub_text": "冲"}`
    - **style**: 动漫风格 (默认 "auto")
    """
    # 1. 验证模板
    gen = get_meme_generator()
    template = gen.get_template(template_id)
    if template is None:
        raise HTTPException(
            status_code=404,
            detail=f"模板不存在: {template_id}，可用: {[t.id for t in gen.list_templates()[0]]}",
        )

    # 2. 解析自定义文字
    try:
        texts: dict[str, str] = json.loads(custom_texts)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="custom_texts 不是合法的 JSON")

    # 3. 验证上传图片
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件")

    content = await image.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="上传的图片为空")

    try:
        pil_image = validate_image(content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 4. 动漫化
    anime_service = get_anime_gan_service()
    try:
        result = anime_service.infer(pil_image, style=style, auto_face=True)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("动漫化推理失败")
        raise HTTPException(status_code=500, detail=f"推理服务异常: {e}")

    # 5. 合成表情包
    try:
        meme_image = gen.generate(
            anime_image=result["image"],
            template_id=template_id,
            custom_texts=texts,
        )
    except Exception as e:
        logger.exception("表情包合成失败")
        raise HTTPException(status_code=500, detail=f"表情包合成异常: {e}")

    # 6. 保存结果
    url, path = save_image(meme_image, prefix="meme")
    logger.info(f"表情包已生成: {url} (模板: {template_id}, 风格: {result['style_used']})")

    return ApiResponse.ok(MemeGenerateResponse(
        task_id="",  # 同步完成，无需 task_id
        status="completed",
        result={
            "image_url": url,
            "template_used": template_id,
            "style_used": result["style_used"],
            "width": meme_image.width,
            "height": meme_image.height,
            "processing_time_ms": round(result["processing_time_ms"], 1),
        },
    ))


# ---- AI 文案生成 ----

@router.post("/caption/generate", response_model=ApiResponse[CaptionGenerateResponse])
@limiter.limit("30/minute")
async def generate_caption(request: Request, body: CaptionGenerateRequest = Body(...)):
    """
    根据用户描述生成表情包文案

    - **prompt**: 你的心情/场景描述（如"我是一个苦命的打工人，今天周五了"）
    - **style**: 文案风格 (funny/sarcastic/cute/motivational/romantic)
    - **count**: 返回几条备选文案 (1-5)
    """
    gen = get_caption_generator()
    result = await gen.generate(
        prompt=body.prompt,
        style=body.style,
        count=body.count,
    )

    captions = [
        CaptionItem(
            text=c["text"],
            style=c["style"],
            source=c["source"],
            length=c["length"],
        )
        for c in result["captions"]
    ]

    return ApiResponse.ok(CaptionGenerateResponse(
        captions=captions,
        prompt_used=body.prompt,
        generated_at=result["generated_at"],
    ))


# ---- 热梗刷新 ----

@router.get("/hot-words", response_model=ApiResponse[HotWordsRefreshResponse])
async def get_hot_words(request: Request):
    """获取当前热梗词库，供前端展示或文案参考"""
    return ApiResponse.ok(HotWordsRefreshResponse(
        source="builtin",
        fetched_at=_HOT_WORDS_UPDATED_AT.isoformat(),
        new_words_count=len(_HOT_WORDS),
        top_words=_HOT_WORDS[:15],
    ))


@router.post("/hot-words/refresh", response_model=ApiResponse[HotWordsRefreshResponse])
@limiter.limit("5/minute")
async def refresh_hot_words(request: Request):
    """手动刷新热梗词库（当前版本从内置词库重新加载）"""
    global _HOT_WORDS_UPDATED_AT
    _HOT_WORDS_UPDATED_AT = datetime.now(timezone.utc)
    logger.info("Hot words refreshed at %s", _HOT_WORDS_UPDATED_AT)
    return ApiResponse.ok(HotWordsRefreshResponse(
        source="builtin",
        fetched_at=_HOT_WORDS_UPDATED_AT.isoformat(),
        new_words_count=len(_HOT_WORDS),
        top_words=_HOT_WORDS[:15],
    ))


# ---- 辅助 ----

def _template_to_schema(t: MemeTemplate) -> MemeTemplateInfo:
    """将内部 MemeTemplate 转为 API 响应 schema"""
    text_slots = [
        MemeTemplateTextSlot(
            key=ts.key,
            label=ts.label,
            max_length=100,
            default=ts.default,
            editable=ts.editable,
        )
        for ts in t.text_slots
    ]

    image_slot = None
    if t.image_slot:
        image_slot = MemeTemplateImageSlot(
            label="你的动漫照片",
            position={
                "x": t.image_slot.x,
                "y": t.image_slot.y,
                "width": t.image_slot.width,
                "height": t.image_slot.height,
            },
            shape="rounded_rect" if t.image_slot.radius > 0 else "rect",
        )

    return MemeTemplateInfo(
        id=t.id,
        name=t.name,
        category=t.category,
        source="builtin",
        thumbnail_url="",  # 无缩略图
        description=t.description,
        text_slots=text_slots,
        image_slot=image_slot,
        hot_score=t.hot_score,
    )
