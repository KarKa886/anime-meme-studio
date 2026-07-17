"""表情包生成引擎 — 模板管理 + 动漫图合成 + 文字叠加

支持两种模板模式：
1. 纯布局模板：彩色背景 + 动漫图区域 + 文字槽位（无需外部图片）
2. 图片模板：叠加动漫图到预设模板图上（需模板图片资源）

当前内置 6 个抖音风格布局模板。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image, ImageDraw, ImageOps

from app.services.text_renderer import (
    _find_cjk_font,
    _load_font,
    draw_stroked_text,
    draw_stroked_text_multiline,
    fit_font_size,
    wrap_text_cjk,
)

logger = logging.getLogger(__name__)


# ============================================================
# 模板数据结构
# ============================================================

@dataclass
class ImageSlot:
    """图片槽位 — 动漫图在模板中的位置"""
    x: int
    y: int
    width: int
    height: int
    radius: int = 0  # 圆角半径，0 = 直角


@dataclass
class TextSlot:
    """文字槽位"""
    key: str                          # 槽位标识
    label: str                        # 中文标签
    x: int                            # 中心 x
    y: int                            # 中心 y
    max_width: int                    # 最大行宽
    max_height: int                   # 最大高度
    default: str                      # 默认文字
    editable: bool = True
    font_size_range: tuple[int, int] = (20, 60)
    text_color: tuple[int, int, int] = (255, 255, 255)
    stroke_color: tuple[int, int, int] = (0, 0, 0)
    stroke_width: int = 3
    align: str = "center"


@dataclass
class MemeTemplate:
    """表情包模板定义"""
    id: str
    name: str
    category: str                    # "trending" | "classic" | "funny"
    description: str
    canvas_width: int
    canvas_height: int
    background_color: tuple[int, int, int] = (30, 30, 30)
    background_image: Optional[str] = None  # 可选模板背景图路径
    image_slot: Optional[ImageSlot] = None
    text_slots: list[TextSlot] = field(default_factory=list)
    hot_score: int = 0


# ============================================================
# 内置模板
# ============================================================

BUILTIN_TEMPLATES: list[MemeTemplate] = [
    MemeTemplate(
        id="shock",
        name="震惊体",
        category="classic",
        description="上方大字震惊标题 + 中间动漫图 + 底部小字",
        canvas_width=600,
        canvas_height=700,
        background_color=(20, 20, 30),
        image_slot=ImageSlot(x=60, y=140, width=480, height=380, radius=16),
        text_slots=[
            TextSlot(
                key="main_text", label="主标题",
                x=300, y=70, max_width=540, max_height=100,
                default="震惊！这也太离谱了",
                font_size_range=(28, 52),
            ),
            TextSlot(
                key="sub_text", label="副标题",
                x=300, y=600, max_width=540, max_height=80,
                default="网友：我直接笑死 🤣",
                font_size_range=(18, 36),
                text_color=(220, 220, 220),
            ),
        ],
        hot_score=95,
    ),
    MemeTemplate(
        id="cute_pet",
        name="萌宠发言",
        category="funny",
        description="圆角动漫头像 + 对话框风格文字",
        canvas_width=600,
        canvas_height=500,
        background_color=(40, 35, 45),
        image_slot=ImageSlot(x=200, y=60, width=200, height=200, radius=100),
        text_slots=[
            TextSlot(
                key="main_text", label="台词",
                x=300, y=350, max_width=520, max_height=120,
                default="看什么看，没见过这么可爱的人吗",
                font_size_range=(22, 44),
            ),
        ],
        hot_score=88,
    ),
    MemeTemplate(
        id="before_after",
        name="前后对比",
        category="trending",
        description="左边原图 VS 右边动漫化，顶部大字吐槽",
        canvas_width=700,
        canvas_height=500,
        background_color=(25, 25, 25),
        image_slot=ImageSlot(x=350, y=80, width=300, height=300, radius=12),
        text_slots=[
            TextSlot(
                key="main_text", label="标题",
                x=350, y=45, max_width=640, max_height=50,
                default="二次元 vs 三次元",
                font_size_range=(20, 40),
            ),
            TextSlot(
                key="sub_text", label="吐槽",
                x=350, y=440, max_width=640, max_height=50,
                default="不能说一模一样，只能说毫不相干 😅",
                font_size_range=(16, 32),
                text_color=(200, 200, 200),
            ),
        ],
        hot_score=82,
    ),
    MemeTemplate(
        id="big_text",
        name="大字报",
        category="funny",
        description="全屏背景 + 超大号描边文字",
        canvas_width=600,
        canvas_height=600,
        background_color=(35, 25, 40),
        image_slot=ImageSlot(x=100, y=60, width=400, height=300, radius=16),
        text_slots=[
            TextSlot(
                key="main_text", label="大字",
                x=300, y=460, max_width=540, max_height=120,
                default="我 太 难 了",
                font_size_range=(32, 72),
                stroke_width=5,
            ),
        ],
        hot_score=78,
    ),
    MemeTemplate(
        id="confession",
        name="表白墙",
        category="trending",
        description="粉色系 + 居中动漫图 + 告白文字",
        canvas_width=600,
        canvas_height=650,
        background_color=(50, 30, 40),
        image_slot=ImageSlot(x=150, y=100, width=300, height=300, radius=20),
        text_slots=[
            TextSlot(
                key="main_text", label="告白语",
                x=300, y=60, max_width=500, max_height=50,
                default="悄悄告诉你一件事...",
                font_size_range=(22, 40),
            ),
            TextSlot(
                key="sub_text", label="回应",
                x=300, y=500, max_width=520, max_height=100,
                default="其实我也喜欢你很久了 💕",
                font_size_range=(18, 36),
                text_color=(255, 200, 220),
            ),
        ],
        hot_score=72,
    ),
    MemeTemplate(
        id="workplace",
        name="打工人",
        category="funny",
        description="暗色系 + 疲惫动漫脸 + 打工人语录",
        canvas_width=600,
        canvas_height=650,
        background_color=(25, 28, 35),
        image_slot=ImageSlot(x=150, y=80, width=300, height=300, radius=16),
        text_slots=[
            TextSlot(
                key="main_text", label="语录",
                x=300, y=500, max_width=520, max_height=120,
                default="月薪三千，气质这块必须拿捏 🤏",
                font_size_range=(22, 48),
            ),
            TextSlot(
                key="sub_text", label="署名",
                x=300, y=580, max_width=520, max_height=40,
                default="—— 一个不愿透露姓名的打工人",
                font_size_range=(14, 24),
                text_color=(180, 180, 180),
                stroke_width=2,
            ),
        ],
        hot_score=90,
    ),
]

# key → template 快速查找
_TEMPLATE_MAP: dict[str, MemeTemplate] = {t.id: t for t in BUILTIN_TEMPLATES}


# ============================================================
# 表情包生成器
# ============================================================

class MemeGenerator:
    """表情包合成引擎"""

    def __init__(self):
        self._templates = dict(_TEMPLATE_MAP)

    # ---- 模板查询 ----

    def list_templates(
        self,
        category: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[MemeTemplate], int]:
        """列出可用模板（支持分类筛选 + 分页）"""
        templates = list(self._templates.values())

        if category and category != "all":
            templates = [t for t in templates if t.category == category]

        # 按热度降序
        templates.sort(key=lambda t: t.hot_score, reverse=True)

        total = len(templates)
        start = (page - 1) * page_size
        end = start + page_size

        return templates[start:end], total

    def get_template(self, template_id: str) -> Optional[MemeTemplate]:
        """获取单个模板"""
        return self._templates.get(template_id)

    # ---- 核心合成 ----

    def generate(
        self,
        anime_image: Image.Image,
        template_id: str,
        custom_texts: Optional[dict[str, str]] = None,
        font_path: Optional[str] = None,
    ) -> Image.Image:
        """生成表情包

        Args:
            anime_image: 已动漫化的 PIL Image (RGB)
            template_id: 模板 ID
            custom_texts: 自定义文字 {slot_key: text}
            font_path: 字体路径

        Returns:
            合成后的表情包 PIL Image
        """
        template = self._templates.get(template_id)
        if template is None:
            raise ValueError(f"未知模板: {template_id}，可用: {list(self._templates.keys())}")

        custom_texts = custom_texts or {}

        # 1. 创建画布
        canvas = Image.new("RGB", (template.canvas_width, template.canvas_height),
                           template.background_color)

        # 2. 如果配置了背景图，贴上去
        if template.background_image:
            try:
                bg = Image.open(template.background_image).convert("RGB")
                bg = bg.resize((template.canvas_width, template.canvas_height))
                canvas.paste(bg, (0, 0))
            except Exception as e:
                logger.warning(f"Failed to load background image: {e}")

        # 3. 放置动漫图
        if template.image_slot:
            slot = template.image_slot
            # 缩放动漫图到槽位大小（保持宽高比，居中裁剪）
            fitted = self._fit_to_slot(anime_image, slot.width, slot.height)

            if slot.radius > 0:
                fitted = self._rounded_corners(fitted, slot.radius)

            canvas.paste(fitted, (slot.x, slot.y), fitted if fitted.mode == "RGBA" else None)

        # 4. 渲染文字
        draw = ImageDraw.Draw(canvas)
        font_path = font_path or _find_cjk_font()

        for ts in template.text_slots:
            text = custom_texts.get(ts.key, ts.default)
            if not text:
                continue

            # 二分查找最佳字号
            font_size = fit_font_size(
                text, ts.max_width, ts.max_height,
                font_path=font_path,
                size_range=ts.font_size_range,
            )
            font = _load_font(font_size, font_path)
            lines = wrap_text_cjk(text, font, ts.max_width)

            draw_stroked_text_multiline(
                draw, lines,
                position=(ts.x, ts.y),
                font=font,
                line_spacing=4,
                text_color=ts.text_color,
                stroke_color=ts.stroke_color,
                stroke_width=ts.stroke_width,
                align=ts.align,
            )

        return canvas

    # ---- 图片处理辅助 ----

    @staticmethod
    def _fit_to_slot(image: Image.Image, slot_w: int, slot_h: int) -> Image.Image:
        """缩放图片以填充槽位（保持宽高比，居中裁剪）"""
        img_w, img_h = image.size
        slot_ratio = slot_w / slot_h
        img_ratio = img_w / img_h

        if img_ratio > slot_ratio:
            # 图片更宽，按高度缩放后裁剪宽度
            new_h = slot_h
            new_w = int(slot_h * img_ratio)
        else:
            # 图片更高，按宽度缩放后裁剪高度
            new_w = slot_w
            new_h = int(slot_w / img_ratio)

        img = image.resize((new_w, new_h), Image.LANCZOS)

        # 居中裁剪
        left = (new_w - slot_w) // 2
        top = (new_h - slot_h) // 2
        img = img.crop((left, top, left + slot_w, top + slot_h))

        return img

    @staticmethod
    def _rounded_corners(image: Image.Image, radius: int) -> Image.Image:
        """给图片添加圆角（使用 alpha 蒙版）"""
        # 转换为 RGBA
        if image.mode != "RGBA":
            image = image.convert("RGBA")

        w, h = image.size
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        draw.rounded_rectangle((0, 0, w, h), radius=radius, fill=255)

        result = Image.new("RGBA", (w, h))
        result.paste(image, (0, 0), mask)
        return result


# ---- 全局单例 ----

_generator: Optional[MemeGenerator] = None


def get_meme_generator() -> MemeGenerator:
    global _generator
    if _generator is None:
        _generator = MemeGenerator()
    return _generator
