"""文字渲染引擎 — 描边文字 / CJK 自动换行 / 动态字号适配

抖音表情包的核心视觉 = 粗体白字 + 黑色描边。
Pillow 原生不支持 text stroke，用八方向偏移绘制模拟。
"""

import logging
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# Windows 系统自带的中文字体搜索路径
_CJK_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",       # 微软雅黑 (首选)
    "C:/Windows/Fonts/msyhbd.ttc",     # 微软雅黑粗体
    "C:/Windows/Fonts/simhei.ttf",     # 黑体
    "C:/Windows/Fonts/simsun.ttc",     # 宋体
    "C:/Windows/Fonts/STHeiti Light.ttc",  # 华文黑体
    "C:/Windows/Fonts/Deng.ttf",       # 等线
]

# Linux 备选
_CJK_FONT_CANDIDATES_LINUX = [
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
]


def _find_cjk_font() -> Optional[str]:
    """查找系统中可用的 CJK 字体"""
    for path in _CJK_FONT_CANDIDATES + _CJK_FONT_CANDIDATES_LINUX:
        if Path(path).exists():
            return path
    return None


def _load_font(size: int, font_path: Optional[str] = None) -> ImageFont.FreeTypeFont:
    """加载指定字号的字体"""
    path = font_path or _find_cjk_font()

    if path and Path(path).exists():
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass

    # 回退到 Pillow 默认字体（不支持中文，但不会崩溃）
    logger.warning("No CJK font found, text rendering will fall back to default font (no Chinese support)")
    return ImageFont.load_default()


def wrap_text_cjk(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    """逐字符测量宽度，超出 max_width 时换行（兼容中英文混排）

    Args:
        text: 待排版的文本
        font: PIL 字体对象
        max_width: 每行最大像素宽度

    Returns:
        按行分割的字符串列表
    """
    lines: list[str] = []
    current = ""

    for char in text:
        test = current + char
        bbox = font.getbbox(test)
        test_width = bbox[2] - bbox[0] if bbox else 0

        if test_width > max_width and current:
            lines.append(current)
            current = char
        else:
            current = test

    if current:
        lines.append(current)

    return lines or [text]


def fit_font_size(
    text: str,
    max_width: int,
    max_height: int,
    font_path: Optional[str] = None,
    size_range: tuple[int, int] = (16, 80),
) -> int:
    """二分查找不溢出容器的最大字号

    Args:
        text: 要渲染的文本
        max_width: 容器最大宽度 (px)
        max_height: 容器最大高度 (px)
        font_path: 字体路径
        size_range: (最小字号, 最大字号)

    Returns:
        最佳字号
    """
    lo, hi = size_range
    best = lo

    while lo <= hi:
        mid = (lo + hi) // 2
        font = _load_font(mid, font_path)
        lines = wrap_text_cjk(text, font, max_width)

        # 计算总高度
        total_h = 0
        for line in lines:
            bbox = font.getbbox(line)
            line_h = bbox[3] - bbox[1] if bbox else mid
            total_h += line_h

        if total_h <= max_height:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    return best


def draw_stroked_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    position: tuple[int, int],
    font: ImageFont.FreeTypeFont,
    text_color: tuple[int, int, int] = (255, 255, 255),
    stroke_color: tuple[int, int, int] = (0, 0, 0),
    stroke_width: int = 3,
    anchor: Optional[str] = None,
):
    """绘制带描边的文字（八方向偏移 + 中心）

    Args:
        draw: PIL ImageDraw 对象
        text: 文字内容
        position: 绘制位置 (x, y)
        font: PIL 字体
        text_color: 文字颜色 (R, G, B)
        stroke_color: 描边颜色 (R, G, B)
        stroke_width: 描边宽度 (px)
        anchor: PIL 文字锚点，如 "mm" 表示居中
    """
    x, y = position

    # 8 方向偏移量
    offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    for dx, dy in offsets:
        for i in range(stroke_width):
            off = i + 1
            draw.text(
                (x + dx * off, y + dy * off),
                text,
                font=font,
                fill=stroke_color,
                anchor=anchor,
            )

    # 中心画主文字
    draw.text((x, y), text, font=font, fill=text_color, anchor=anchor)


def draw_stroked_text_multiline(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    position: tuple[int, int],
    font: ImageFont.FreeTypeFont,
    line_spacing: int = 4,
    text_color: tuple[int, int, int] = (255, 255, 255),
    stroke_color: tuple[int, int, int] = (0, 0, 0),
    stroke_width: int = 3,
    align: str = "center",
    max_width: int = 0,
):
    """绘制多行带描边文字

    Args:
        draw: PIL ImageDraw 对象
        lines: 文字行列表
        position: 第一行起始位置 (x, y)
        font: PIL 字体
        line_spacing: 行间距 (px)
        text_color: 文字颜色
        stroke_color: 描边颜色
        stroke_width: 描边宽度
        align: 对齐方式 ("left" | "center" | "right")
        max_width: 用于对齐计算的区域宽度（0 = 自动）
    """
    x, y = position

    for line in lines:
        bbox = font.getbbox(line)
        line_w = bbox[2] - bbox[0] if bbox else 0
        line_h = bbox[3] - bbox[1] if bbox else font.size

        if align == "center":
            lx = x - line_w // 2
        elif align == "right":
            lx = x - line_w
        else:
            lx = x

        draw_stroked_text(
            draw, line, (lx, y), font,
            text_color=text_color,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
        )
        y += line_h + line_spacing


def render_text_on_image(
    image: Image.Image,
    text: str,
    position: tuple[int, int],
    font_size: int,
    font_path: Optional[str] = None,
    text_color: tuple[int, int, int] = (255, 255, 255),
    stroke_color: tuple[int, int, int] = (0, 0, 0),
    stroke_width: int = 3,
    max_width: int = 0,
    align: str = "center",
    line_spacing: int = 4,
) -> Image.Image:
    """在图片上渲染带描边文字（便捷函数，返回新图片）

    Args:
        image: 原始图片
        text: 文字内容
        position: 文字中心位置 (x, y)
        font_size: 字号
        font_path: 字体路径
        text_color: 文字颜色
        stroke_color: 描边颜色
        stroke_width: 描边宽度
        max_width: 最大行宽 (0 = 使用图片宽度的 90%)
        align: 对齐方式
        line_spacing: 行间距

    Returns:
        渲染后的图片（新对象，不修改原图）
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size, font_path)

    effective_max_width = max_width or int(img.width * 0.9)
    lines = wrap_text_cjk(text, font, effective_max_width)

    draw_stroked_text_multiline(
        draw,
        lines,
        position,
        font,
        line_spacing=line_spacing,
        text_color=text_color,
        stroke_color=stroke_color,
        stroke_width=stroke_width,
        align=align,
    )

    return img
