"""图片预处理/后处理工具函数

预处理流程参考 AnimeGANv2/v3 官方仓库:
  - v2 风景: resize(256) → normalize [-1,1] → HWC→CHW
  - v2 人像: resize(512) → RGB→BGR → *2-1 → HWC→CHW
  - v3: resize(32倍数) → RGB→BGR → /127.5-1 → HWC→CHW
"""

import numpy as np
from PIL import Image


def preprocess_v2_landscape(image: Image.Image) -> np.ndarray:
    """
    AnimeGANv2 风景模型预处理 (256×256 输入)
    参考: bryandlee/animegan2-pytorch test.py
    """
    img = image.resize((256, 256), Image.BICUBIC)
    arr = np.array(img).astype(np.float32)
    arr = arr / 127.5 - 1.0  # 归一化到 [-1, 1]
    arr = np.transpose(arr, (2, 0, 1))  # HWC → CHW
    arr = np.expand_dims(arr, axis=0)  # (1, 3, 256, 256)
    return arr


def preprocess_v2_face(image: Image.Image) -> np.ndarray:
    """
    AnimeGANv2 人像模型预处理 (512×512 输入)
    参考: face_paint_512_v2_0 ONNX 推理代码
    """
    img = image.resize((512, 512), Image.BICUBIC)
    arr = np.array(img).astype(np.float32)
    arr = arr[:, :, ::-1].copy()  # RGB → BGR
    arr = arr.transpose(2, 0, 1)  # HWC → CHW
    arr = arr * 2 - 1  # 缩放到 [-1, 1]
    arr = arr.reshape(-1, 3, 512, 512)
    return arr


def preprocess_v3(image: Image.Image) -> np.ndarray:
    """
    AnimeGANv3 预处理 (动态尺寸, 取32的倍数)
    NCHW 格式 — 用于 PortraitSketch 等部分 v3 模型
    """
    w, h = image.size
    new_w = max(32, (w // 32) * 32)
    new_h = max(32, (h // 32) * 32)
    img = image.resize((new_w, new_h), Image.BICUBIC)

    arr = np.array(img).astype(np.float32)
    arr = arr[:, :, ::-1].copy()  # RGB → BGR
    arr = arr / 127.5 - 1.0  # 归一化到 [-1, 1]
    arr = np.transpose(arr, (2, 0, 1))  # HWC → CHW
    arr = np.expand_dims(arr, axis=0)  # (1, 3, H, W)
    return arr


def preprocess_v3_nhwc(image: Image.Image) -> np.ndarray:
    """
    AnimeGANv3 预处理 — NHWC 格式 (H, W, 3)
    用于 Hayao / Shinkai 等风景 v3 模型
    """
    w, h = image.size
    new_w = max(32, (w // 32) * 32)
    new_h = max(32, (h // 32) * 32)
    img = image.resize((new_w, new_h), Image.BICUBIC)

    arr = np.array(img).astype(np.float32)
    arr = arr[:, :, ::-1].copy()  # RGB → BGR
    arr = arr / 127.5 - 1.0  # 归一化到 [-1, 1]
    arr = np.expand_dims(arr, axis=0)  # (1, H, W, 3) — NHWC
    return arr


def preprocess(image: Image.Image, version: str = "v2", input_size: int = 256,
               input_format: str = "nchw") -> np.ndarray:
    """统一预处理入口，根据模型版本分派"""
    if version == "v3":
        if input_format == "nhwc":
            return preprocess_v3_nhwc(image)
        return preprocess_v3(image)
    elif input_size == 512:
        return preprocess_v2_face(image)
    else:
        return preprocess_v2_landscape(image)


def postprocess(output: np.ndarray, output_format: str = "nchw") -> Image.Image:
    """
    后处理
    NCHW: (1, 3, H, W) → PIL Image
    NHWC: (1, H, W, 3) → PIL Image
    """
    arr = np.squeeze(output)  # 去掉 batch 维度

    if output_format == "nhwc":
        # arr shape: (H, W, 3) — 无需 transpose
        pass
    else:
        # arr shape: (3, H, W) → (H, W, 3)
        arr = np.transpose(arr, (1, 2, 0))

    arr = ((arr + 1.0) * 127.5)  # [-1, 1] → [0, 255]
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    arr = arr[:, :, ::-1]  # BGR → RGB
    return Image.fromarray(arr)


def resize_to_fit(image: Image.Image, max_size: int = 1024) -> Image.Image:
    """保持宽高比缩放图片，使最长边不超过 max_size"""
    w, h = image.size
    if max(w, h) <= max_size:
        return image
    ratio = max_size / max(w, h)
    new_size = (int(w * ratio), int(h * ratio))
    return image.resize(new_size, Image.LANCZOS)


def validate_image(image_bytes: bytes, max_size: int = 10 * 1024 * 1024) -> Image.Image:
    """验证并打开上传的图片"""
    if len(image_bytes) > max_size:
        raise ValueError(f"文件大小超过限制 ({max_size // (1024*1024)}MB)")

    try:
        image = Image.open(__import__("io").BytesIO(image_bytes))
        image.verify()  # 验证图片完整性
        # verify 后需要重新打开
        image = Image.open(__import__("io").BytesIO(image_bytes))
    except Exception:
        raise ValueError("无法解析图片文件，请确认上传的是有效的图片")

    if image.format not in ("JPEG", "PNG", "WEBP"):
        raise ValueError(f"不支持的图片格式: {image.format}，仅支持 JPEG/PNG/WEBP")

    # 统一转为 RGB
    if image.mode in ("RGBA", "P", "LA"):
        rgb_image = Image.new("RGB", image.size, (255, 255, 255))
        rgb_image.paste(image, mask=image.split()[-1] if image.mode == "RGBA" else None)
        image = rgb_image
    elif image.mode != "RGB":
        image = image.convert("RGB")

    return image
