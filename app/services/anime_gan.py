"""AnimeGAN ONNX 推理服务 — 对单张图片执行风格迁移"""

import logging
import time
from typing import Optional

import numpy as np
from PIL import Image

from app.services.model_registry import ModelInfo, get_model_registry
from app.utils.image_utils import preprocess, postprocess, resize_to_fit

logger = logging.getLogger(__name__)


class AnimeGANService:
    """动漫化推理服务"""

    def __init__(self):
        self.registry = get_model_registry()

    def infer(
        self,
        image: Image.Image,
        style: str = "auto",
        auto_face: bool = True,
    ) -> dict:
        """
        对单张图片执行动漫化推理

        Args:
            image: PIL Image (RGB)
            style: 目标风格 ("auto" 表示自动选择)
            auto_face: 是否自动检测人脸并使用最佳模型

        Returns:
            dict: {
                "image": PIL Image (结果图),
                "style_used": str,
                "model_version": str,
                "has_face": bool,
                "processing_time_ms": float,
            }
        """
        t_start = time.time()

        # 1. 人脸检测
        has_face = False
        if auto_face:
            has_face = self._detect_face(image)

        # 2. 选择模型
        model = self._select_model(style, has_face, auto_face)
        if model is None:
            raise RuntimeError("没有可用的动漫化模型，请先下载 ONNX 模型文件")

        logger.info(f"推理: style={style}, auto_face={auto_face}, "
                     f"has_face={has_face}, selected={model.name} (v{model.version})")

        # 3. 预处理
        fmt = getattr(model, "input_format", "nchw")
        input_tensor = preprocess(image, version=model.version, input_size=model.input_size,
                                  input_format=fmt)

        # 4. ONNX 推理
        input_name = model.session.get_inputs()[0].name
        output_name = model.session.get_outputs()[0].name
        output = model.session.run([output_name], {input_name: input_tensor})[0]

        # 5. 后处理
        output_format = fmt  # output format matches input format
        result_image = postprocess(output, output_format=output_format)

        # 6. 将结果缩放回原始输入尺寸
        result_image = result_image.resize(image.size, Image.LANCZOS)

        elapsed_ms = (time.time() - t_start) * 1000
        logger.info(f"推理完成: {elapsed_ms:.0f}ms")

        return {
            "image": result_image,
            "style_used": style if style != "auto" else model.name,
            "model_version": model.version,
            "has_face": has_face,
            "processing_time_ms": elapsed_ms,
        }

    def _select_model(
        self, style: str, has_face: bool, auto_face: bool
    ) -> Optional[ModelInfo]:
        """选择最佳模型"""
        if style != "auto":
            model = self.registry.get_model(style)
            if model:
                return model
            logger.warning(f"指定风格 {style} 不可用，尝试自动选择")

        if auto_face and has_face:
            # 优先 v3 人像模型
            for key in ["v3_jp_face", "v3_portrait_sketch", "face_v2"]:
                model = self.registry.get_model(key)
                if model:
                    return model

        # 无人脸或 auto_face=False → 优先 v3 风景模型
        for key in ["v3_hayao", "v3_shinkai", "v3_paprika", "hayao", "shinkai", "paprika"]:
            model = self.registry.get_model(key)
            if model:
                return model

        # 兜底：返回第一个可用的
        available = self.registry.get_available_styles()
        return available[0] if available else None

    def _detect_face(self, image: Image.Image) -> bool:
        """简单的人脸检测（使用 OpenCV Haar Cascade 作为轻量级替代）"""
        try:
            # 尝试 MTCNN（更准确）
            from app.services.face_detector import get_face_detector
            detector = get_face_detector()
            return detector.has_face(image)
        except Exception as e:
            logger.debug(f"人脸检测失败(将按无脸处理): {e}")
            return False


# 全局单例
_anime_gan_service: Optional[AnimeGANService] = None


def get_anime_gan_service() -> AnimeGANService:
    global _anime_gan_service
    if _anime_gan_service is None:
        _anime_gan_service = AnimeGANService()
    return _anime_gan_service
