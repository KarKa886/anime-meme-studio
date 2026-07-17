"""人脸检测服务 — 使用 MTCNN 或 OpenCV Haar Cascade 降级方案"""

import logging
from typing import Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class FaceDetector:
    """人脸检测器，优先使用 MTCNN，失败降级到 OpenCV Haar"""

    def __init__(self):
        self._mtcnn = None
        self._haar = None
        self._mtcnn_available = False
        self._haar_available = False
        self._init_detectors()

    def _init_detectors(self):
        """初始化检测器（优先 MTCNN，降级 Haar）"""
        # 尝试 MTCNN
        try:
            from facenet_pytorch import MTCNN
            self._mtcnn = MTCNN(
                image_size=256,
                margin=80,
                keep_all=False,
                post_process=False,
                device="cpu",
            )
            self._mtcnn_available = True
            logger.info("人脸检测器: MTCNN 已就绪")
        except ImportError:
            logger.warning("facenet-pytorch 未安装，MTCNN 不可用")
        except Exception as e:
            logger.warning(f"MTCNN 初始化失败: {e}")

        # 降级方案: OpenCV Haar Cascade
        if not self._mtcnn_available:
            try:
                import cv2
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                self._haar = cv2.CascadeClassifier(cascade_path)
                if self._haar.empty():
                    logger.warning("Haar Cascade 加载失败")
                else:
                    self._haar_available = True
                    logger.info("人脸检测器: OpenCV Haar Cascade (降级方案) 已就绪")
            except ImportError:
                logger.warning("opencv-python 未安装，所有面部检测不可用")
            except Exception as e:
                logger.warning(f"Haar Cascade 初始化失败: {e}")

        if not self._mtcnn_available and not self._haar_available:
            logger.warning("人脸检测完全不可用，将默认使用风景模型")

    def has_face(self, image: Image.Image) -> bool:
        """检测图片中是否包含人脸"""
        if self._mtcnn_available:
            return self._detect_mtcnn(image)
        elif self._haar_available:
            return self._detect_haar(image)
        return False

    def _detect_mtcnn(self, image: Image.Image) -> bool:
        """MTCNN 人脸检测"""
        try:
            # MTCNN 直接接受 PIL Image
            boxes, _ = self._mtcnn.detect(image)
            return boxes is not None and len(boxes) > 0
        except Exception as e:
            logger.debug(f"MTCNN 检测异常: {e}")
            return False

    def _detect_haar(self, image: Image.Image) -> bool:
        """OpenCV Haar Cascade 人脸检测"""
        try:
            import cv2
            # 先缩放到合理尺寸加速检测
            w, h = image.size
            scale = min(1.0, 512 / max(w, h))
            if scale < 1.0:
                img_small = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            else:
                img_small = image

            gray = np.array(img_small.convert("L"))
            faces = self._haar.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
            return len(faces) > 0
        except Exception as e:
            logger.debug(f"Haar 检测异常: {e}")
            return False

    def is_available(self) -> bool:
        """检测器是否可用"""
        return self._mtcnn_available or self._haar_available


# 全局单例
_face_detector: Optional[FaceDetector] = None


def get_face_detector() -> FaceDetector:
    global _face_detector
    if _face_detector is None:
        _face_detector = FaceDetector()
    return _face_detector
