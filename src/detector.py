"""
RetinaFace 人脸检测器
基于 RKNNLite 在 NPU 上运行 RetinaFace-MobileNet0.25
"""

import cv2
import numpy as np
from rknnlite.api import RKNNLite

from utils.preprocess import preprocess_retinaface
from utils.postprocess import parse_retinaface_output
from src.config import (
    RETINAFACE_MODEL,
    RETINAFACE_INPUT_SIZE,
    DETECTION_THRESHOLD,
    NMS_THRESHOLD,
    DETECTOR_CORE,
)


class RetinaFaceDetector:
    """
    RetinaFace 人脸检测器，负责检测图像中的人脸位置和关键点

    使用方式：
        detector = RetinaFaceDetector()
        faces = detector.detect(img)
        # faces: [{'bbox': [x1,y1,x2,y2], 'confidence': 0.95, 'landmarks': [[x,y]*5]}, ...]
    """

    def __init__(self, model_path=None, core_mask=None):
        """
        初始化 RetinaFace 检测器

        Args:
            model_path: RKNN 模型文件路径，默认使用 config 中的路径
            core_mask: NPU 核心分配，默认 DETECTOR_CORE
        """
        self.model_path = model_path or RETINAFACE_MODEL
        self.core_mask = core_mask if core_mask is not None else DETECTOR_CORE
        self.input_size = RETINAFACE_INPUT_SIZE
        self.rknn = None
        self._initialized = False

    def init(self):
        """加载模型并初始化 NPU 运行时"""
        if self._initialized:
            return

        self.rknn = RKNNLite()
        ret = self.rknn.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError(
                f"加载 RetinaFace 模型失败: {self.model_path}\n"
                f"错误码: {ret}\n"
                f"请确认模型文件存在且为 RK3576 平台预转换的 .rknn 文件。"
            )

        ret = self.rknn.init_runtime(core_mask=self.core_mask)
        if ret != 0:
            raise RuntimeError(f"初始化 RetinaFace NPU 运行时失败，错误码: {ret}")

        self._initialized = True
        print(f"[RetinaFace] 模型已加载，NPU核心: {self.core_mask}")

    def detect(self, img):
        """
        检测图像中的人脸

        Args:
            img: BGR 格式图像 (H, W, 3)

        Returns:
            list of dict: 人脸检测结果列表
                每个结果包含: 'bbox', 'confidence', 'landmarks'
        """
        if not self._initialized:
            self.init()

        h, w = img.shape[:2]

        # 预处理
        img_input = preprocess_retinaface(img, self.input_size)

        # NPU 推理
        outputs = self.rknn.inference(inputs=[img_input])

        # 解析输出
        faces = parse_retinaface_output(
            outputs, h, w,
            detection_threshold=DETECTION_THRESHOLD,
            nms_threshold=NMS_THRESHOLD,
        )
        return faces

    def release(self):
        """释放 NPU 资源"""
        if self.rknn is not None:
            self.rknn.release()
            self._initialized = False
            print("[RetinaFace] 资源已释放")

    def __enter__(self):
        self.init()
        return self

    def __exit__(self, *args):
        self.release()

    def __del__(self):
        self.release()
