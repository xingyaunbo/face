"""
ONNX Runtime 版 RetinaFace 人脸检测器
使用 ONNX 模型在 CPU/GPU 上运行，无需 NPU 硬件
"""

import cv2
import numpy as np
import onnxruntime as ort

from utils.preprocess import preprocess_retinaface
from utils.postprocess import parse_retinaface_output
from src.config import (
    RETINAFACE_INPUT_SIZE,
    DETECTION_THRESHOLD,
    NMS_THRESHOLD,
)


class ONNXRetinaFaceDetector:
    """
    ONNX 版 RetinaFace 检测器

    与 RKNN 版保持完全相同的接口，但后端使用 ONNX Runtime
    """

    def __init__(self, model_path=None):
        self.model_path = model_path
        self.input_size = RETINAFACE_INPUT_SIZE
        self.session = None
        self._initialized = False

    def init(self):
        if self._initialized:
            return

        if self.model_path is None:
            from src.backend import get_model_path
            self.model_path = get_model_path("retinaface")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"RetinaFace ONNX 模型不存在: {self.model_path}\n"
                f"请下载模型放到 models/ONNX/ 目录"
            )

        import os
        # 创建 ONNX Runtime 会话
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        try:
            self.session = ort.InferenceSession(
                self.model_path, sess_options, providers=providers
            )
        except Exception:
            self.session = ort.InferenceSession(
                self.model_path, sess_options, providers=['CPUExecutionProvider']
            )

        self.input_name = self.session.get_inputs()[0].name
        self._initialized = True
        print(f"[RetinaFace-ONNX] 模型已加载: {os.path.basename(self.model_path)}")
        print(f"[RetinaFace-ONNX] 执行提供器: {self.session.get_providers()}")

    def detect(self, img):
        """检测图像中的人脸"""
        if not self._initialized:
            self.init()

        h, w = img.shape[:2]
        img_input = preprocess_retinaface(img, self.input_size)

        outputs = self.session.run(None, {self.input_name: img_input})

        faces = parse_retinaface_output(
            outputs, h, w,
            detection_threshold=DETECTION_THRESHOLD,
            nms_threshold=NMS_THRESHOLD,
        )
        return faces

    def release(self):
        if self.session is not None:
            del self.session
            self.session = None
            self._initialized = False
            print("[RetinaFace-ONNX] 资源已释放")

    def __enter__(self):
        self.init()
        return self

    def __exit__(self, *args):
        self.release()

    def __del__(self):
        self.release()
