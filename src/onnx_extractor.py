"""
ONNX Runtime 版 ArcFace 特征提取器
使用 ONNX 模型在 CPU/GPU 上运行
"""

import os
import numpy as np
import onnxruntime as ort

from utils.preprocess import preprocess_face
from src.config import FACE_INPUT_SIZE


class ONNXArcFaceExtractor:
    """ONNX 版 ArcFace 特征提取器"""

    def __init__(self, model_path=None):
        self.model_path = model_path
        self.target_size = FACE_INPUT_SIZE
        self.session = None
        self._initialized = False

    def init(self):
        if self._initialized:
            return

        if self.model_path is None:
            from src.backend import get_model_path
            self.model_path = get_model_path("arcface")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"ArcFace ONNX 模型不存在: {self.model_path}\n"
                f"请下载模型放到 models/ONNX/ 目录"
            )

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        try:
            self.session = ort.InferenceSession(
                self.model_path, sess_options,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
        except Exception:
            self.session = ort.InferenceSession(
                self.model_path, sess_options,
                providers=['CPUExecutionProvider']
            )

        self.input_name = self.session.get_inputs()[0].name
        self._initialized = True
        print(f"[ArcFace-ONNX] 模型已加载: {os.path.basename(self.model_path)}")

    def extract(self, aligned_face):
        """提取512维特征向量"""
        if not self._initialized:
            self.init()

        img_input = preprocess_face(aligned_face, self.target_size)
        outputs = self.session.run(None, {self.input_name: img_input})
        feature = outputs[0].flatten()

        norm = np.linalg.norm(feature)
        if norm > 0:
            feature = feature / norm
        return feature

    @staticmethod
    def cosine_similarity(feat1, feat2):
        return float(np.dot(feat1, feat2))

    def release(self):
        if self.session is not None:
            del self.session
            self.session = None
            self._initialized = False
            print("[ArcFace-ONNX] 资源已释放")

    def __enter__(self):
        self.init()
        return self

    def __exit__(self, *args):
        self.release()

    def __del__(self):
        self.release()
