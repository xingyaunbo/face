"""
ArcFace 人脸特征提取器
基于 MobileFaceNet backbone，输出512维归一化特征向量
"""

import numpy as np
from rknnlite.api import RKNNLite

from utils.preprocess import preprocess_face
from src.config import (
    ARCFACE_MODEL,
    FACE_INPUT_SIZE,
    EXTRACTOR_CORE,
)


class ArcFaceExtractor:
    """
    ArcFace 特征提取器

    输入：112×112 对齐后的人脸图像
    输出：512维 L2归一化特征向量

    使用方式：
        extractor = ArcFaceExtractor()
        feature = extractor.extract(aligned_face)
        # feature: np.ndarray shape=(512,) 归一化
    """

    def __init__(self, model_path=None, core_mask=None):
        """
        Args:
            model_path: ArcFace RKNN 模型路径
            core_mask: NPU 核心分配
        """
        self.model_path = model_path or ARCFACE_MODEL
        self.core_mask = core_mask if core_mask is not None else EXTRACTOR_CORE
        self.target_size = FACE_INPUT_SIZE
        self.rknn = None
        self._initialized = False

    def init(self):
        """加载模型并初始化 NPU"""
        if self._initialized:
            return

        self.rknn = RKNNLite()
        ret = self.rknn.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError(
                f"加载 ArcFace 模型失败: {self.model_path}\n"
                f"错误码: {ret}"
            )

        ret = self.rknn.init_runtime(core_mask=self.core_mask)
        if ret != 0:
            raise RuntimeError(f"初始化 ArcFace NPU 运行时失败，错误码: {ret}")

        self._initialized = True
        print(f"[ArcFace] 模型已加载，NPU核心: {self.core_mask}")

    def extract(self, aligned_face):
        """
        提取人脸特征向量

        Args:
            aligned_face: 对齐后的 112×112 BGR 人脸图像

        Returns:
            np.ndarray: 512维 L2归一化特征向量
        """
        if not self._initialized:
            self.init()

        # 预处理
        img_input = preprocess_face(aligned_face, self.target_size)

        # NPU 推理
        outputs = self.rknn.inference(inputs=[img_input])
        feature = outputs[0].flatten()

        # L2 归一化
        norm = np.linalg.norm(feature)
        if norm > 0:
            feature = feature / norm

        return feature

    @staticmethod
    def cosine_similarity(feat1, feat2):
        """
        计算两个特征向量之间的余弦相似度

        Args:
            feat1: 512维特征向量
            feat2: 512维特征向量

        Returns:
            float: 余弦相似度 [-1, 1]，越大越相似
        """
        # 特征已经是归一化的，直接点积即可
        return float(np.dot(feat1, feat2))

    def release(self):
        """释放 NPU 资源"""
        if self.rknn is not None:
            self.rknn.release()
            self._initialized = False
            print("[ArcFace] 资源已释放")

    def __enter__(self):
        self.init()
        return self

    def __exit__(self, *args):
        self.release()

    def __del__(self):
        self.release()
