"""
活体检测模块（可选）
基于 RKNNLite 运行 FaceAntiSpoofing 模型
用于区分真实人脸和照片/视频攻击
"""

import numpy as np
from rknnlite.api import RKNNLite

from utils.preprocess import preprocess_antispoofing
from src.config import (
    ANTISPOOFING_MODEL,
    ANTISPOOFING_INPUT_SIZE,
    LIVENESS_THRESHOLD,
    SPOOFING_CORE,
)


class AntiSpoofing:
    """
    活体检测器

    输入：256×256 人脸图像
    输出：活体分数（0=攻击, 1=真实）

    使用方式：
        spoof = AntiSpoofing()
        score = spoof.check(aligned_face)
        is_live = score > 0.5
    """

    def __init__(self, model_path=None, core_mask=None):
        """
        Args:
            model_path: AntiSpoofing RKNN 模型路径
            core_mask: NPU 核心分配
        """
        self.model_path = model_path or ANTISPOOFING_MODEL
        self.core_mask = core_mask if core_mask is not None else SPOOFING_CORE
        self.target_size = ANTISPOOFING_INPUT_SIZE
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
                f"加载 AntiSpoofing 模型失败: {self.model_path}\n"
                f"错误码: {ret}"
            )

        ret = self.rknn.init_runtime(core_mask=self.core_mask)
        if ret != 0:
            raise RuntimeError(f"初始化 AntiSpoofing NPU 运行时失败，错误码: {ret}")

        self._initialized = True
        print(f"[AntiSpoofing] 模型已加载，NPU核心: {self.core_mask}")

    def check(self, face_img):
        """
        检测人脸是否为活体

        Args:
            face_img: 人脸区域 BGR 图像

        Returns:
            float: 活体分数 [0, 1]，>0.5 认为是真实人脸
        """
        if not self._initialized:
            self.init()

        img_input = preprocess_antispoofing(face_img, self.target_size)
        outputs = self.rknn.inference(inputs=[img_input])

        # 输出通常是 (1,) 标量
        score = float(outputs[0].flatten()[0])
        # 转换为 [0, 1] 概率
        score = 1.0 / (1.0 + np.exp(-score))  # sigmoid
        return score

    def release(self):
        """释放 NPU 资源"""
        if self.rknn is not None:
            self.rknn.release()
            self._initialized = False
            print("[AntiSpoofing] 资源已释放")

    def __enter__(self):
        self.init()
        return self

    def __exit__(self, *args):
        self.release()

    def __del__(self):
        self.release()
