"""
PFLD 关键点检测 + 人脸对齐
基于 RKNNLite 在 NPU 上运行
"""

import cv2
import numpy as np
from rknnlite.api import RKNNLite

from utils.preprocess import preprocess_face
from src.config import (
    PFLD_MODEL,
    FACE_INPUT_SIZE,
    REFERENCE_LANDMARKS_112,
    LANDMARK_CORE,
)


class FaceAligner:
    """
    人脸关键点检测与对齐

    流程：
    1. 对裁切的人脸区域检测5个关键点（左眼、右眼、鼻尖、左嘴角、右嘴角）
    2. 基于关键点做仿射变换，将人脸"转正"
    3. 输出对齐后的 112×112 标准人脸

    使用方式：
        aligner = FaceAligner()
        aligned_face = aligner.align(img, face_bbox)
    """

    def __init__(self, model_path=None, core_mask=None):
        """
        Args:
            model_path: PFLD 模型文件路径
            core_mask: NPU 核心分配
        """
        self.model_path = model_path or PFLD_MODEL
        self.core_mask = core_mask if core_mask is not None else LANDMARK_CORE
        self.target_size = FACE_INPUT_SIZE
        self.ref_landmarks = np.array(REFERENCE_LANDMARKS_112, dtype=np.float32)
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
                f"加载 PFLD 模型失败: {self.model_path}\n"
                f"错误码: {ret}"
            )

        ret = self.rknn.init_runtime(core_mask=self.core_mask)
        if ret != 0:
            raise RuntimeError(f"初始化 PFLD NPU 运行时失败，错误码: {ret}")

        self._initialized = True
        print(f"[PFLD] 模型已加载，NPU核心: {self.core_mask}")

    def detect_landmarks(self, face_img):
        """
        检测单张人脸图像的5个关键点

        Args:
            face_img: 人脸区域 BGR 图像

        Returns:
            np.ndarray: (5, 2) 关键点坐标
        """
        if not self._initialized:
            self.init()

        img_input = preprocess_face(face_img, self.target_size)
        outputs = self.rknn.inference(inputs=[img_input])

        # PFLD 输出：通常是 1×10 的向量（5个点×2坐标）
        landmarks = outputs[0].flatten()

        h, w = face_img.shape[:2]
        landmarks = landmarks.reshape(5, 2)
        # 将归一化坐标（0~1）还原为实际坐标
        landmarks[:, 0] *= w
        landmarks[:, 1] *= h

        return landmarks

    def align(self, img, bbox, landmarks=None):
        """
        人脸对齐：将人脸变换到标准姿态

        Args:
            img: 完整图像
            bbox: 人脸框 [x1, y1, x2, y2]
            landmarks: 可选，5个关键点 (5,2)。如果不提供则自动检测

        Returns:
            aligned_face: 对齐后的 112×112 BGR 图像
        """
        if landmarks is None:
            x1, y1, x2, y2 = map(int, bbox)
            # 扩展裁切区域
            pad_x = int((x2 - x1) * 0.1)
            pad_y = int((y2 - y1) * 0.1)
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(img.shape[1], x2 + pad_x)
            y2 = min(img.shape[0], y2 + pad_y)

            face_img = img[y1:y2, x1:x2]
            landmarks = self.detect_landmarks(face_img)

            # 将关键点坐标还原到原图坐标系
            landmarks[:, 0] += x1
            landmarks[:, 1] += y1
        else:
            landmarks = np.array(landmarks, dtype=np.float32)

        # ---- 仿射变换对齐 ----
        # 使用两眼和鼻尖三个关键点计算相似变换矩阵
        src_pts = np.array([
            landmarks[0],  # 左眼
            landmarks[1],  # 右眼
            landmarks[2],  # 鼻尖
        ], dtype=np.float32)

        dst_pts = np.array([
            self.ref_landmarks[0],  # 目标左眼位置
            self.ref_landmarks[1],  # 目标右眼位置
            self.ref_landmarks[2],  # 目标鼻尖位置
        ], dtype=np.float32)

        # 估算相似变换矩阵（2×3）
        M = self._estimate_similarity_transform(src_pts, dst_pts)

        # 执行仿射变换
        aligned_face = cv2.warpAffine(
            img, M,
            (self.target_size[0], self.target_size[1]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return aligned_face

    @staticmethod
    def _estimate_similarity_transform(src, dst):
        """
        使用最小二乘法估算相似变换矩阵（旋转+缩放+平移）

        Args:
            src: 源点集 (3, 2)
            dst: 目标点集 (3, 2)

        Returns:
            M: 2×3 仿射变换矩阵
        """
        # 中心化
        src_mean = src.mean(axis=0)
        dst_mean = dst.mean(axis=0)
        src_centered = src - src_mean
        dst_centered = dst - dst_mean

        # 计算缩放因子
        src_var = np.sum(src_centered ** 2) / src.shape[0]
        dst_var = np.sum(dst_centered ** 2) / src.shape[0]
        scale = np.sqrt(dst_var / src_var) if src_var > 0 else 1.0

        # 计算旋转角度（基于协方差矩阵）
        cov = np.dot(src_centered.T, dst_centered) / src.shape[0]
        U, _, Vt = np.linalg.svd(cov)
        R = np.dot(U, Vt)

        # 确保是旋转矩阵（det=1）
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = np.dot(U, Vt)

        R *= scale

        # 计算平移
        t = dst_mean - np.dot(src_mean, R.T)

        M = np.hstack([R.T, t.reshape(2, 1)])
        return M

    def release(self):
        """释放 NPU 资源"""
        if self.rknn is not None:
            self.rknn.release()
            self._initialized = False
            print("[PFLD] 资源已释放")

    def __enter__(self):
        self.init()
        return self

    def __exit__(self, *args):
        self.release()

    def __del__(self):
        self.release()
