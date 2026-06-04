"""
ONNX Runtime 版 PFLD 关键点检测 + 人脸对齐
使用 ONNX 模型在 CPU/GPU 上运行
"""

import os
import cv2
import numpy as np
import onnxruntime as ort

from utils.preprocess import preprocess_face
from src.config import (
    FACE_INPUT_SIZE,
    REFERENCE_LANDMARKS_112,
)


class ONNXFaceAligner:
    """ONNX 版人脸关键点检测与对齐"""

    def __init__(self, model_path=None):
        self.model_path = model_path
        self.target_size = FACE_INPUT_SIZE
        self.ref_landmarks = np.array(REFERENCE_LANDMARKS_112, dtype=np.float32)
        self.session = None
        self._initialized = False

    def init(self):
        if self._initialized:
            return

        if self.model_path is None:
            from src.backend import get_model_path
            self.model_path = get_model_path("pfld")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"PFLD ONNX 模型不存在: {self.model_path}\n"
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
        print(f"[PFLD-ONNX] 模型已加载: {os.path.basename(self.model_path)}")

    def detect_landmarks(self, face_img):
        """检测5个关键点"""
        if not self._initialized:
            self.init()

        img_input = preprocess_face(face_img, self.target_size)
        outputs = self.session.run(None, {self.input_name: img_input})

        landmarks = outputs[0].flatten()
        h, w = face_img.shape[:2]
        landmarks = landmarks.reshape(5, 2)
        landmarks[:, 0] *= w
        landmarks[:, 1] *= h
        return landmarks

    def align(self, img, bbox, landmarks=None):
        """人脸对齐"""
        if landmarks is None:
            x1, y1, x2, y2 = map(int, bbox)
            pad_x = int((x2 - x1) * 0.1)
            pad_y = int((y2 - y1) * 0.1)
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(img.shape[1], x2 + pad_x)
            y2 = min(img.shape[0], y2 + pad_y)

            face_img = img[y1:y2, x1:x2]
            landmarks = self.detect_landmarks(face_img)
            landmarks[:, 0] += x1
            landmarks[:, 1] += y1
        else:
            landmarks = np.array(landmarks, dtype=np.float32)

        src_pts = np.array([
            landmarks[0], landmarks[1], landmarks[2],
        ], dtype=np.float32)

        dst_pts = np.array([
            self.ref_landmarks[0], self.ref_landmarks[1], self.ref_landmarks[2],
        ], dtype=np.float32)

        M = self._estimate_similarity_transform(src_pts, dst_pts)
        aligned_face = cv2.warpAffine(
            img, M, (self.target_size[0], self.target_size[1]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return aligned_face

    @staticmethod
    def _estimate_similarity_transform(src, dst):
        src_mean = src.mean(axis=0)
        dst_mean = dst.mean(axis=0)
        src_c = src - src_mean
        dst_c = dst - dst_mean
        src_var = np.sum(src_c ** 2) / src.shape[0]
        dst_var = np.sum(dst_c ** 2) / src.shape[0]
        scale = np.sqrt(dst_var / src_var) if src_var > 0 else 1.0
        cov = np.dot(src_c.T, dst_c) / src.shape[0]
        U, _, Vt = np.linalg.svd(cov)
        R = np.dot(U, Vt)
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = np.dot(U, Vt)
        R *= scale
        t = dst_mean - np.dot(src_mean, R.T)
        return np.hstack([R.T, t.reshape(2, 1)])

    def release(self):
        if self.session is not None:
            del self.session
            self.session = None
            self._initialized = False
            print("[PFLD-ONNX] 资源已释放")

    def __enter__(self):
        self.init()
        return self

    def __exit__(self, *args):
        self.release()

    def __del__(self):
        self.release()
