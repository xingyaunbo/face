"""
摄像头采集模块（Linux）
使用 OpenCV + V4L2 采集实时视频流
"""

import cv2
import threading
import time
import numpy as np

from src.config import (
    CAMERA_DEVICE,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS,
)


class CameraCapture:
    """
    摄像头采集类

    使用独立线程采集，避免因主线程处理阻塞导致帧丢失。

    使用方式：
        cam = CameraCapture()
        cam.start()
        frame = cam.read()  # 读取最新帧
        cam.stop()
    """

    def __init__(self, device=None, width=None, height=None, fps=None):
        """
        Args:
            device: 摄像头设备号（Linux: 0=/dev/video0）
            width: 采集宽度
            height: 采集高度
            fps: 目标帧率
        """
        self.device = device if device is not None else CAMERA_DEVICE
        self.width = width or CAMERA_WIDTH
        self.height = height or CAMERA_HEIGHT
        self.fps = fps or CAMERA_FPS

        self._cap = None
        self._lock = threading.Lock()
        self._frame = None
        self._running = False
        self._thread = None

    def start(self):
        """启动摄像头采集线程"""
        if self._running:
            return

        # 打开摄像头
        self._cap = cv2.VideoCapture(self.device)

        # 设置参数
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开摄像头: /dev/video{self.device}")

        # 读取实际参数
        actual_width = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
        print(f"[Camera] 已打开 /dev/video{self.device}: "
              f"{actual_width}x{actual_height} @ {actual_fps}fps")

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self):
        """采集线程主循环"""
        while self._running:
            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.001)  # 避免忙等

    def read(self):
        """
        读取最新一帧

        Returns:
            np.ndarray or None: BGR 格式图像
        """
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def is_running(self):
        """检查摄像头是否正在采集"""
        return self._running and self._cap is not None and self._cap.isOpened()

    def stop(self):
        """停止采集并释放资源"""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        print("[Camera] 已关闭")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    def __del__(self):
        self.stop()
