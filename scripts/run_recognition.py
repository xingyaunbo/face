#!/usr/bin/env python3
"""
实时人脸识别运行脚本
从摄像头读取视频流，实时检测和识别人脸
"""

import os
import sys
import time
import signal
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recognizer import FaceRecognizer
from src.camera import CameraCapture
from src.config import (
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT,
    BOX_COLOR_KNOWN,
    BOX_COLOR_UNKNOWN,
    TEXT_COLOR,
    FONT_SCALE,
    FONT_THICKNESS,
)

# 全局标志
_running = True


def signal_handler(sig, frame):
    global _running
    _running = False
    print("\n[System] 收到退出信号，正在安全退出...")


def draw_results(frame, results):
    """
    在图像上绘制识别结果

    Args:
        frame: BGR 原始图像
        results: 识别结果列表
    """
    for r in results:
        bbox = r["bbox"]
        name = r.get("name", "未知人员")
        similarity = r.get("similarity", 0.0)

        x1, y1, x2, y2 = map(int, bbox)

        # 选择颜色
        color = BOX_COLOR_UNKNOWN if name == "未知人员" else BOX_COLOR_KNOWN

        # 画人脸框
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # 准备标签文字
        label = f"{name} ({similarity:.2f})"
        if similarity > 0:
            label += " ✓" if name != "未知人员" else " ✗"

        # 计算文字位置
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                       FONT_SCALE, FONT_THICKNESS)
        # 标签背景
        cv2.rectangle(frame,
                       (x1, y1 - th - 10),
                       (x1 + tw + 10, y1),
                       color, -1)
        # 标签文字
        cv2.putText(frame, label,
                     (x1 + 5, y1 - 5),
                     cv2.FONT_HERSHEY_SIMPLEX,
                     FONT_SCALE, TEXT_COLOR, FONT_THICKNESS)


def main():
    global _running

    # 注册信号处理
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    print("=" * 60)
    print("   RK3576 实时人脸识别系统")
    print("   RetinaFace + PFLD + ArcFace")
    print("   Linux Edition")
    print("=" * 60)

    # ---- 初始化 ----
    recognizer = FaceRecognizer()
    recognizer.init()

    camera = CameraCapture()
    camera.start()

    print("\n[System] 开始识别，按 Ctrl+C 退出...\n")

    frame_count = 0
    fps_start = time.perf_counter()
    current_fps = 0.0

    # ---- 主循环 ----
    try:
        while _running:
            frame = camera.read()
            if frame is None:
                time.sleep(0.001)
                continue

            frame_count += 1

            # 识别所有已注册人脸
            results = recognizer.recognize_all(frame)

            # 绘制结果
            if results:
                draw_results(frame, results)

            # 计算并显示 FPS
            if frame_count % 30 == 0:
                now = time.perf_counter()
                current_fps = 30 / (now - fps_start)
                fps_start = now

            cv2.putText(frame, f"FPS: {current_fps:.1f}",
                         (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                         0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"DB: {len(recognizer.database)}人",
                         (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                         0.6, (255, 255, 0), 2)

            # 缩放显示尺寸
            h, w = frame.shape[:2]
            if w > DISPLAY_WIDTH or h > DISPLAY_HEIGHT:
                scale = min(DISPLAY_WIDTH / w, DISPLAY_HEIGHT / h)
                new_w, new_h = int(w * scale), int(h * scale)
                display_frame = cv2.resize(frame, (new_w, new_h))
            else:
                display_frame = frame

            # 显示
            cv2.imshow("RK3576 Face Recognition", display_frame)

            # 按键处理
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # q 或 ESC 退出
                break
            elif key == ord('r'):
                # R 键：显示运行统计
                recognizer.print_stats()
            elif key == ord('s'):
                # S 键：截图
                ts = time.strftime("%Y%m%d_%H%M%S")
                filename = f"snapshot_{ts}.jpg"
                cv2.imwrite(filename, frame)
                print(f"[System] 截图已保存: {filename}")

    except KeyboardInterrupt:
        pass
    finally:
        print("\n[System] 正在关闭...")
        recognizer.print_stats()
        camera.stop()
        recognizer.release()
        cv2.destroyAllWindows()
        print("[System] 已安全退出")


if __name__ == "__main__":
    main()
