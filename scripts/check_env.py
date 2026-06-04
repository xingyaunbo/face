#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Environment check script
Checks all dependencies and model files
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check_module(name, import_name=None):
    try:
        mod = __import__(import_name or name)
        version = getattr(mod, '__version__', 'OK')
        return True, str(version)
    except ImportError as e:
        return False, str(e)


def check_file(path, desc):
    if os.path.exists(path):
        size_kb = os.path.getsize(path) / 1024
        return True, "Found ({:.0f} KB)".format(size_kb)
    return False, "Missing: {}".format(desc)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    print("=" * 60)
    print("   RK3576 Face Recognition - Environment Check")
    print("=" * 60)
    print()

    # ---- 1. Python ----
    print("[System]")
    py_ver = "{}.{}.{}".format(sys.version_info.major, sys.version_info.minor, sys.version_info.micro)
    py_ok = (3, 8) <= sys.version_info[:2] <= (3, 12)
    status = "[OK]" if py_ok else "[FAIL]"
    print("  {} Python: {}".format(status, py_ver))
    if not py_ok:
        print("     [WARN] Python 3.9~3.12 recommended")
    print("    OS: {}".format(sys.platform))

    # ---- 2. Core deps ----
    print("\n[Core Packages]")
    deps = [
        ("numpy", "numpy", "NumPy"),
        ("opencv-python", "cv2", "OpenCV"),
        ("onnxruntime", "onnxruntime", "ONNX Runtime"),
        ("PyQt5", "PyQt5", "PyQt5 GUI"),
        ("Pillow", "PIL", "Pillow"),
    ]
    all_ok = True
    for pkg_name, import_name, desc in deps:
        ok, info = check_module(import_name)
        status = "[OK]" if ok else "[FAIL]"
        print("  {} {} ({}) - {}".format(status, desc, pkg_name, info))
        if not ok and pkg_name not in ("Pillow", "PyQt5"):
            all_ok = False

    # ---- 3. Backend ----
    print("\n[Inference Backend]")
    from src.backend import get_backend_info
    info = get_backend_info()
    print("   Current backend: {}".format(info['backend'].upper()))
    print("   Description:     {}".format(info['description']))
    if 'providers' in info:
        print("   Providers:       {}".format(info['providers']))

    # ---- 4. Model files ----
    print("\n[Model Files]")
    model_dir = os.path.join(root, "models", "ONNX")
    models = [
        ("retinaface_mobilenet0.25.onnx", "RetinaFace Detection"),
        ("pfld.onnx", "PFLD Landmarks"),
        ("arcface_mobilefacenet.onnx", "ArcFace Feature"),
    ]
    for filename, desc in models:
        path = os.path.join(model_dir, filename)
        ok, info = check_file(path, desc)
        status = "[OK]" if ok else "[MISS]"
        print("  {} {} - {}".format(status, desc, info))

    has_models = all(
        os.path.exists(os.path.join(model_dir, f[0])) for f in models
    )
    if not has_models:
        print()
        print("  [WARN] ONNX model files not found. To get them:")
        print("    1. git clone https://github.com/deepinsight/insightface.git")
        print("    2. Find models in insightface/model_zoo/")
        print("    3. Copy to models/ONNX/")
        print()
        print("    Or use insightface package:")
        print("    pip install insightface onnx")

    # ---- 5. Camera ----
    print("\n[Camera]")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            print("  [OK] Camera available: {:.0f}x{:.0f}".format(w, h))
            cap.release()
        else:
            print("  [FAIL] No camera found (check USB/webcam connection)")
    except Exception as e:
        print("  [FAIL] Camera check failed: {}".format(e))

    # ---- 6. GPU ----
    print("\n[GPU Acceleration]")
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        if 'CUDAExecutionProvider' in providers:
            print("  [OK] CUDA GPU available")
        elif 'DmlExecutionProvider' in providers:
            print("  [OK] DirectML available (Windows GPU)")
        else:
            print("  [INFO] CPU only - full functionality, slower inference")
    except Exception:
        print("  [INFO] CPU only")

    # ---- Summary ----
    print("\n" + "=" * 60)
    if all_ok and has_models:
        print("  [OK] Ready! Start with:")
        print("    venv\\Scripts\\python.exe scripts\\run_gui.py")
    elif all_ok:
        print("  [WARN] Packages installed, but ONNX models missing")
        print("    Get model files first, see instructions above")
    else:
        print("  [FAIL] Missing required packages")
        print("    Run: venv\\Scripts\\python.exe -m pip install numpy opencv-python onnxruntime PyQt5 Pillow")
    print("=" * 60)


if __name__ == "__main__":
    main()
