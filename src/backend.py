"""
Backend abstraction layer
Auto-detects NPU (RKNNLite) or CPU (ONNX Runtime) backend

Detection logic:
  1. Try import rknnlite -> NPU hardware available, use RKNN backend
  2. Import fails -> fallback to ONNX Runtime CPU backend

Usage:
  from src.backend import get_backend
  backend = get_backend()
  # backend = "rknn"  or  "onnx"
"""

import os
import sys
import platform


def _can_import_rknn():
    try:
        import rknnlite.api
        return True
    except (ImportError, OSError):
        return False


def _can_import_onnxruntime():
    try:
        import onnxruntime
        return True
    except ImportError:
        return False


def detect_backend():
    """
    Auto-detect best available backend

    Returns:
        str: "rknn" | "onnx"
    """
    if _can_import_rknn():
        return "rknn"
    elif _can_import_onnxruntime():
        return "onnx"
    else:
        raise ImportError(
            "No inference backend available! Install one of:\n"
            "  - RK3576 board: pip install rknn_toolkit_lite2-*.whl\n"
            "  - CPU/VM:        pip install onnxruntime\n"
        )


def get_backend():
    """Get backend type (auto-detect, cached result)"""
    return detect_backend()


def get_backend_info():
    """Get detailed backend info"""
    backend = detect_backend()
    info = {
        "backend": backend,
        "platform": platform.platform(),
        "python": sys.version,
    }

    if backend == "rknn":
        import rknnlite
        info["rknn_version"] = getattr(rknnlite, '__version__', 'unknown')
        info["description"] = "RK3576 NPU Mode (RetinaFace + PFLD + ArcFace)"
    else:
        import onnxruntime
        info["onnxruntime_version"] = onnxruntime.__version__
        providers = onnxruntime.get_available_providers()
        info["providers"] = providers
        info["description"] = "CPU Simulation Mode (ONNX Runtime)"
        if 'CUDAExecutionProvider' in providers:
            info["description"] = "GPU Accelerated Mode (ONNX Runtime + CUDA)"

    return info


# ============================================================
# Model path management
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RKNN_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "RK3576")
ONNX_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "ONNX")

MODEL_FILES = {
    "retinaface": {
        "rknn": os.path.join(RKNN_MODEL_DIR, "RetinaFace_mobile320.rknn"),
        "onnx": os.path.join(ONNX_MODEL_DIR, "retinaface_mobilenet0.25.onnx"),
    },
    "pfld": {
        "rknn": os.path.join(RKNN_MODEL_DIR, "pfld.rknn"),
        "onnx": os.path.join(ONNX_MODEL_DIR, "pfld.onnx"),
    },
    "arcface": {
        "rknn": os.path.join(RKNN_MODEL_DIR, "arcface_mobilefacenet.rknn"),
        "onnx": os.path.join(ONNX_MODEL_DIR, "arcface_mobilefacenet.onnx"),
    },
}


def get_model_path(model_name):
    """Get model path based on current backend

    Args:
        model_name: "retinaface" | "pfld" | "arcface"

    Returns:
        str: model file path
    """
    backend = detect_backend()
    return MODEL_FILES[model_name][backend]
