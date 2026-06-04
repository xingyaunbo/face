"""
Face recognition main controller
Integrates detection, alignment, feature extraction and database query

Auto backend detection:
  - RK3576 board  -> RKNN backend (NPU)
  - PC with ONNX  -> ONNX Runtime backend
  - PC no models  -> InsightFace backend (auto-download)

Usage:
    recognizer = FaceRecognizer()
    recognizer.init()
    name, similarity = recognizer.recognize(frame)
    recognizer.release()
"""

import os
import time
import numpy as np

from src.backend import get_backend, ONNX_MODEL_DIR
from src.database import FaceDatabase
from src.config import RECOGNITION_THRESHOLD


def _onnx_models_exist():
    """Check if ONNX model files are present"""
    required = [
        os.path.join(ONNX_MODEL_DIR, "retinaface_mobilenet0.25.onnx"),
        os.path.join(ONNX_MODEL_DIR, "pfld.onnx"),
        os.path.join(ONNX_MODEL_DIR, "arcface_mobilefacenet.onnx"),
    ]
    return all(os.path.exists(p) for p in required)


def _can_import_insightface():
    try:
        import insightface
        return True
    except ImportError:
        return False


class FaceRecognizer:
    """
    Face recognition system main controller

    Pipeline: Frame -> RetinaFace detection -> PFLD landmarks -> Align
              -> ArcFace feature extraction -> DB query -> Result
    """

    def __init__(self, backend=None):
        self._backend = backend or get_backend()

        if self._backend == "rknn":
            from src.detector import RetinaFaceDetector as Detector
            from src.alignment import FaceAligner as Aligner
            from src.extractor import ArcFaceExtractor as Extractor
        elif _onnx_models_exist():
            self._backend = "onnx"
            from src.onnx_detector import ONNXRetinaFaceDetector as Detector
            from src.onnx_alignment import ONNXFaceAligner as Aligner
            from src.onnx_extractor import ONNXArcFaceExtractor as Extractor
        elif _can_import_insightface():
            self._backend = "insightface"
            from src.insightface_backend import (
                InsightFaceDetector as Detector,
                InsightFaceAligner as Aligner,
                InsightFaceExtractor as Extractor,
            )
        else:
            raise ImportError(
                "No usable backend found!\n"
                "Options:\n"
                "  1. pip install insightface onnx (auto-downloads models)\n"
                "  2. Place ONNX models in models/ONNX/\n"
            )

        self.detector = Detector()
        self.aligner = Aligner()
        self.extractor = Extractor()

        self.spoofing = None
        self.database = FaceDatabase()

        self.stats = {
            "total_frames": 0,
            "total_detections": 0,
            "total_recognitions": 0,
            "avg_detect_time": 0.0,
            "avg_align_time": 0.0,
            "avg_extract_time": 0.0,
            "avg_total_time": 0.0,
        }

    def init(self):
        print("=" * 60)
        print("   RK3576 Face Recognition - {} Backend".format(self._backend.upper()))
        print("   RetinaFace + PFLD + ArcFace")
        print("=" * 60)

        self.detector.init()
        self.aligner.init()
        self.extractor.init()

        print("[System] Backend: {}".format(self._backend))
        print("[System] Database: {} users".format(len(self.database)))
        print("[System] Threshold: {}".format(RECOGNITION_THRESHOLD))
        desc = { "rknn": "NPU Mode", "onnx": "CPU Simulation", "insightface": "InsightFace Auto-Download" }
        print("[System] Ready! ({})".format(desc.get(self._backend, "")))
        print("=" * 60)

    def detect(self, img):
        t0 = time.perf_counter()
        faces = self.detector.detect(img)
        dt = (time.perf_counter() - t0) * 1000

        self.stats["total_frames"] += 1
        self.stats["total_detections"] += len(faces)
        n = self.stats["total_frames"]
        self.stats["avg_detect_time"] = (
            (self.stats["avg_detect_time"] * (n - 1) + dt) / n
        )
        return faces

    def extract_feature(self, img, bbox, landmarks=None):
        t0 = time.perf_counter()
        aligned = self.aligner.align(img, bbox, landmarks)
        dt_align = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        feature = self.extractor.extract(aligned)
        dt_extract = (time.perf_counter() - t0) * 1000

        n = self.stats["total_frames"] or 1
        self.stats["avg_align_time"] = (
            (self.stats["avg_align_time"] * (n - 1) + dt_align) / n
        )
        self.stats["avg_extract_time"] = (
            (self.stats["avg_extract_time"] * (n - 1) + dt_extract) / n
        )
        return feature, aligned

    def recognize(self, img):
        t_total_start = time.perf_counter()
        faces = self.detect(img)

        if len(faces) == 0:
            return "No Face", 0.0, None, None

        best_face = max(faces, key=lambda f: f["confidence"])
        bbox = best_face["bbox"]
        landmarks = best_face.get("landmarks")

        feature, aligned = self.extract_feature(img, bbox, landmarks)

        self.stats["total_recognitions"] += 1
        matches = self.database.query(feature, threshold=RECOGNITION_THRESHOLD)

        t_total = (time.perf_counter() - t_total_start) * 1000
        n = self.stats["total_frames"] or 1
        self.stats["avg_total_time"] = (
            (self.stats["avg_total_time"] * (n - 1) + t_total) / n
        )

        if matches:
            name, uid, similarity = matches[0]
            return name, similarity, bbox, aligned
        else:
            return "Unknown", 0.0, bbox, aligned

    def recognize_all(self, img):
        faces = self.detect(img)
        results = []
        for face in faces:
            bbox = face["bbox"]
            landmarks = face.get("landmarks")
            feature, aligned = self.extract_feature(img, bbox, landmarks)
            matches = self.database.query(feature, threshold=RECOGNITION_THRESHOLD)
            if matches:
                name, uid, similarity = matches[0]
            else:
                name, similarity = "Unknown", 0.0
            results.append({
                "name": name, "similarity": similarity,
                "bbox": bbox, "aligned_face": aligned,
            })
        return results

    def register_face(self, name, img, bbox=None):
        if bbox is None:
            faces = self.detect(img)
            if len(faces) == 0:
                raise RuntimeError("No face detected in image")
            bbox = faces[0]["bbox"]
            landmarks = faces[0].get("landmarks")
        else:
            landmarks = None

        feature, aligned = self.extract_feature(img, bbox, landmarks)
        user_id = self.database.register(name, feature)
        self.database.save()
        return user_id

    def print_stats(self):
        print("\n" + "=" * 50)
        print("   Stats ({} backend)".format(self._backend.upper()))
        print("=" * 50)
        print("   Total frames:     {}".format(self.stats['total_frames']))
        print("   Total detections: {}".format(self.stats['total_detections']))
        print("   Total recognitions: {}".format(self.stats['total_recognitions']))
        print("   Avg detect:       {:.1f}ms".format(self.stats['avg_detect_time']))
        print("   Avg align:        {:.1f}ms".format(self.stats['avg_align_time']))
        print("   Avg extract:      {:.1f}ms".format(self.stats['avg_extract_time']))
        print("   Avg total:        {:.1f}ms".format(self.stats['avg_total_time']))
        print("   DB users:         {}".format(len(self.database)))
        print("=" * 50)

    def release(self):
        self.detector.release()
        self.aligner.release()
        self.extractor.release()
        print("[System] All resources released ({})".format(self._backend))
