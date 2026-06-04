"""
InsightFace backend - optimized for CPU
Uses buffalo_sc (MobileNet) instead of buffalo_l (ResNet50)
Limits ONNX threads to prevent CPU saturation
"""

import os
import numpy as np
import onnxruntime as ort

# Limit ONNX threads BEFORE importing insightface
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["ORT_DISABLE_ALL"] = "0"

import insightface
from insightface.app import FaceAnalysis


class InsightFaceBackend:
    """
    Optimized CPU backend using insightface buffalo_sc (lightweight MobileNet).
    Models auto-downloaded to ~/.insightface/models/buffalo_sc/
    """

    def __init__(self):
        self.app = None
        self._initialized = False
        self._last_results = None

    def init(self):
        if self._initialized:
            return

        print("[InsightFace] Loading light models (buffalo_sc - MobileNet, CPU optimized)...")

        # Force CPU with limited threads
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.app = FaceAnalysis(
            name='buffalo_sc',  # Lightweight: detection + MobileNet recognition
            providers=['CPUExecutionProvider'],
            allowed_modules=['detection', 'recognition'],  # Only what we need - skip landmarks, gender, age
            session_options=sess_options,
        )
        self.app.prepare(ctx_id=-1, det_size=(320, 320))

        self._initialized = True
        print("[InsightFace] Models loaded (buffalo_sc: detection + recognition only)")

    def detect(self, img):
        if not self._initialized:
            self.init()

        faces = self.app.get(img)
        results = []
        for face in faces:
            bbox = face.bbox.astype(float).tolist()
            confidence = float(face.det_score)
            landmarks = face.kps.astype(float).tolist() if face.kps is not None else None
            feature = face.normed_embedding
            if feature is not None:
                feature = feature.astype(np.float32)

            results.append({
                'bbox': bbox,
                'confidence': confidence,
                'landmarks': landmarks,
                'feature': feature,
            })
        self._last_results = results
        return results

    def extract_feature(self, img, bbox, landmarks=None):
        if self._last_results is None:
            return np.zeros(512, dtype=np.float32), np.zeros((112, 112, 3), dtype=np.uint8)

        x1, y1, x2, y2 = bbox
        best_iou, best_idx = 0, -1
        for i, r in enumerate(self._last_results):
            bx1, by1, bx2, by2 = r['bbox']
            ix1 = max(x1, bx1); iy1 = max(y1, by1)
            ix2 = min(x2, bx2); iy2 = min(y2, by2)
            iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
            inter = iw * ih
            area1 = (x2 - x1) * (y2 - y1)
            area2 = (bx2 - bx1) * (by2 - by1)
            union = area1 + area2 - inter
            iou = inter / union if union > 0 else 0
            if iou > best_iou:
                best_iou = iou
                best_idx = i

        if best_idx >= 0 and self._last_results[best_idx].get('feature') is not None:
            feature = self._last_results[best_idx]['feature']
        else:
            feature = np.zeros(512, dtype=np.float32)

        import cv2
        x1, y1, x2, y2 = map(int, bbox)
        pad = int((x2 - x1) * 0.1)
        x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
        y2 = min(img.shape[0], y2 + pad); x2 = min(img.shape[1], x2 + pad)
        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            aligned = cv2.resize(crop, (112, 112))
        else:
            aligned = np.zeros((112, 112, 3), dtype=np.uint8)
        return feature, aligned

    def align(self, img, bbox, landmarks=None):
        import cv2
        x1, y1, x2, y2 = map(int, bbox)
        pad = int((x2 - x1) * 0.1)
        x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
        y2 = min(img.shape[0], y2 + pad); x2 = min(img.shape[1], x2 + pad)
        face_crop = img[y1:y2, x1:x2]
        if face_crop.size == 0:
            return np.zeros((112, 112, 3), dtype=np.uint8)
        return cv2.resize(face_crop, (112, 112))

    def release(self):
        if self.app is not None:
            del self.app
            self.app = None
            self._initialized = False


_shared_backend = None

def _get_shared_backend():
    global _shared_backend
    if _shared_backend is None:
        _shared_backend = InsightFaceBackend()
        _shared_backend.init()
    return _shared_backend


class InsightFaceDetector:
    def __init__(self, model_path=None):
        self.backend = None
    def init(self):
        self.backend = _get_shared_backend()
    def detect(self, img):
        faces = self.backend.detect(img)
        return [{'bbox': f['bbox'], 'confidence': f['confidence'],
                 'landmarks': f['landmarks'], 'feature': f.get('feature')} for f in faces]
    def release(self): pass


class InsightFaceAligner:
    def __init__(self, model_path=None):
        self.backend = None
    def init(self):
        self.backend = _get_shared_backend()
    def align(self, img, bbox, landmarks=None):
        return self.backend.align(img, bbox, landmarks)
    def release(self): pass


class InsightFaceExtractor:
    def __init__(self, model_path=None):
        self.backend = None
    def init(self):
        self.backend = _get_shared_backend()
    def extract(self, aligned_face):
        if self.backend._last_results:
            for r in self.backend._last_results:
                if r.get('feature') is not None:
                    return r['feature']
        return np.zeros(512, dtype=np.float32)
    @staticmethod
    def cosine_similarity(feat1, feat2):
        return float(np.dot(feat1, feat2))
    def release(self): pass
