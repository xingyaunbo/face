"""
RK3576 人脸识别系统配置文件
所有路径、阈值、模型参数集中管理
"""

import os

# ============================================================
# 项目根目录
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# 模型文件路径
# ============================================================
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "RK3576")

RETINAFACE_MODEL = os.path.join(MODEL_DIR, "RetinaFace_mobile320.rknn")
PFLD_MODEL = os.path.join(MODEL_DIR, "pfld.rknn")
ARCFACE_MODEL = os.path.join(MODEL_DIR, "arcface_mobilefacenet.rknn")
ANTISPOOFING_MODEL = os.path.join(MODEL_DIR, "FaceAntiSpoofing.rknn")

# ============================================================
# 数据库路径
# ============================================================
DATABASE_PATH = os.path.join(PROJECT_ROOT, "models", "face_database.pkl")
SQLITE_DB_PATH = os.path.join(PROJECT_ROOT, "models", "door_access.db")

# ============================================================
# 模型输入尺寸
# ============================================================
RETINAFACE_INPUT_SIZE = (320, 320)   # 人脸检测输入
FACE_INPUT_SIZE = (112, 112)          # 关键点检测/特征提取输入
ANTISPOOFING_INPUT_SIZE = (256, 256)  # 活体检测输入

# ============================================================
# 检测与识别阈值
# ============================================================
DETECTION_THRESHOLD = 0.7      # 人脸检测置信度阈值
NMS_THRESHOLD = 0.4            # NMS 阈值
RECOGNITION_THRESHOLD = 0.65   # 人脸识别余弦相似度阈值
LIVENESS_THRESHOLD = 0.5       # 活体检测阈值

# ============================================================
# NPU 核心分配策略
#   RK3576 有 2 个 NPU 核心：
#   - NPU_CORE_0: 负责 RetinaFace 检测（推理最重）
#   - NPU_CORE_1: 负责 PFLD + ArcFace（较轻任务共享）
#   - NPU_CORE_AUTO: 自动分配
# ============================================================
class NPUCore:
    AUTO = -1
    CORE_0 = 0
    CORE_1 = 1
    CORE_2 = 2

DETECTOR_CORE = NPUCore.CORE_0      # RetinaFace 独占核心0
LANDMARK_CORE = NPUCore.CORE_1      # PFLD 使用核心1
EXTRACTOR_CORE = NPUCore.CORE_1     # ArcFace 使用核心1
SPOOFING_CORE = NPUCore.CORE_1      # 活体检测使用核心1

# ============================================================
# 摄像头参数（Linux 下通常为 /dev/video0）
# ============================================================
CAMERA_DEVICE = 0                    # Linux: 0 = /dev/video0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# ============================================================
# 标准人脸关键点参考位置（用于仿射变换对齐）
# 5点: 左眼、右眼、鼻尖、左嘴角、右嘴角
# 目标位置基于 112x112 的标准人脸模板
# ============================================================
REFERENCE_LANDMARKS_112 = [
    [38.2946, 51.6963],    # 左眼
    [73.5318, 51.6963],    # 右眼
    [56.0252, 71.7366],    # 鼻尖
    [41.5493, 92.3655],    # 左嘴角
    [70.7299, 92.3655],    # 右嘴角
]

# ============================================================
# RetinaFace 输出参数
# ============================================================
# RetinaFace_mobile320 典型输出格式：
#   通常输出 3 个尺度的 feature map
#   每个位置预测: 4个bbox偏移 + 1个置信度 + 10个关键点坐标
RETINAFACE_STRIDES = [8, 16, 32]
RETINAFACE_NUM_ANCHORS = 2
RETINAFACE_DECODE_INPUT_SIZE = 320

# ============================================================
# 显示参数
# ============================================================
DISPLAY_WIDTH = 800
DISPLAY_HEIGHT = 600
FONT_SCALE = 0.6
FONT_THICKNESS = 2
BOX_COLOR_KNOWN = (0, 255, 0)     # 已注册人员-绿色
BOX_COLOR_UNKNOWN = (0, 0, 255)   # 未知人员-红色
TEXT_COLOR = (255, 255, 255)      # 文字颜色-白色

# ============================================================
# 打卡门禁参数
# ============================================================
PUNCH_DEDUP_MINUTES = 1            # 同一人 N 分钟内不重复打卡
PUNCH_MODE = "auto"                # auto: 自动签到→签退 / manual: 手动选择
DEVICE_ID = "DEVICE-001"           # 设备编号
COMPANY_NAME = "智能门禁系统"       # 公司名称

# ============================================================
# Flask 管理后台
# ============================================================
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_SECRET_KEY = "rk3576-face-recognition-secret-key-2024"
SESSION_LIFETIME_MINUTES = 120     # 管理员登录有效期（分钟）
