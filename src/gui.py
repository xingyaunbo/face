"""
门禁终端 PyQt5 GUI — 多页面架构（管理页面需认证）
  1. 人脸打卡 — 实时识别 + 自动考勤（免认证）
  2. 用户管理 — 注册/批量导入/编辑/删除（需管理员密码）
  3. 考勤记录 — 查询/导出/删除（需管理员密码）
  4. 系统设置 — 参数/重启关机/日志（需管理员密码）
"""

import os, sys, time, cv2, csv, numpy as np
from datetime import datetime, timedelta
from PIL import Image, ImageDraw, ImageFont

os.environ["OPENCV_VIDEOIO_DEBUG"] = "0"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QSplitter,
    QLabel, QPushButton, QLineEdit, QGroupBox, QFormLayout,
    QMessageBox, QFileDialog, QStatusBar, QApplication,
    QTableWidget, QTableWidgetItem, QHeaderView, QComboBox,
    QDialog, QDialogButtonBox, QFrame, QScrollArea, QListWidget,
    QListWidgetItem, QSizePolicy, QTextEdit, QSpacerItem,
    QStackedWidget, QDateEdit, QSlider, QSpinBox, QProgressBar,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QMutex, QWaitCondition, QTimer, QDate
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.backend import get_backend_info
from src.config import (
    RECOGNITION_THRESHOLD, BOX_COLOR_KNOWN, BOX_COLOR_UNKNOWN,
    PUNCH_DEDUP_MINUTES, DEVICE_ID, COMPANY_NAME, CAMERA_WIDTH, CAMERA_HEIGHT,
)
from src.database import FaceDatabase
from src.attendance import AttendanceManager

FONT_FAMILY = "Microsoft YaHei"
ADMIN_PASSWORD = "admin123"  # 与 Web 后台共用

# ═══════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════

def _cv_to_pixmap(cv_img, max_w=640, max_h=480):
    if cv_img is None:
        return QPixmap()
    h, w = cv_img.shape[:2]
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)))
    qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def _cv_draw_chinese_text(img, text, pos, font_size=16, color=(255, 255, 255)):
    """用 PIL 在 OpenCV 图像上绘制中文文字"""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font_paths = [
        "C:/Windows/Fonts/msyh.ttc",   # 微软雅黑
        "C:/Windows/Fonts/simhei.ttf", # 黑体
        "C:/Windows/Fonts/simsun.ttc", # 宋体
    ]
    font = None
    for fp in font_paths:
        if os.path.exists(fp):
            try:
                font = ImageFont.truetype(fp, font_size)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()
    draw.text(pos, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def _styled_btn(text, color="#1976D2", font_size=12, bold=False, min_w=80, h=34):
    b = QPushButton(text)
    b.setFont(QFont(FONT_FAMILY, font_size, QFont.Bold if bold else QFont.Normal))
    b.setFixedHeight(h)
    b.setMinimumWidth(min_w)
    b.setStyleSheet("""
        QPushButton {{ background: {c}; color: #fff; border: none; border-radius: 4px;
                       padding: 6px 16px; font-weight: bold; }}
        QPushButton:hover {{ background: {hover}; }}
    """.format(c=color, hover=_darken(color)))
    return b


def _darken(hex_color, amount=0.12):
    c = QColor(hex_color)
    return QColor(
        max(0, int(c.red() * (1 - amount))),
        max(0, int(c.green() * (1 - amount))),
        max(0, int(c.blue() * (1 - amount))),
    ).name()


def _line_edit(placeholder="", w=200):
    e = QLineEdit()
    e.setPlaceholderText(placeholder)
    e.setFixedWidth(w)
    e.setFont(QFont(FONT_FAMILY, 12))
    e.setStyleSheet("QLineEdit { border:1px solid #ddd; border-radius:4px; padding:6px 10px; "
                    "background:#fafafa; } QLineEdit:focus { border-color:#1976D2; }")
    return e


def _label(text, size=12, bold=False, color="#333"):
    l = QLabel(text)
    l.setFont(QFont(FONT_FAMILY, size, QFont.Bold if bold else QFont.Normal))
    l.setStyleSheet("color: {};".format(color))
    return l


def _section_title(text):
    l = QLabel(text)
    l.setFont(QFont(FONT_FAMILY, 14, QFont.Bold))
    l.setStyleSheet("color: #222; padding: 4px 0;")
    return l


# ═══════════════════════════════════════════════════════════════
#  Workers  (Camera & Inference)
# ═══════════════════════════════════════════════════════════════

class CameraWorker(QThread):
    pixmap = pyqtSignal(QPixmap)
    frame_raw = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)

    def __init__(self, device=0):
        super().__init__()
        self.device = device
        self._run = False
        self._cap = None

    def run(self):
        self._cap = cv2.VideoCapture(self.device, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self.device, cv2.CAP_ANY)
        if not self._cap.isOpened():
            self.error.emit("无法打开摄像头，请检查设备是否连接")
            return
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self._run = True
        cnt = 0
        while self._run:
            ret, frame = self._cap.read()
            if not ret:
                self.msleep(10)
                continue
            self.frame_raw.emit(frame)
            cnt += 1
            if cnt % 3 == 0:
                self.pixmap.emit(_cv_to_pixmap(frame, 640, 480))

    def stop(self):
        self._run = False
        self.wait(1500)
        if self._cap:
            self._cap.release()

    def grab(self):
        if self._cap and self._cap.isOpened():
            r, f = self._cap.read()
            if r:
                return f
        return None


class InferenceWorker(QThread):
    processed = pyqtSignal(QPixmap)
    punch_result = pyqtSignal(dict)
    stats = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, recognizer, attendance_mgr):
        super().__init__()
        self.recognizer = recognizer
        self.attendance = attendance_mgr
        self.database = recognizer.database
        self._run = False
        self.mtx = QMutex()
        self.cond = QWaitCondition()
        self._frame = None
        self._skip = 4
        self._threshold = RECOGNITION_THRESHOLD

    def set_threshold(self, v):
        self._threshold = v

    def set_frame(self, f):
        self.mtx.lock()
        self._frame = f
        self.cond.wakeAll()
        self.mtx.unlock()

    def run(self):
        self._run = True
        cnt = 0
        while self._run:
            self.mtx.lock()
            if self._frame is None:
                self.cond.wait(self.mtx, 10)
                self.mtx.unlock()
                continue
            f = self._frame
            self._frame = None
            self.mtx.unlock()
            cnt += 1
            if cnt % self._skip != 0:
                self.msleep(5)
                continue
            try:
                t0 = time.perf_counter()
                faces = self.recognizer.detect(f)
                t_det = (time.perf_counter() - t0) * 1000
                results = []
                punch_event = None
                for face in faces:
                    bbox = face["bbox"]
                    feat = face.get("feature")
                    if feat is not None:
                        matches = self.database.query(feat, self._threshold)
                        if matches:
                            name, uid, sim = matches[0]
                            user_info = self.database.get_user_info(uid)
                            dept = user_info.get("department", "") if user_info else ""
                            punch_event = self.attendance.process_face(uid, name, dept, sim)
                        else:
                            name, uid, sim = "陌生人", "", 0.0
                    else:
                        name, uid, sim = "检测中", "", 0.0
                    results.append({
                        "name": name, "user_id": uid,
                        "similarity": sim, "bbox": bbox,
                        "confidence": face["confidence"],
                    })
                t_total = (time.perf_counter() - t0) * 1000
                disp = f.copy()
                for r in results:
                    x1, y1, x2, y2 = map(int, r["bbox"])
                    is_known = r["user_id"] and r["name"] != "陌生人" and r["name"] != "检测中"
                    color = BOX_COLOR_KNOWN if is_known else BOX_COLOR_UNKNOWN
                    cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
                    label = "{} {:.0%}".format(r["name"], r["similarity"])
                    cv2.rectangle(disp, (x1, y1 - 26), (x2, y1), color, -1)
                    disp = _cv_draw_chinese_text(disp, label, (x1 + 4, y1 - 24),
                                                  font_size=16, color=(255, 255, 255))
                fps = 1000 / t_total if t_total > 0 else 0
                self.processed.emit(_cv_to_pixmap(disp, 640, 480))
                if punch_event:
                    self.punch_result.emit(punch_event)
                self.stats.emit({
                    "detect_ms": t_det, "total_ms": t_total, "fps": fps,
                    "face_count": len(faces), "db_count": len(self.database),
                })
            except Exception as e:
                self.error.emit(str(e))
                self.msleep(200)

    def stop(self):
        self._run = False
        self.cond.wakeAll()
        self.wait(2500)


# ═══════════════════════════════════════════════════════════════
#  Admin Auth Dialog
# ═══════════════════════════════════════════════════════════════

class AdminAuthDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("管理员验证")
        self.setFixedSize(360, 180)
        self.setStyleSheet("QDialog { background: #fff; }")

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(24, 20, 24, 20)

        layout.addWidget(_label("请输入管理员密码", 14, True, "#333"))
        layout.addWidget(_label("默认密码: admin123（与 Web 后台一致）", 10, color="#888"))

        self.pwd_edit = QLineEdit()
        self.pwd_edit.setEchoMode(QLineEdit.Password)
        self.pwd_edit.setFont(QFont(FONT_FAMILY, 13))
        self.pwd_edit.setStyleSheet("QLineEdit { border:1px solid #ddd; border-radius:6px; padding:10px; "
                                    "background:#fafafa; } QLineEdit:focus { border-color:#1976D2; }")
        self.pwd_edit.setPlaceholderText("管理员密码")
        layout.addWidget(self.pwd_edit)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("确定")
        bb.button(QDialogButtonBox.Cancel).setText("取消")
        bb.button(QDialogButtonBox.Ok).setStyleSheet("QPushButton { background:#1976D2; color:#fff; "
            "border:none; border-radius:4px; padding:8px 24px; font-weight:bold; } QPushButton:hover { background:#1565C0; }")
        bb.accepted.connect(self._verify)
        bb.rejected.connect(self.reject)
        layout.addWidget(bb)

        self._verified = False

    def _verify(self):
        if self.pwd_edit.text() == ADMIN_PASSWORD:
            self._verified = True
            self.accept()
        else:
            QMessageBox.warning(self, "错误", "密码错误，请重试")
            self.pwd_edit.clear()
            self.pwd_edit.setFocus()

    def is_verified(self):
        return self._verified


# ═══════════════════════════════════════════════════════════════
#  Register Dialog
# ═══════════════════════════════════════════════════════════════

class RegisterDialog(QDialog):
    register_signal = pyqtSignal(dict)

    def __init__(self, cam_worker, recognizer, parent=None):
        super().__init__(parent)
        self.cam = cam_worker
        self.rec = recognizer
        self.setWindowTitle("人脸注册")
        self.setMinimumSize(500, 560)
        self.setStyleSheet("QDialog { background: #fff; }")

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(20, 20, 20, 20)

        self.preview = QLabel("请对准摄像头")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(320, 240)
        self.preview.setStyleSheet("border: 2px dashed #ccc; border-radius: 8px; color:#aaa; font-size:14px; background:#f9f9f9;")
        layout.addWidget(self.preview)

        btn_cap = _styled_btn("拍  照", "#1976D2", 12, True, 120, 36)
        btn_cap.clicked.connect(self._capture)
        layout.addWidget(btn_cap)

        fs = "QLineEdit { border:1px solid #ddd; border-radius:4px; padding:8px; font-size:13px; background:#fafafa; } " \
             "QLineEdit:focus { border-color:#1976D2; }"
        form = QFormLayout()
        form.setSpacing(8)

        self.name_edit = QLineEdit()
        self.name_edit.setFont(QFont(FONT_FAMILY, 12))
        self.name_edit.setStyleSheet(fs)
        self.name_edit.setPlaceholderText("请输入姓名")
        form.addRow(QLabel("姓名"), self.name_edit)

        self.dept_edit = QLineEdit()
        self.dept_edit.setStyleSheet(fs)
        self.dept_edit.setPlaceholderText("如：技术部")
        form.addRow(QLabel("部门"), self.dept_edit)

        self.phone_edit = QLineEdit()
        self.phone_edit.setStyleSheet(fs)
        self.phone_edit.setPlaceholderText("手机号（可选）")
        form.addRow(QLabel("电话"), self.phone_edit)

        self.email_edit = QLineEdit()
        self.email_edit.setStyleSheet(fs)
        self.email_edit.setPlaceholderText("邮箱（可选）")
        form.addRow(QLabel("邮箱"), self.email_edit)
        layout.addLayout(form)

        self.status = QLabel("")
        self.status.setFont(QFont(FONT_FAMILY, 11))
        self.status.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("注册")
        bb.button(QDialogButtonBox.Cancel).setText("取消")
        bb.button(QDialogButtonBox.Ok).setStyleSheet("QPushButton { background:#43A047; color:#fff; "
            "border:none; border-radius:4px; padding:8px 24px; font-weight:bold; } QPushButton:hover { background:#388E3C; }")
        bb.accepted.connect(self._do_register)
        bb.rejected.connect(self.reject)
        layout.addWidget(bb)

        self._captured = None
        self._cam_timer = QTimer(self)
        self._cam_timer.timeout.connect(self._update_preview)
        self._cam_timer.start(200)

    def _update_preview(self):
        if self.cam and self.cam.isRunning():
            f = self.cam.grab()
            if f is not None:
                self.preview.setPixmap(_cv_to_pixmap(f, 320, 240))
                self.preview.setStyleSheet("border:2px solid #e0e0e0; border-radius:8px; background:#000;")

    def _capture(self):
        if self.cam and self.cam.isRunning():
            f = self.cam.grab()
            if f is not None:
                self._captured = f.copy()
                try:
                    faces = self.rec.detect(f)
                    if faces:
                        bbox = faces[0]["bbox"]
                        x1, y1, x2, y2 = map(int, bbox)
                        cv2.rectangle(f, (x1, y1), (x2, y2), (67, 160, 71), 2)
                except Exception:
                    pass
                self.preview.setPixmap(_cv_to_pixmap(f, 320, 240))
                self.preview.setStyleSheet("border:3px solid #43A047; border-radius:8px; background:#000;")
                self.status.setText("已拍摄——请填写信息后点击注册")
                self.status.setStyleSheet("color:#43A047;")
                return
        self.status.setText("无法拍摄，请确认摄像头已启动")
        self.status.setStyleSheet("color:#D32F2F;")

    def _do_register(self):
        if self._captured is None:
            self.status.setText("请先拍照")
            self.status.setStyleSheet("color:#D32F2F;")
            return
        name = self.name_edit.text().strip()
        if not name:
            self.status.setText("请输入姓名")
            self.status.setStyleSheet("color:#D32F2F;")
            return
        self.register_signal.emit({
            "name": name, "frame": self._captured,
            "department": self.dept_edit.text().strip(),
            "phone": self.phone_edit.text().strip(),
            "email": self.email_edit.text().strip(),
        })
        self.accept()


class BatchRegisterWorker(QThread):
    progress = pyqtSignal(int, str)
    finished_signal = pyqtSignal(int, int)

    def __init__(self, recognizer, folder_path):
        super().__init__()
        self.rec = recognizer
        self.folder = folder_path

    def run(self):
        exts = ('.jpg', '.jpeg', '.png', '.bmp')
        files = [f for f in os.listdir(self.folder) if f.lower().endswith(exts)]
        total = len(files)
        success = 0
        for i, fname in enumerate(files):
            try:
                path = os.path.join(self.folder, fname)
                img = cv2.imread(path)
                if img is None:
                    continue
                name = os.path.splitext(fname)[0]
                faces = self.rec.detect(img)
                if not faces:
                    self.progress.emit(i + 1, "{} - 未检测到人脸".format(fname))
                    continue
                bbox = faces[0]["bbox"]
                self.rec.register_face(name, img, bbox=bbox)
                success += 1
                self.progress.emit(i + 1, "{} - 注册成功 ({})".format(fname, name))
            except Exception as e:
                self.progress.emit(i + 1, "{} - 失败: {}".format(fname, str(e)))
        self.finished_signal.emit(success, total)


# ═══════════════════════════════════════════════════════════════
#  Page 1: 人脸打卡（免认证）
# ═══════════════════════════════════════════════════════════════

class PunchPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._running = False
        self._cam = None
        self._inf = None
        self._rec = None
        self._att = None
        self._build_ui()

    def _build_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)

        self.video_label = QLabel("摄像头未启动")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setFont(QFont(FONT_FAMILY, 16))
        self.video_label.setStyleSheet("background: #e8e8e8; color: #bbb; border: none;")
        left.addWidget(self.video_label, 1)

        ctrl_bar = QHBoxLayout()
        ctrl_bar.setContentsMargins(12, 8, 12, 8)
        ctrl_bar.setSpacing(10)

        self.btn_start = _styled_btn("启动识别", "#1976D2", 13, True, 110, 38)
        self.btn_start.clicked.connect(self._toggle)
        ctrl_bar.addWidget(self.btn_start)

        self.btn_register = _styled_btn("注册人脸", "#43A047", 12, False, 100, 38)
        self.btn_register.clicked.connect(self._open_register)
        ctrl_bar.addWidget(self.btn_register)
        ctrl_bar.addSpacing(12)

        ctrl_bar.addWidget(_label("阈值", 11, color="#666"))
        self.th_slider = QSlider(Qt.Horizontal)
        self.th_slider.setRange(50, 90)
        self.th_slider.setValue(int(RECOGNITION_THRESHOLD * 100))
        self.th_slider.setFixedWidth(120)
        self.th_slider.valueChanged.connect(self._on_threshold_change)
        ctrl_bar.addWidget(self.th_slider)
        self.th_label = _label("{:.0f}%".format(RECOGNITION_THRESHOLD * 100), 11, True, "#1976D2")
        self.th_label.setFixedWidth(40)
        ctrl_bar.addWidget(self.th_label)
        ctrl_bar.addStretch()

        self.lbl_status = _label("就绪", 11, True, "#888")
        self.lbl_fps = _label("FPS --", 11, color="#888")
        self.lbl_det = _label("Det --ms", 11, color="#888")
        self.lbl_tot = _label("Total --ms", 11, color="#888")
        for w in [self.lbl_status, self.lbl_fps, self.lbl_det, self.lbl_tot]:
            ctrl_bar.addWidget(w)

        left_widget = QWidget()
        left_widget.setStyleSheet("background:#fff;")
        lv = QVBoxLayout(left_widget)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)
        lv.addLayout(left, 1)
        lv.addLayout(ctrl_bar)
        layout.addWidget(left_widget, 3)

        right = QWidget()
        right.setFixedWidth(300)
        right.setStyleSheet("background: #fafafa; border-left: 1px solid #eee;")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(12, 12, 12, 8)

        rl.addWidget(_label("今日打卡", 13, True, "#333"))
        self.record_count_lbl = _label("0 条", 11, color="#888")
        rl.addWidget(self.record_count_lbl)

        self.record_list = QListWidget()
        self.record_list.setFont(QFont(FONT_FAMILY, 10))
        self.record_list.setStyleSheet("""
            QListWidget { border: 1px solid #e0e0e0; border-radius: 6px; background: #fff; }
            QListWidget::item { padding: 6px 10px; border-bottom: 1px solid #f0f0f0; }
        """)
        rl.addWidget(self.record_list, 1)

        self.last_punch_lbl = QLabel("等待识别...")
        self.last_punch_lbl.setFont(QFont(FONT_FAMILY, 11, QFont.Bold))
        self.last_punch_lbl.setWordWrap(True)
        self.last_punch_lbl.setStyleSheet("padding: 8px 10px; background: #fff; border-radius: 6px; border:1px solid #eee;")
        rl.addWidget(self.last_punch_lbl)

        layout.addWidget(right, 1)

    def init(self, recognizer, attendance_mgr):
        self._rec = recognizer
        self._att = attendance_mgr
        self._refresh_records()
        self._att.on_punch(self._on_punch_callback)

    def _toggle(self):
        if self._running:
            self.stop()
        else:
            self.start()

    def start(self):
        if self._running:
            return
        self._cam = CameraWorker(0)
        self._cam.pixmap.connect(lambda pm: self.video_label.setPixmap(pm))
        self._cam.error.connect(lambda m: QMessageBox.critical(self, "摄像头错误", m))
        self._inf = InferenceWorker(self._rec, self._att)
        self._inf.processed.connect(lambda pm: self.video_label.setPixmap(pm))
        self._inf.punch_result.connect(self._on_punch_result)
        self._inf.stats.connect(self._on_stats)
        self._inf.error.connect(self._on_error)
        self._cam.frame_raw.connect(self._inf.set_frame)
        self._cam.start()
        self._inf.start()
        self._running = True
        self.btn_start.setText("停止识别")
        self.btn_start.setStyleSheet("QPushButton { background:#D32F2F; color:#fff; border:none; border-radius:4px; "
                                     "padding:6px 16px; font-weight:bold; } QPushButton:hover { background:#C62828; }")
        self.lbl_status.setText("运行中")
        self.lbl_status.setStyleSheet("color:#43A047; font-weight:bold;")

    def stop(self):
        self._running = False
        if self._inf:
            self._inf.stop()
            self._inf = None
        if self._cam:
            self._cam.stop()
            self._cam = None
        self.btn_start.setText("启动识别")
        self.btn_start.setStyleSheet("QPushButton { background:#1976D2; color:#fff; border:none; border-radius:4px; "
                                     "padding:6px 16px; font-weight:bold; } QPushButton:hover { background:#1565C0; }")
        self.lbl_status.setText("已停止")
        self.lbl_status.setStyleSheet("color:#888;")
        self.video_label.setText("摄像头已停止")
        self.video_label.setStyleSheet("background:#e8e8e8; color:#bbb; border:none; font-size:16px;")

    def _on_threshold_change(self, v):
        self.th_label.setText("{:.0f}%".format(v))
        if self._inf:
            self._inf.set_threshold(v / 100.0)

    def _on_punch_result(self, result):
        if not result:
            return
        name = result.get("name", "?")
        action = result.get("action", "")
        if action == "duplicate":
            self.last_punch_lbl.setText("{} 重复打卡".format(name))
            self.last_punch_lbl.setStyleSheet("color:#F57C00; padding:8px 10px; background:#FFF3E0; "
                                              "border-radius:6px; border:1px solid #FFE0B2; font-size:11px; font-weight:bold;")
        elif result.get("success"):
            type_label = "签到" if action == "check_in" else "签退"
            self.last_punch_lbl.setText("{}  {}  {}".format(type_label, name, result.get("time", "")))
            self.last_punch_lbl.setStyleSheet("color:#1976D2; padding:8px 10px; background:#E3F2FD; "
                                              "border-radius:6px; border:1px solid #BBDEFB; font-size:11px; font-weight:bold;")
        self._add_record_item(result)

    def _on_punch_callback(self, result):
        self._add_record_item(result)

    def _add_record_item(self, result):
        action = result.get("action", "")
        name = result.get("name", "?")
        punch_time = result.get("time", "")
        type_icon = "签到" if action == "check_in" else ("签退" if action == "check_out" else action)
        item = QListWidgetItem("{}  {}  {}".format(type_icon, name, punch_time))
        item.setForeground(QColor("#1976D2" if action == "check_in" else ("#D32F2F" if action == "check_out" else "#999")))
        self.record_list.insertItem(0, item)
        self.record_count_lbl.setText("{} 条".format(self.record_list.count()))

    def _on_stats(self, s):
        self.lbl_fps.setText("FPS {:.0f}".format(s.get("fps", 0)))
        self.lbl_det.setText("Det {:.0f}ms".format(s.get("detect_ms", 0)))
        self.lbl_tot.setText("Total {:.0f}ms".format(s.get("total_ms", 0)))

    def _on_error(self, err):
        print("[终端错误]", err)

    def _refresh_records(self):
        if self._att:
            records = self._att.get_today_records()
            self.record_list.clear()
            for r in reversed(records):
                action = r.get("punch_type", "check_in")
                type_icon = "签到" if action == "check_in" else "签退"
                item = QListWidgetItem("{}  {}  {}".format(type_icon, r.get("name", "?"), r.get("punch_time", "")))
                item.setForeground(QColor("#1976D2" if action == "check_in" else "#D32F2F"))
                self.record_list.insertItem(0, item)
            self.record_count_lbl.setText("{} 条".format(len(records)))

    def _open_register(self):
        dlg = RegisterDialog(self._cam, self._rec, self)
        dlg.register_signal.connect(self._do_register)
        dlg.exec_()

    def _do_register(self, data):
        try:
            uid = self._rec.register_face(data["name"], data["frame"])
            self._rec.database.update_user(uid,
                department=data.get("department", ""),
                phone=data.get("phone", ""),
                email=data.get("email", ""))
            self.window()._refresh_all()
        except Exception as e:
            QMessageBox.critical(self, "注册失败", str(e))

    def close(self):
        self.stop()


# ═══════════════════════════════════════════════════════════════
#  Page 2: 用户管理（需认证）
# ═══════════════════════════════════════════════════════════════

class UserPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._rec = None
        self._build_ui()

    def init(self, recognizer):
        self._rec = recognizer

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(10)

        layout.addWidget(_section_title("用户管理"))

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        self.btn_add = _styled_btn("人脸注册", "#43A047", 12, True, 100, 36)
        self.btn_add.clicked.connect(self._open_register)
        toolbar.addWidget(self.btn_add)

        self.btn_batch = _styled_btn("批量导入", "#FF9800", 12, False, 100, 36)
        self.btn_batch.clicked.connect(self._batch_import)
        toolbar.addWidget(self.btn_batch)

        toolbar.addSpacing(20)
        self.search_edit = _line_edit("搜索姓名/ID/部门...", 220)
        self.search_edit.textChanged.connect(lambda: self._load_users())
        toolbar.addWidget(self.search_edit)
        toolbar.addStretch()
        self.user_count_lbl = _label("共 0 人", 12, color="#888")
        toolbar.addWidget(self.user_count_lbl)

        layout.addLayout(toolbar)

        self.table = QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels(["用户ID", "姓名", "部门", "电话", "邮箱", "注册时间", "操作"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Fixed)
        self.table.setColumnWidth(6, 160)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setFont(QFont(FONT_FAMILY, 11))
        self.table.setStyleSheet("""
            QTableWidget { border:1px solid #e0e0e0; border-radius:6px; background:#fff; gridline-color:#f0f0f0; }
            QTableWidget::item { padding:6px 10px; }
            QHeaderView::section { background:#f5f5f5; padding:8px 10px; border:none;
                                   border-bottom:2px solid #e0e0e0; font-weight:bold; color:#555; }
            QTableWidget::item:alternate { background:#fafbff; }
        """)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table, 1)

        layout.addWidget(self._build_edit_dialog())

    def _build_edit_dialog(self):
        self.edit_frame = QFrame()
        self.edit_frame.setStyleSheet("QFrame { background:#fff; border:1px solid #e0e0e0; border-radius:8px; padding:16px; }")
        self.edit_frame.setVisible(False)
        fl = QVBoxLayout(self.edit_frame)

        fl.addWidget(_label("编辑用户", 13, True, "#333"))
        grid = QGridLayout()
        grid.setSpacing(8)
        grid.addWidget(_label("姓名", 12), 0, 0)
        self.edit_name = _line_edit("", 180)
        grid.addWidget(self.edit_name, 0, 1)
        grid.addWidget(_label("部门", 12), 0, 2)
        self.edit_dept = _line_edit("", 180)
        grid.addWidget(self.edit_dept, 0, 3)
        grid.addWidget(_label("电话", 12), 1, 0)
        self.edit_phone = _line_edit("", 180)
        grid.addWidget(self.edit_phone, 1, 1)
        grid.addWidget(_label("邮箱", 12), 1, 2)
        self.edit_email = _line_edit("", 180)
        grid.addWidget(self.edit_email, 1, 3)
        fl.addLayout(grid)

        btn_bar = QHBoxLayout()
        btn_bar.addStretch()
        btn_save = _styled_btn("保存", "#1976D2", 12, False, 80, 32)
        btn_save.clicked.connect(self._save_edit)
        btn_cancel = _styled_btn("取消", "#999", 12, False, 80, 32)
        btn_cancel.clicked.connect(lambda: self.edit_frame.setVisible(False))
        btn_bar.addWidget(btn_save)
        btn_bar.addWidget(btn_cancel)
        fl.addLayout(btn_bar)
        return self.edit_frame

    def _load_users(self):
        if not self._rec:
            return
        self._rec.database.reload_features()
        users = self._rec.database.get_all_users()
        search = self.search_edit.text().strip().lower()
        if search:
            users = [u for u in users
                     if search in u.get("name", "").lower()
                     or search in u.get("user_id", "").lower()
                     or search in u.get("department", "").lower()]
        self.table.setRowCount(len(users))
        for i, u in enumerate(users):
            self.table.setItem(i, 0, QTableWidgetItem(u.get("user_id", "")))
            self.table.setItem(i, 1, QTableWidgetItem(u.get("name", "")))
            self.table.setItem(i, 2, QTableWidgetItem(u.get("department", "") or "-"))
            self.table.setItem(i, 3, QTableWidgetItem(u.get("phone", "") or "-"))
            self.table.setItem(i, 4, QTableWidgetItem(u.get("email", "") or "-"))
            self.table.setItem(i, 5, QTableWidgetItem(u.get("registered_at", "") or "-"))

            ops = QWidget()
            ops_layout = QHBoxLayout(ops)
            ops_layout.setContentsMargins(2, 2, 2, 2)
            ops_layout.setSpacing(4)

            btn_e = QPushButton("编辑")
            btn_e.setFixedSize(60, 26)
            btn_e.setStyleSheet("QPushButton { background:#E3F2FD; color:#1565C0; border:1px solid #BBDEFB; "
                                "border-radius:3px; font-size:11px; } QPushButton:hover { background:#BBDEFB; }")
            uid = u.get("user_id", "")
            btn_e.clicked.connect(lambda checked, uid=uid: self._open_edit(uid))
            ops_layout.addWidget(btn_e)

            btn_d = QPushButton("删除")
            btn_d.setFixedSize(60, 26)
            btn_d.setStyleSheet("QPushButton { background:#FFF3F0; color:#C62828; border:1px solid #FFCDD2; "
                                "border-radius:3px; font-size:11px; } QPushButton:hover { background:#FFCDD2; }")
            btn_d.clicked.connect(lambda checked, uid=uid, name=u.get("name",""): self._delete_user(uid, name))
            ops_layout.addWidget(btn_d)
            self.table.setCellWidget(i, 6, ops)

        self.user_count_lbl.setText("共 {} 人".format(len(users)))

    def _open_register(self):
        cam = self.window()._punch_page._cam if hasattr(self.window(), '_punch_page') else None
        dlg = RegisterDialog(cam, self._rec, self)
        dlg.register_signal.connect(lambda data: self._do_register(data, dlg))
        dlg.exec_()

    def _do_register(self, data, dlg=None):
        try:
            uid = self._rec.register_face(data["name"], data["frame"])
            self._rec.database.update_user(uid,
                department=data.get("department", ""),
                phone=data.get("phone", ""),
                email=data.get("email", ""))
            self._load_users()
            self.window()._refresh_all()
        except Exception as e:
            QMessageBox.critical(self, "注册失败", str(e))

    def _batch_import(self):
        folder = QFileDialog.getExistingDirectory(self, "选择包含人脸照片的文件夹")
        if not folder:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("批量导入")
        dlg.setMinimumSize(400, 250)
        dl = QVBoxLayout(dlg)
        dl.addWidget(_label("批量注册进度", 13, True))
        progress_bar = QProgressBar()
        dl.addWidget(progress_bar)
        status_lbl = QLabel("准备中...")
        status_lbl.setFont(QFont(FONT_FAMILY, 10))
        dl.addWidget(status_lbl)

        worker = BatchRegisterWorker(self._rec, folder)
        worker.progress.connect(lambda n, msg: [progress_bar.setValue(n), status_lbl.setText(msg)])
        worker.finished_signal.connect(
            lambda ok, total: [status_lbl.setText("完成: {}/{}".format(ok, total)), self._load_users()])
        worker.finished.connect(dlg.accept)
        worker.start()
        dlg.exec_()

    def _open_edit(self, uid):
        info = self._rec.database.get_user_info(uid)
        if not info:
            return
        self._editing_uid = uid
        self.edit_name.setText(info.get("name", ""))
        self.edit_dept.setText(info.get("department", ""))
        self.edit_phone.setText(info.get("phone", ""))
        self.edit_email.setText(info.get("email", ""))
        self.edit_frame.setVisible(True)

    def _save_edit(self):
        if not hasattr(self, "_editing_uid"):
            return
        self._rec.database.update_user(
            self._editing_uid,
            name=self.edit_name.text().strip() or None,
            department=self.edit_dept.text().strip() or None,
            phone=self.edit_phone.text().strip() or None,
            email=self.edit_email.text().strip() or None,
        )
        self.edit_frame.setVisible(False)
        self._load_users()

    def _delete_user(self, uid, name):
        if QMessageBox.question(self, "确认删除",
                "确定删除用户「{}」({}) 吗？".format(name, uid)) != QMessageBox.Yes:
            return
        self._rec.database.delete(uid)
        self._load_users()

    def refresh(self):
        self._load_users()


# ═══════════════════════════════════════════════════════════════
#  Page 3: 考勤记录（需认证）
# ═══════════════════════════════════════════════════════════════

class RecordsPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._rec = None
        self._att = None
        self._current_page = 0
        self._page_size = 50
        self._build_ui()

    def init(self, recognizer, attendance_mgr):
        self._rec = recognizer
        self._att = attendance_mgr

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(10)
        layout.addWidget(_section_title("考勤记录"))

        filter_bar = QHBoxLayout()
        filter_bar.setSpacing(8)

        filter_bar.addWidget(_label("日期", 11))
        self.date_from = QDateEdit(QDate.currentDate().addMonths(-1))
        self.date_from.setCalendarPopup(True)
        self.date_from.setFont(QFont(FONT_FAMILY, 11))
        self.date_from.setStyleSheet("QDateEdit { border:1px solid #ddd; border-radius:4px; padding:4px 8px; background:#fafafa; }")
        filter_bar.addWidget(self.date_from)

        filter_bar.addWidget(_label("至", 11))
        self.date_to = QDateEdit(QDate.currentDate())
        self.date_to.setCalendarPopup(True)
        self.date_to.setFont(QFont(FONT_FAMILY, 11))
        self.date_to.setStyleSheet("QDateEdit { border:1px solid #ddd; border-radius:4px; padding:4px 8px; background:#fafafa; }")
        filter_bar.addWidget(self.date_to)
        filter_bar.addSpacing(12)

        filter_bar.addWidget(_label("类型", 11))
        self.type_combo = QComboBox()
        self.type_combo.addItems(["全部", "签到", "签退"])
        self.type_combo.setFont(QFont(FONT_FAMILY, 11))
        self.type_combo.setStyleSheet("QComboBox { border:1px solid #ddd; border-radius:4px; padding:4px 8px; background:#fafafa; }")
        filter_bar.addWidget(self.type_combo)

        btn_query = _styled_btn("查询", "#1976D2", 12, False, 70, 32)
        btn_query.clicked.connect(lambda: self._load_records(reset=True))
        filter_bar.addWidget(btn_query)
        filter_bar.addStretch()

        btn_export = _styled_btn("导出Excel", "#43A047", 12, False, 90, 32)
        btn_export.clicked.connect(self._export_excel)
        filter_bar.addWidget(btn_export)

        btn_delete = _styled_btn("删除选中", "#D32F2F", 12, False, 90, 32)
        btn_delete.clicked.connect(self._delete_records)
        filter_bar.addWidget(btn_delete)

        layout.addLayout(filter_bar)

        self.stats_lbl = QLabel("")
        self.stats_lbl.setFont(QFont(FONT_FAMILY, 11))
        self.stats_lbl.setStyleSheet("color:#666; padding:4px 0;")
        layout.addWidget(self.stats_lbl)

        self.table = QTableWidget()
        self.table.setColumnCount(8)
        self.table.setHorizontalHeaderLabels(["ID", "用户ID", "姓名", "部门", "类型", "打卡时间", "相似度", "操作"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(7, QHeaderView.Fixed)
        self.table.setColumnWidth(7, 80)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setFont(QFont(FONT_FAMILY, 11))
        self.table.setStyleSheet("""
            QTableWidget { border:1px solid #e0e0e0; border-radius:6px; background:#fff; gridline-color:#f0f0f0; }
            QTableWidget::item { padding:6px 10px; }
            QHeaderView::section { background:#f5f5f5; padding:8px 10px; border:none;
                                   border-bottom:2px solid #e0e0e0; font-weight:bold; color:#555; }
            QTableWidget::item:alternate { background:#fafbff; }
        """)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table, 1)

        page_bar = QHBoxLayout()
        page_bar.addStretch()
        self.btn_prev = _styled_btn("上一页", "#666", 11, False, 80, 28)
        self.btn_prev.clicked.connect(self._prev_page)
        page_bar.addWidget(self.btn_prev)
        self.page_lbl = _label("第 1 页", 11, color="#888")
        page_bar.addWidget(self.page_lbl)
        self.btn_next = _styled_btn("下一页", "#666", 11, False, 80, 28)
        self.btn_next.clicked.connect(self._next_page)
        page_bar.addWidget(self.btn_next)
        page_bar.addStretch()
        layout.addLayout(page_bar)

    def _load_records(self, reset=False):
        if not self._att:
            return
        if reset:
            self._current_page = 0

        df = self.date_from.date().toString("yyyy-MM-dd")
        dt = self.date_to.date().toString("yyyy-MM-dd") + " 23:59:59"
        ptype = None
        if self.type_combo.currentIndex() == 1:
            ptype = "check_in"
        elif self.type_combo.currentIndex() == 2:
            ptype = "check_out"

        total = self._att.db.count_attendance_records(date_from=df, date_to=dt, punch_type=ptype)
        records = self._att.db.get_attendance_records(
            date_from=df, date_to=dt, punch_type=ptype,
            limit=self._page_size, offset=self._current_page * self._page_size)

        self.table.setRowCount(len(records))
        for i, r in enumerate(records):
            self.table.setItem(i, 0, QTableWidgetItem(str(r.get("id", ""))))
            self.table.setItem(i, 1, QTableWidgetItem(r.get("user_id", "")))
            self.table.setItem(i, 2, QTableWidgetItem(r.get("name", "")))
            self.table.setItem(i, 3, QTableWidgetItem(r.get("department", "") or "-"))
            ptype_str = "签到" if r.get("punch_type") == "check_in" else "签退"
            item_type = QTableWidgetItem(ptype_str)
            item_type.setForeground(QColor("#1976D2" if r.get("punch_type") == "check_in" else "#D32F2F"))
            self.table.setItem(i, 4, item_type)
            self.table.setItem(i, 5, QTableWidgetItem(r.get("punch_time", "")))
            self.table.setItem(i, 6, QTableWidgetItem("{:.2f}".format(r.get("face_similarity", 0))))

            btn_d = QPushButton("删除")
            btn_d.setFixedSize(60, 26)
            btn_d.setStyleSheet("QPushButton { background:#FFF3F0; color:#C62828; border:1px solid #FFCDD2; "
                                "border-radius:3px; font-size:11px; } QPushButton:hover { background:#FFCDD2; }")
            rid = r.get("id")
            btn_d.clicked.connect(lambda checked, rid=rid: self._delete_one(rid))
            self.table.setCellWidget(i, 7, btn_d)

        total_pages = max(1, (total + self._page_size - 1) // self._page_size)
        self.page_lbl.setText("第 {} / {} 页 (共 {} 条)".format(self._current_page + 1, total_pages, total))
        self.btn_prev.setEnabled(self._current_page > 0)
        self.btn_next.setEnabled(self._current_page < total_pages - 1)

        stats = self._att.db.get_today_stats()
        self.stats_lbl.setText("今日: 签到 {} 人 | 签退 {} 人 | 查询结果: {} 条".format(
            stats.get("check_in", 0), stats.get("check_out", 0), total))

    def _prev_page(self):
        self._current_page -= 1
        self._load_records()

    def _next_page(self):
        self._current_page += 1
        self._load_records()

    def _delete_one(self, record_id):
        if QMessageBox.question(self, "确认", "确定删除该条打卡记录？") != QMessageBox.Yes:
            return
        self._att.db._conn.execute("DELETE FROM attendance_records WHERE id = ?", (record_id,))
        self._att.db._conn.commit()
        self._load_records()

    def _delete_records(self):
        rows = set(idx.row() for idx in self.table.selectedIndexes())
        if not rows:
            QMessageBox.information(self, "提示", "请先选中要删除的记录")
            return
        if QMessageBox.question(self, "确认", "确定删除选中的 {} 条记录？".format(len(rows))) != QMessageBox.Yes:
            return
        for row in rows:
            rid = self.table.item(row, 0).text()
            self._att.db._conn.execute("DELETE FROM attendance_records WHERE id = ?", (rid,))
        self._att.db._conn.commit()
        self._load_records()

    def _export_excel(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出打卡记录", "attendance_records.csv",
                                               "CSV Files (*.csv);;Excel Files (*.xlsx)")
        if not path:
            return
        df = self.date_from.date().toString("yyyy-MM-dd")
        dt = self.date_to.date().toString("yyyy-MM-dd") + " 23:59:59"
        records = self._att.db.export_records(date_from=df, date_to=dt)

        if path.endswith('.xlsx'):
            try:
                import openpyxl
                wb = openpyxl.Workbook()
                ws = wb.active
                ws.append(["ID", "用户ID", "姓名", "部门", "类型", "时间", "相似度", "设备"])
                for r in records:
                    ws.append([r.get("id"), r.get("user_id"), r.get("name"), r.get("department"),
                               "签到" if r.get("punch_type") == "check_in" else "签退",
                               r.get("punch_time"), r.get("face_similarity"), r.get("device_id")])
                wb.save(path)
            except ImportError:
                path = path.replace('.xlsx', '.csv')

        if path.endswith('.csv'):
            with open(path, 'w', newline='', encoding='utf-8-sig') as f:
                w = csv.writer(f)
                w.writerow(["ID", "用户ID", "姓名", "部门", "类型", "时间", "相似度", "设备"])
                for r in records:
                    w.writerow([r.get("id"), r.get("user_id"), r.get("name"), r.get("department"),
                                "签到" if r.get("punch_type") == "check_in" else "签退",
                                r.get("punch_time"), r.get("face_similarity"), r.get("device_id")])

        QMessageBox.information(self, "导出完成", "已导出 {} 条记录".format(len(records)))

    def refresh(self):
        self._load_records(reset=True)


# ═══════════════════════════════════════════════════════════════
#  Page 4: 系统设置（需认证）
# ═══════════════════════════════════════════════════════════════

class SettingsPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._rec = None
        self._build_ui()

    def init(self, recognizer):
        self._rec = recognizer

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(10)
        layout.addWidget(_section_title("系统设置"))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border:none; background:#fff; }")
        content = QWidget()
        cl = QVBoxLayout(content)
        cl.setSpacing(16)

        gb1 = QGroupBox("识别参数")
        gb1.setFont(QFont(FONT_FAMILY, 12, QFont.Bold))
        gb1.setStyleSheet("QGroupBox { background:#fafafa; border:1px solid #e0e0e0; border-radius:8px; padding:16px; "
                          "margin-top:8px; } QGroupBox::title { subcontrol-origin:margin; padding:0 8px; color:#333; }")
        g1 = QFormLayout(gb1)
        g1.setSpacing(8)

        self.th_slider = QSlider(Qt.Horizontal)
        self.th_slider.setRange(50, 90)
        self.th_slider.setValue(int(RECOGNITION_THRESHOLD * 100))
        self.th_slider.setFixedWidth(200)
        self.th_value_lbl = _label("{:.0f}%".format(RECOGNITION_THRESHOLD * 100), 12, True, "#1976D2")
        self.th_slider.valueChanged.connect(lambda v: self.th_value_lbl.setText("{:.0f}%".format(v)))
        th_row = QHBoxLayout()
        th_row.addWidget(self.th_slider)
        th_row.addWidget(self.th_value_lbl)
        g1.addRow(_label("识别阈值", 11), th_row)

        self.dedup_spin = QSpinBox()
        self.dedup_spin.setRange(1, 60)
        self.dedup_spin.setValue(PUNCH_DEDUP_MINUTES)
        self.dedup_spin.setSuffix(" 分钟")
        self.dedup_spin.setFont(QFont(FONT_FAMILY, 11))
        g1.addRow(_label("防重复间隔", 11), self.dedup_spin)

        self.punch_mode = QComboBox()
        self.punch_mode.addItems(["auto - 自动签到/签退", "manual - 手动选择"])
        self.punch_mode.setFont(QFont(FONT_FAMILY, 11))
        g1.addRow(_label("打卡模式", 11), self.punch_mode)

        cl.addWidget(gb1)

        gb2 = QGroupBox("系统控制")
        gb2.setFont(QFont(FONT_FAMILY, 12, QFont.Bold))
        gb2.setStyleSheet(gb1.styleSheet())
        g2 = QHBoxLayout(gb2)
        g2.setSpacing(12)

        btn_restart = _styled_btn("重启系统", "#FF9800", 12, True, 100, 38)
        btn_restart.clicked.connect(lambda: self._confirm("重启系统", "确定要重启此终端吗？", lambda: os.system("shutdown /r /t 5")))
        g2.addWidget(btn_restart)

        btn_shutdown = _styled_btn("关闭系统", "#D32F2F", 12, True, 100, 38)
        btn_shutdown.clicked.connect(lambda: self._confirm("关闭系统", "确定要关闭此终端吗？", lambda: os.system("shutdown /s /t 5")))
        g2.addWidget(btn_shutdown)
        g2.addStretch()
        cl.addWidget(gb2)

        gb3 = QGroupBox("操作日志")
        gb3.setFont(QFont(FONT_FAMILY, 12, QFont.Bold))
        gb3.setStyleSheet(gb1.styleSheet())
        g3 = QVBoxLayout(gb3)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Consolas", 10))
        self.log_view.setStyleSheet("QTextEdit { background:#1e1e1e; color:#dcdcdc; border:1px solid #333; "
                                     "border-radius:6px; padding:8px; }")
        self.log_view.setMinimumHeight(150)
        g3.addWidget(self.log_view)

        btn_clear = _styled_btn("清空日志", "#999", 11, False, 80, 28)
        btn_clear.clicked.connect(self.log_view.clear)
        g3.addWidget(btn_clear)

        cl.addWidget(gb3)
        cl.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

    def append_log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_view.append("[{}] {}".format(ts, msg))
        if self.log_view.document().blockCount() > 500:
            self.log_view.clear()

    def _confirm(self, title, msg, action):
        if QMessageBox.question(self, title, msg) == QMessageBox.Yes:
            QTimer.singleShot(2000, action)


# ═══════════════════════════════════════════════════════════════
#  Main Window — 四页面 + 管理页认证
# ═══════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("{} - 门禁终端".format(COMPANY_NAME))
        self.setMinimumSize(1200, 720)
        self.setStyleSheet("QMainWindow { background: #ffffff; }")

        self._punch_page = None
        self._user_page = None
        self._records_page = None
        self._settings_page = None
        self._admin_authenticated = False

        self._build_ui()

        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._update_clock)
        self._clock_timer.start(1000)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._refresh_all)
        self._refresh_timer.start(5000)

        self._nav_to(0)

    def _build_ui(self):
        c = QWidget()
        self.setCentralWidget(c)
        outer = QHBoxLayout(c)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        sidebar = QWidget()
        sidebar.setFixedWidth(200)
        sidebar.setStyleSheet("""
            QWidget#sidebar { background: #fff; border-right: 1px solid #eee; }
            QPushButton#navBtn { text-align: left; border: none; border-radius: 6px; margin: 2px 10px;
                                 padding: 12px 16px; font-size: 13px; font-weight: 500; color: #666; }
            QPushButton#navBtn:hover { background: #f0f5ff; color: #1976D2; }
            QPushButton#navBtn[active="true"] { background: #E3F2FD; color: #1976D2; font-weight: 700;
                                                 border-left: 3px solid #1976D2; border-top-left-radius: 0;
                                                 border-bottom-left-radius: 0; margin-left: 8px; }
        """)
        sidebar.setObjectName("sidebar")
        sl = QVBoxLayout(sidebar)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(0)

        logo_area = QWidget()
        logo_area.setStyleSheet("background: #1976D2; padding: 18px 16px;")
        lal = QVBoxLayout(logo_area)
        lal.setSpacing(2)
        title = QLabel(COMPANY_NAME)
        title.setFont(QFont(FONT_FAMILY, 15, QFont.Bold))
        title.setStyleSheet("color:#fff;")
        sub = QLabel("门禁终端 v2.0")
        sub.setFont(QFont(FONT_FAMILY, 10))
        sub.setStyleSheet("color:rgba(255,255,255,0.7);")
        lal.addWidget(title)
        lal.addWidget(sub)
        sl.addWidget(logo_area)

        self.nav_btns = []
        nav_data = [
            ("人脸打卡", "1", False),      # idx 0, no auth
            ("用户管理", "2", True),        # idx 1, auth required
            ("考勤记录", "3", True),        # idx 2, auth required
            ("系统设置", "4", True),        # idx 3, auth required
        ]
        for text, icon, needs_auth in nav_data:
            btn = QPushButton("  {}  {}".format(icon, text))
            btn.setObjectName("navBtn")
            btn.setCursor(Qt.PointingHandCursor)
            idx = len(self.nav_btns)
            btn.clicked.connect(lambda checked, idx=idx, auth=needs_auth: self._try_nav(idx, auth))
            self.nav_btns.append(btn)
            sl.addWidget(btn)

        sl.addStretch()

        bottom_info = QWidget()
        bottom_info.setStyleSheet("background:#fafafa; border-top:1px solid #eee; padding:10px 12px;")
        bil = QVBoxLayout(bottom_info)
        bil.setSpacing(2)

        self.clock_lbl = QLabel("00:00:00")
        self.clock_lbl.setFont(QFont("Consolas", 18, QFont.Bold))
        self.clock_lbl.setStyleSheet("color:#333;")
        self.clock_lbl.setAlignment(Qt.AlignCenter)
        bil.addWidget(self.clock_lbl)

        backend = get_backend_info()
        be_lbl = QLabel(backend["backend"].upper())
        be_lbl.setFont(QFont(FONT_FAMILY, 9))
        be_lbl.setStyleSheet("color:#aaa;")
        be_lbl.setAlignment(Qt.AlignCenter)
        bil.addWidget(be_lbl)

        self.user_count_sidebar = QLabel("注册: 0 人")
        self.user_count_sidebar.setFont(QFont(FONT_FAMILY, 9))
        self.user_count_sidebar.setStyleSheet("color:#aaa;")
        self.user_count_sidebar.setAlignment(Qt.AlignCenter)
        bil.addWidget(self.user_count_sidebar)

        sl.addWidget(bottom_info)
        outer.addWidget(sidebar)

        self.stack = QStackedWidget()
        self.stack.setStyleSheet("background:#fff;")

        self._punch_page = PunchPage()
        self._user_page = UserPage()
        self._records_page = RecordsPage()
        self._settings_page = SettingsPage()

        self.stack.addWidget(self._punch_page)
        self.stack.addWidget(self._user_page)
        self.stack.addWidget(self._records_page)
        self.stack.addWidget(self._settings_page)

        outer.addWidget(self.stack, 1)

        self.sb = QStatusBar()
        self.sb.setFont(QFont(FONT_FAMILY, 10))
        self.sb.setStyleSheet("QStatusBar { background:#fafafa; border-top:1px solid #eee; color:#666; }")
        self.setStatusBar(self.sb)
        self.sb.showMessage("就绪 — 点击「人脸打卡」开始识别")

    def init(self, recognizer, attendance_mgr):
        self._punch_page.init(recognizer, attendance_mgr)
        self._user_page.init(recognizer)
        self._records_page.init(recognizer, attendance_mgr)
        self._settings_page.init(recognizer)

        self._refresh_all()
        self.sb.showMessage("模型已加载 | 后端: {} | 注册: {} 人".format(
            recognizer._backend.upper(), recognizer.database.get_user_count()))

    def _try_nav(self, idx, needs_auth):
        if needs_auth and not self._admin_authenticated:
            dlg = AdminAuthDialog(self)
            if dlg.exec_() != QDialog.Accepted or not dlg.is_verified():
                return
            self._admin_authenticated = True
            self._settings_page.append_log("管理员验证通过")
        self._nav_to(idx)

    def _nav_to(self, idx):
        self.stack.setCurrentIndex(idx)
        for i, btn in enumerate(self.nav_btns):
            btn.setProperty("active", i == idx)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if idx == 1:
            self._user_page.refresh()
        elif idx == 2:
            self._records_page.refresh()

    def _refresh_all(self):
        if self._punch_page and hasattr(self._punch_page, '_rec') and self._punch_page._rec:
            self._punch_page._rec.database.reload_features()
            self.user_count_sidebar.setText("注册: {} 人".format(
                self._punch_page._rec.database.get_user_count()))

    def _update_clock(self):
        self.clock_lbl.setText(datetime.now().strftime("%H:%M:%S"))

    def closeEvent(self, e):
        self._clock_timer.stop()
        self._refresh_timer.stop()
        if self._punch_page:
            self._punch_page.stop()
        if hasattr(self._punch_page, '_rec') and self._punch_page._rec:
            self._punch_page._rec.release()
        e.accept()


# ═══════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════

def main():
    from src.recognizer import FaceRecognizer
    from src.attendance import AttendanceManager

    recognizer = FaceRecognizer()
    recognizer.init()

    att_mgr = AttendanceManager(recognizer.database)

    app = QApplication(sys.argv)
    app.setFont(QFont(FONT_FAMILY, 11))

    window = MainWindow()
    window.init(recognizer, att_mgr)
    window.show()
    sys.exit(app.exec_())
