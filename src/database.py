"""
人脸特征数据库管理（SQLite + pickle 混合存储）
- SQLite: 用户元数据、打卡记录、管理员账户
- pickle: 人脸特征向量（numpy 数组，高性能存取）

表结构：
  users:            用户基本信息
  attendance_records: 打卡记录
  admin_users:      管理员账户
"""

import os
import pickle
import sqlite3
import hashlib
import numpy as np
from datetime import datetime, timedelta
from threading import Lock

from src.config import DATABASE_PATH, SQLITE_DB_PATH


class FaceDatabase:
    """
    人脸特征数据库

    混合存储：
      - 人脸特征向量 → pickle 文件（高速 numpy 序列化）
      - 用户信息、打卡记录、管理员 → SQLite

    数据结构：
        pickle: {
            "user_id": np.ndarray (512,), ...
        }

    使用方式：
        db = FaceDatabase()
        db.register("张三", feature_vector, department="技术部")
        name, user_id, similarity = db.query(feature_vector)[0]
        db.save()
    """

    def __init__(self, db_path=None, sqlite_path=None, auto_reload=True):
        self.db_path = db_path or DATABASE_PATH
        self.sqlite_path = sqlite_path or SQLITE_DB_PATH
        self._features = {}    # {user_id: np.ndarray}
        self._auto_id = 0
        self._lock = Lock()
        self._features_mtime = 0       # pickle 文件最后修改时间
        self._auto_reload = auto_reload  # 是否启用自动热重载
        self._last_reload_check = 0.0   # 上次检查时间（避免高频 IO）

        self._init_sqlite()
        self._load_features()

    # ============================================================
    # SQLite 初始化
    # ============================================================
    def _init_sqlite(self):
        db_dir = os.path.dirname(self.sqlite_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)

        self._conn = sqlite3.connect(self.sqlite_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     TEXT UNIQUE NOT NULL,
                name        TEXT NOT NULL,
                department  TEXT DEFAULT '',
                phone       TEXT DEFAULT '',
                email       TEXT DEFAULT '',
                registered_at TEXT DEFAULT (datetime('now','localtime')),
                updated_at  TEXT DEFAULT (datetime('now','localtime')),
                is_active   INTEGER DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS attendance_records (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id         TEXT NOT NULL,
                name            TEXT NOT NULL,
                department      TEXT DEFAULT '',
                punch_type      TEXT NOT NULL DEFAULT 'check_in',
                punch_time      TEXT DEFAULT (datetime('now','localtime')),
                device_id       TEXT DEFAULT 'DEVICE-001',
                face_similarity REAL DEFAULT 0.0,
                punch_method    TEXT DEFAULT 'face',
                created_at      TEXT DEFAULT (datetime('now','localtime'))
            );

            CREATE INDEX IF NOT EXISTS idx_attendance_user_id
                ON attendance_records(user_id);
            CREATE INDEX IF NOT EXISTS idx_attendance_punch_time
                ON attendance_records(punch_time);
            CREATE INDEX IF NOT EXISTS idx_attendance_date
                ON attendance_records(date(punch_time));

            CREATE TABLE IF NOT EXISTS admin_users (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                username    TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role        TEXT DEFAULT 'admin',
                is_active   INTEGER DEFAULT 1,
                created_at  TEXT DEFAULT (datetime('now','localtime'))
            );
        """)
        self._conn.commit()

        # 创建默认管理员（如果不存在）
        self._ensure_default_admin()

    def _ensure_default_admin(self):
        row = self._conn.execute(
            "SELECT id FROM admin_users WHERE username = ?", ("admin",)
        ).fetchone()
        if not row:
            self._conn.execute(
                "INSERT INTO admin_users (username, password_hash, role) VALUES (?, ?, ?)",
                ("admin", self._hash_password("admin123"), "superadmin")
            )
            self._conn.commit()

    # ============================================================
    # 特征向量序列化（pickle）
    # ============================================================
    def _load_features(self):
        if not os.path.exists(self.db_path):
            self._features = {}
            self._features_mtime = 0
            return

        try:
            self._features_mtime = os.path.getmtime(self.db_path)
            with open(self.db_path, 'rb') as f:
                saved = pickle.load(f)
            self._features = saved.get("features", {})
            self._auto_id = saved.get("auto_id", 0)
            # 如果是从旧格式迁移
            if "data" in saved and not self._features:
                self._features = {
                    uid: info["feature"]
                    for uid, info in saved.get("data", {}).items()
                    if "feature" in info
                }
                self._auto_id = saved.get("auto_id", 0)
            print("[Database] 已加载 {} 个用户特征".format(len(self._features)))
        except Exception as e:
            print("[Database] 特征文件加载失败: {}，使用空库".format(e))
            self._features = {}
            self._features_mtime = 0

    def _check_features_reload(self, throttled=True):
        """检测 pickle 文件是否被外部修改，自动热重载特征向量
        Args:
            throttled: True 时每 3 秒最多检查一次，避免高频 IO
        """
        if not self._auto_reload:
            return False

        import time as _time
        if throttled:
            now = _time.time()
            if now - self._last_reload_check < 3.0:
                return False
            self._last_reload_check = now

        try:
            current_mtime = os.path.getmtime(self.db_path)
        except OSError:
            return False

        if current_mtime > self._features_mtime + 0.1:
            print("[Database] 检测到特征文件变更，自动热重载...")
            self._load_features()
            return True
        return False

    def reload_features(self):
        """强制重载特征向量（供外部主动调用）"""
        print("[Database] 手动触发特征重载...")
        self._load_features()
        return len(self._features)

    def _save_features(self):
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)

        with open(self.db_path, 'wb') as f:
            pickle.dump({
                "features": self._features,
                "auto_id": self._auto_id,
                "version": "2.0",
                "saved_at": datetime.now().isoformat(),
            }, f)

        # 更新本地 mtime，避免自身写入触发误检测
        try:
            self._features_mtime = os.path.getmtime(self.db_path)
        except OSError:
            pass

    # ============================================================
    # 密码工具
    # ============================================================
    @staticmethod
    def _hash_password(password):
        return hashlib.sha256(password.encode()).hexdigest()

    # ============================================================
    # 用户管理 — 增删改查
    # ============================================================
    def register(self, name, feature, department="", phone="", email="", image_path=None, extra=None):
        """
        注册新用户

        Args:
            name: 姓名
            feature: 512维归一化特征向量
            department: 部门
            phone: 电话
            email: 邮箱
            image_path: 头像路径
            extra: 扩展字段（保留兼容）

        Returns:
            str: user_id
        """
        feature = np.array(feature, dtype=np.float32).flatten()
        norm = np.linalg.norm(feature)
        if norm > 0:
            feature = feature / norm

        with self._lock:
            self._auto_id += 1
            user_id = "U{:04d}".format(self._auto_id)

            self._features[user_id] = feature

            try:
                self._conn.execute(
                    """INSERT INTO users (user_id, name, department, phone, email)
                       VALUES (?, ?, ?, ?, ?)""",
                    (user_id, name, department, phone, email)
                )
                self._conn.commit()
            except sqlite3.IntegrityError:
                # user_id 冲突，重试
                self._auto_id += 1
                user_id = "U{:04d}".format(self._auto_id)
                self._features[user_id] = feature
                self._conn.execute(
                    """INSERT INTO users (user_id, name, department, phone, email)
                       VALUES (?, ?, ?, ?, ?)""",
                    (user_id, name, department, phone, email)
                )
                self._conn.commit()

            self._save_features()

        print("[Database] 注册成功: {} (ID: {}, 部门: {})".format(name, user_id, department))
        return user_id

    def update_user(self, user_id, name=None, department=None, phone=None, email=None, feature=None):
        """更新用户信息"""
        with self._lock:
            if user_id not in self._features and feature is None:
                raise KeyError("用户 {} 不存在".format(user_id))

            if feature is not None:
                feature = np.array(feature, dtype=np.float32).flatten()
                norm = np.linalg.norm(feature)
                if norm > 0:
                    feature = feature / norm
                self._features[user_id] = feature
                self._save_features()

            updates = ["updated_at = datetime('now','localtime')"]
            params = []
            if name is not None:
                updates.append("name = ?")
                params.append(name)
            if department is not None:
                updates.append("department = ?")
                params.append(department)
            if phone is not None:
                updates.append("phone = ?")
                params.append(phone)
            if email is not None:
                updates.append("email = ?")
                params.append(email)
            params.append(user_id)

            self._conn.execute(
                "UPDATE users SET {} WHERE user_id = ?".format(", ".join(updates)),
                params
            )
            self._conn.commit()

    def delete(self, user_id):
        """删除用户"""
        with self._lock:
            if user_id in self._features:
                del self._features[user_id]
                self._save_features()

            self._conn.execute(
                "UPDATE users SET is_active = 0, updated_at = datetime('now','localtime') WHERE user_id = ?",
                (user_id,)
            )
            self._conn.commit()

        print("[Database] 已删除用户: {}".format(user_id))

    def query(self, feature, threshold=0.65, return_top_k=1):
        """
        特征匹配查询

        Returns:
            list of (name, user_id, similarity): 按相似度降序
        """
        self._check_features_reload(throttled=True)

        if not self._features:
            return []

        feature = np.array(feature, dtype=np.float32).flatten()

        results = []
        with self._lock:
            for user_id, stored_feature in self._features.items():
                # 确认用户未被禁用
                row = self._conn.execute(
                    "SELECT name, is_active FROM users WHERE user_id = ?",
                    (user_id,)
                ).fetchone()
                if not row or not row["is_active"]:
                    continue

                similarity = float(np.dot(feature, stored_feature))
                if similarity >= threshold:
                    results.append((row["name"], user_id, similarity))

        results.sort(key=lambda x: x[2], reverse=True)
        return results[:return_top_k]

    def get_user_count(self):
        self._check_features_reload(throttled=True)
        return len(self._features)

    def get_all_users(self):
        """获取所有活跃用户列表"""
        rows = self._conn.execute(
            "SELECT user_id, name, department, phone, email, registered_at, is_active "
            "FROM users WHERE is_active = 1 ORDER BY registered_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_user_info(self, user_id):
        """获取用户详细信息"""
        row = self._conn.execute(
            "SELECT * FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        if row:
            info = dict(row)
            info["has_feature"] = user_id in self._features
            return info
        return None

    def get_user_by_name(self, name):
        row = self._conn.execute(
            "SELECT * FROM users WHERE name = ? AND is_active = 1", (name,)
        ).fetchone()
        return dict(row) if row else None

    # ============================================================
    # 打卡记录管理
    # ============================================================
    def add_attendance_record(self, user_id, name, department="", punch_type="check_in",
                               device_id="DEVICE-001", face_similarity=0.0):
        """
        添加打卡记录

        Returns:
            dict: 打卡记录
        """
        with self._lock:
            cur = self._conn.execute(
                """INSERT INTO attendance_records
                   (user_id, name, department, punch_type, device_id, face_similarity)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (user_id, name, department, punch_type, device_id, face_similarity)
            )
            self._conn.commit()
            record_id = cur.lastrowid

        return self.get_attendance_by_id(record_id)

    def get_last_punch(self, user_id):
        """获取用户最近一次打卡记录"""
        row = self._conn.execute(
            "SELECT * FROM attendance_records WHERE user_id = ? "
            "ORDER BY punch_time DESC LIMIT 1",
            (user_id,)
        ).fetchone()
        return dict(row) if row else None

    def check_duplicate_punch(self, user_id, minutes=1):
        """
        检查是否在 N 分钟内重复打卡

        Returns:
            bool: True 表示重复
        """
        cutoff = (datetime.now() - timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M:%S")
        row = self._conn.execute(
            "SELECT id FROM attendance_records WHERE user_id = ? AND punch_time >= ? "
            "ORDER BY punch_time DESC LIMIT 1",
            (user_id, cutoff)
        ).fetchone()
        return row is not None

    def get_attendance_by_id(self, record_id):
        row = self._conn.execute(
            "SELECT * FROM attendance_records WHERE id = ?", (record_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_attendance_records(self, date_from=None, date_to=None, user_id=None,
                                department=None, punch_type=None, limit=100, offset=0):
        """查询打卡记录（支持多条件筛选）"""
        conditions = []
        params = []

        if date_from:
            conditions.append("punch_time >= ?")
            params.append(date_from)
        if date_to:
            conditions.append("punch_time <= ?")
            params.append(date_to)
        if user_id:
            conditions.append("user_id = ?")
            params.append(user_id)
        if department:
            conditions.append("department = ?")
            params.append(department)
        if punch_type:
            conditions.append("punch_type = ?")
            params.append(punch_type)

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        query = ("SELECT * FROM attendance_records {} "
                 "ORDER BY punch_time DESC LIMIT ? OFFSET ?").format(where)
        params.extend([limit, offset])

        rows = self._conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def count_attendance_records(self, date_from=None, date_to=None, user_id=None,
                                  department=None, punch_type=None):
        """统计打卡记录数"""
        conditions = []
        params = []

        if date_from:
            conditions.append("punch_time >= ?")
            params.append(date_from)
        if date_to:
            conditions.append("punch_time <= ?")
            params.append(date_to)
        if user_id:
            conditions.append("user_id = ?")
            params.append(user_id)
        if department:
            conditions.append("department = ?")
            params.append(department)
        if punch_type:
            conditions.append("punch_type = ?")
            params.append(punch_type)

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        row = self._conn.execute(
            "SELECT COUNT(*) as cnt FROM attendance_records {}".format(where),
            params
        ).fetchone()
        return row["cnt"] if row else 0

    def get_today_stats(self):
        """获取今日打卡统计"""
        today = datetime.now().strftime("%Y-%m-%d")
        rows = self._conn.execute(
            """SELECT punch_type, COUNT(DISTINCT user_id) as cnt
               FROM attendance_records
               WHERE date(punch_time) = ?
               GROUP BY punch_type""",
            (today,)
        ).fetchall()
        stats = {"check_in": 0, "check_out": 0}
        for r in rows:
            stats[r["punch_type"]] = r["cnt"]
        stats["total_users"] = self.get_user_count()
        stats["date"] = today
        return stats

    def get_today_records(self):
        """获取今日所有打卡记录"""
        today = datetime.now().strftime("%Y-%m-%d")
        rows = self._conn.execute(
            "SELECT * FROM attendance_records WHERE date(punch_time) = ? "
            "ORDER BY punch_time DESC",
            (today,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_user_attendance_stats(self, user_id, date_from=None, date_to=None):
        """获取单个用户打卡统计"""
        conditions = ["user_id = ?"]
        params = [user_id]
        if date_from:
            conditions.append("punch_time >= ?")
            params.append(date_from)
        if date_to:
            conditions.append("punch_time <= ?")
            params.append(date_to)

        where = "WHERE " + " AND ".join(conditions)
        rows = self._conn.execute(
            "SELECT punch_type, COUNT(*) as cnt FROM attendance_records {} "
            "GROUP BY punch_type".format(where),
            params
        ).fetchall()
        return {r["punch_type"]: r["cnt"] for r in rows}

    def export_records(self, date_from=None, date_to=None, department=None):
        """导出打卡记录（供 Excel 导出使用）"""
        conditions = []
        params = []
        if date_from:
            conditions.append("punch_time >= ?")
            params.append(date_from)
        if date_to:
            conditions.append("punch_time <= ?")
            params.append(date_to)
        if department:
            conditions.append("department = ?")
            params.append(department)

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        rows = self._conn.execute(
            "SELECT * FROM attendance_records {} ORDER BY punch_time ASC".format(where),
            params
        ).fetchall()
        return [dict(r) for r in rows]

    # ============================================================
    # 管理员管理
    # ============================================================
    def admin_login(self, username, password):
        """管理员登录验证"""
        row = self._conn.execute(
            "SELECT * FROM admin_users WHERE username = ? AND is_active = 1",
            (username,)
        ).fetchone()
        if row and row["password_hash"] == self._hash_password(password):
            return {"id": row["id"], "username": row["username"], "role": row["role"]}
        return None

    def admin_change_password(self, username, old_password, new_password):
        """修改管理员密码"""
        admin = self.admin_login(username, old_password)
        if not admin:
            return False, "原密码错误"
        self._conn.execute(
            "UPDATE admin_users SET password_hash = ? WHERE username = ?",
            (self._hash_password(new_password), username)
        )
        self._conn.commit()
        return True, "密码修改成功"

    def admin_list(self):
        rows = self._conn.execute(
            "SELECT id, username, role, is_active, created_at FROM admin_users"
        ).fetchall()
        return [dict(r) for r in rows]

    def admin_create(self, username, password, role="admin"):
        try:
            self._conn.execute(
                "INSERT INTO admin_users (username, password_hash, role) VALUES (?, ?, ?)",
                (username, self._hash_password(password), role)
            )
            self._conn.commit()
            return True, "创建成功"
        except sqlite3.IntegrityError:
            return False, "用户名已存在"

    def admin_delete(self, username):
        if username == "admin":
            return False, "不能删除超级管理员"
        self._conn.execute("DELETE FROM admin_users WHERE username = ?", (username,))
        self._conn.commit()
        return True, "删除成功"

    # ============================================================
    # 通用
    # ============================================================
    def save(self):
        """保存特征向量"""
        self._save_features()
        print("[Database] 已保存 {} 个用户特征".format(len(self._features)))

    def load(self):
        """加载特征向量（init 已调用）"""
        pass

    def __len__(self):
        return len(self._features)

    def __del__(self):
        if hasattr(self, '_conn') and self._conn:
            self._conn.close()
