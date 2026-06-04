"""
打卡门禁业务逻辑模块

功能：
  - 自动打卡：检测到已注册人脸 → 根据规则自动签到/签退
  - 防重复：同一人 N 分钟内不重复记录
  - 打卡事件回调：供 GUI 层监听打卡结果
  - 打卡统计

使用方式：
    att = AttendanceManager(database)
    result = att.process_face(user_id, name, department, similarity)
"""

import time
from datetime import datetime
from collections import defaultdict

from src.config import PUNCH_DEDUP_MINUTES, PUNCH_MODE, DEVICE_ID


class AttendanceManager:
    """
    打卡管理器

    自动模式逻辑：
      - 当前无签到记录 → 签到（check_in）
      - 今天已有签到、无签退 → 签退（check_out）
      - 今天签到签退都有 → 签到（开始新周期）

    手工模式逻辑：
      - 需要显式指定 punch_type
    """

    def __init__(self, database):
        self.db = database
        self.mode = PUNCH_MODE
        self.dedup_minutes = PUNCH_DEDUP_MINUTES
        self.device_id = DEVICE_ID

        # 回调
        self._callbacks = []

        # 内存缓存：今日打卡状态 {user_id: {"last_type": "check_in", "last_time": "..."}}
        self._today_status = defaultdict(dict)

    def on_punch(self, callback):
        """注册打卡事件回调 callback(result_dict)"""
        self._callbacks.append(callback)

    def process_face(self, user_id, name, department="", similarity=0.0):
        """
        处理已识别的人脸，自动判断打卡类型并记录

        Args:
            user_id: 用户 ID
            name: 用户姓名
            department: 部门
            similarity: 识别相似度

        Returns:
            dict or None: 打卡成功返回记录，失败/重复返回 None
            {
                "success": True/False,
                "action": "check_in" / "check_out" / "duplicate" / "unknown",
                "record": {...},     # 打卡记录(成功时)
                "message": "...",
                "user_id": "...",
                "name": "...",
                "time": "...",
            }
        """
        # 防重复打卡
        if self.db.check_duplicate_punch(user_id, self.dedup_minutes):
            last = self.db.get_last_punch(user_id)
            last_time = last.get("punch_time", "") if last else ""
            result = {
                "success": False,
                "action": "duplicate",
                "record": None,
                "message": "{} 分钟内已打卡，请勿重复".format(self.dedup_minutes),
                "user_id": user_id,
                "name": name,
                "similarity": similarity,
                "time": datetime.now().strftime("%H:%M:%S"),
                "last_punch_time": last_time,
            }
            self._notify(result)
            return result

        # 判断打卡类型
        if self.mode == "auto":
            punch_type = self._auto_decide(user_id)
        else:
            punch_type = "check_in"  # 手动模式默认签到

        # 记录打卡
        record = self.db.add_attendance_record(
            user_id=user_id,
            name=name,
            department=department,
            punch_type=punch_type,
            device_id=self.device_id,
            face_similarity=round(similarity, 4),
        )

        # 更新缓存
        self._today_status[user_id] = {
            "last_type": punch_type,
            "last_time": record["punch_time"],
        }

        type_label = "签到" if punch_type == "check_in" else "签退"
        result = {
            "success": True,
            "action": punch_type,
            "record": record,
            "message": "{}「{}」{}成功".format(type_label, name, type_label),
            "user_id": user_id,
            "name": name,
            "department": department,
            "similarity": similarity,
            "time": record["punch_time"],
        }

        self._notify(result)
        print("[Attendance] {} {} - {} (相似度: {:.2f})".format(
            type_label, name, record["punch_time"], similarity))

        return result

    def manual_punch(self, user_id, name, department, punch_type, similarity=0.0):
        """手工打卡（指定签到/签退）"""
        if self.db.check_duplicate_punch(user_id, self.dedup_minutes):
            return {
                "success": False,
                "action": "duplicate",
                "message": "{} 分钟内已打卡".format(self.dedup_minutes),
            }

        record = self.db.add_attendance_record(
            user_id=user_id, name=name, department=department,
            punch_type=punch_type, device_id=self.device_id,
            face_similarity=round(similarity, 4),
        )

        type_label = "签到" if punch_type == "check_in" else "签退"
        result = {
            "success": True,
            "action": punch_type,
            "record": record,
            "message": "{}「{}」{}成功".format(type_label, name, type_label),
            "user_id": user_id, "name": name, "department": department,
            "similarity": similarity, "time": record["punch_time"],
        }
        self._notify(result)
        return result

    def _auto_decide(self, user_id):
        """自动判断签到还是签退"""
        cached = self._today_status.get(user_id, {})
        if not cached:
            # 从数据库读取今日最后一次打卡
            last = self.db.get_last_punch(user_id)
            if last and self._is_today(last.get("punch_time", "")):
                if last["punch_type"] == "check_in":
                    return "check_out"
                else:
                    return "check_in"
            else:
                last_date = last.get("punch_time", "") if last else ""
                if last and self._is_today(last_date) and last["punch_type"] == "check_in":
                    return "check_out"
                return "check_in"

        if cached.get("last_type") == "check_in":
            return "check_out"
        else:
            return "check_in"

    def _is_today(self, time_str):
        """判断时间字符串是否为今天"""
        if not time_str:
            return False
        today = datetime.now().strftime("%Y-%m-%d")
        return time_str[:10] == today

    def _notify(self, result):
        for cb in self._callbacks:
            try:
                cb(result)
            except Exception as e:
                print("[Attendance] 回调异常: {}".format(e))

    def get_today_stats(self):
        return self.db.get_today_stats()

    def get_today_records(self):
        return self.db.get_today_records()

    def get_records(self, date_from=None, date_to=None, user_id=None,
                    department=None, punch_type=None, limit=100, offset=0):
        return self.db.get_attendance_records(
            date_from=date_from, date_to=date_to, user_id=user_id,
            department=department, punch_type=punch_type,
            limit=limit, offset=offset,
        )
