"""
通用 API 蓝图

路由:
  GET /api/stats/today  今日打卡统计 (JSON)
"""

from flask import Blueprint, jsonify

from admin.auth import login_required, get_db


api_bp = Blueprint("api", __name__)


@api_bp.route("/api/stats/today")
@login_required
def api_today_stats():
    db = get_db()
    return jsonify(db.get_today_stats())
