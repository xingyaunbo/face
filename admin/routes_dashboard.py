"""
仪表盘蓝图

路由:
  GET  /dashboard   主仪表盘页面
"""

from datetime import datetime, timedelta

from flask import Blueprint, render_template, session

from admin.auth import login_required, get_db, get_company


dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/dashboard")
@login_required
def dashboard():
    db = get_db()
    db.reload_features()

    stats = db.get_today_stats()

    # 最近 7 天趋势
    trend = []
    for i in range(6, -1, -1):
        d = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
        rows = db._conn.execute(
            """SELECT punch_type, COUNT(DISTINCT user_id) as cnt
               FROM attendance_records WHERE date(punch_time) = ?
               GROUP BY punch_type""", (d,)
        ).fetchall()
        day = {"date": d, "check_in": 0, "check_out": 0}
        for r in rows:
            day[r["punch_type"]] = r["cnt"]
        trend.append(day)

    # 部门分布
    dept_rows = db._conn.execute(
        "SELECT department, COUNT(*) as cnt FROM users "
        "WHERE is_active=1 GROUP BY department ORDER BY cnt DESC"
    ).fetchall()

    # 今日最新
    latest = db.get_today_records()[:10]

    return render_template("dashboard.html",
        stats=stats, trend=trend,
        dept_stats=[dict(r) for r in dept_rows],
        latest=latest, admin=session["admin"],
        company=get_company(),
        today=datetime.now().strftime("%Y-%m-%d"),
    )
