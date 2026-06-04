"""
打卡记录蓝图

路由:
  GET  /records         打卡记录页（分页 + 多条件筛选）
  GET  /records/export  Excel 导出
"""

import io
from datetime import datetime

from flask import Blueprint, render_template, request, session, send_file

from admin.auth import login_required, get_db, get_company


records_bp = Blueprint("records", __name__)


@records_bp.route("/records")
@login_required
def records():
    db = get_db()
    db.reload_features()

    page = request.args.get("page", 1, type=int)
    per_page = request.args.get("per_page", 50, type=int)
    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    user_id = request.args.get("user_id", "").strip()
    department = request.args.get("department", "").strip()
    punch_type = request.args.get("punch_type", "").strip()

    # 默认今天
    if not date_from and not date_to:
        date_from = datetime.now().strftime("%Y-%m-%d") + " 00:00:00"
        date_to = datetime.now().strftime("%Y-%m-%d") + " 23:59:59"

    offset = (page - 1) * per_page
    records_list = db.get_attendance_records(
        date_from=date_from or None,
        date_to=date_to or None,
        user_id=user_id or None,
        department=department or None,
        punch_type=punch_type or None,
        limit=per_page, offset=offset,
    )
    total = db.count_attendance_records(
        date_from=date_from or None,
        date_to=date_to or None,
        user_id=user_id or None,
        department=department or None,
        punch_type=punch_type or None,
    )
    total_pages = max(1, (total + per_page - 1) // per_page)

    check_in_count = db.count_attendance_records(
        date_from=date_from or None, date_to=date_to or None,
        punch_type="check_in",
    )
    check_out_count = db.count_attendance_records(
        date_from=date_from or None, date_to=date_to or None,
        punch_type="check_out",
    )

    dept_rows = db._conn.execute(
        "SELECT DISTINCT department FROM users "
        "WHERE is_active=1 AND department != '' ORDER BY department"
    ).fetchall()

    user_rows = db._conn.execute(
        "SELECT user_id, name FROM users WHERE is_active=1 ORDER BY name"
    ).fetchall()

    return render_template("records.html",
        records=records_list, page=page, total_pages=total_pages,
        total=total, per_page=per_page,
        date_from=date_from, date_to=date_to,
        user_id=user_id, department=department, punch_type=punch_type,
        check_in_count=check_in_count, check_out_count=check_out_count,
        departments=[dict(r) for r in dept_rows],
        user_list=[dict(r) for r in user_rows],
        admin=session["admin"], company=get_company(),
    )


@records_bp.route("/records/export")
@login_required
def export_records():
    db = get_db()
    db.reload_features()

    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    department = request.args.get("department", "").strip()

    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
    except ImportError:
        return "请安装 openpyxl: pip install openpyxl", 500

    data = db.export_records(
        date_from=date_from or None,
        date_to=date_to or None,
        department=department or None,
    )

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "打卡记录"

    headers = ["序号", "用户ID", "姓名", "部门", "打卡类型", "打卡时间",
               "设备ID", "人脸相似度", "打卡方式"]
    header_font = Font(bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill(start_color="2d3436", end_color="2d3436", fill_type="solid")
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )

    for col, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center")
        cell.border = thin_border

    for i, r in enumerate(data, 2):
        punch_type_label = "签到" if r.get("punch_type") == "check_in" else "签退"
        vals = [
            i - 1, r.get("user_id", ""), r.get("name", ""),
            r.get("department", ""), punch_type_label,
            r.get("punch_time", ""), r.get("device_id", ""),
            round(r.get("face_similarity", 0) * 100, 1),
            r.get("punch_method", "face"),
        ]
        for col, val in enumerate(vals, 1):
            cell = ws.cell(row=i, column=col, value=val)
            cell.border = thin_border
            cell.alignment = Alignment(horizontal="center" if col != 6 else "left")

    widths = [8, 12, 12, 12, 10, 22, 14, 12, 12]
    for col, w in enumerate(widths, 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = w

    output = io.BytesIO()
    wb.save(output)
    output.seek(0)

    filename = "attendance_{}.xlsx".format(datetime.now().strftime("%Y%m%d_%H%M%S"))
    return send_file(
        output,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True, download_name=filename,
    )
