"""
系统设置蓝图

路由:
  GET  /settings                       设置页面
  POST /api/settings/password          修改密码 (JSON)
  POST /api/settings/admins            创建管理员 (JSON, 仅 superadmin)
  DELETE /api/settings/admins/<username> 删除管理员 (JSON, 仅 superadmin)
"""

from flask import Blueprint, render_template, request, session, jsonify

from admin.auth import login_required, get_db, get_company


settings_bp = Blueprint("settings", __name__)


@settings_bp.route("/settings")
@login_required
def settings():
    db = get_db()
    admins = db.admin_list()
    return render_template("settings.html",
        admins=admins, admin=session["admin"], company=get_company(),
    )


@settings_bp.route("/api/settings/password", methods=["POST"])
@login_required
def api_change_password():
    db = get_db()
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "message": "无效数据"})

    username = session["admin"]["username"]
    ok, msg = db.admin_change_password(
        username, data.get("old_password", ""), data.get("new_password", ""))
    return jsonify({"success": ok, "message": msg})


@settings_bp.route("/api/settings/admins", methods=["POST"])
@login_required
def api_create_admin():
    if session["admin"].get("role") != "superadmin":
        return jsonify({"success": False, "message": "仅超级管理员可操作"})

    db = get_db()
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "message": "无效数据"})

    ok, msg = db.admin_create(
        data.get("username", ""), data.get("password", ""), data.get("role", "admin"))
    return jsonify({"success": ok, "message": msg})


@settings_bp.route("/api/settings/admins/<username>", methods=["DELETE"])
@login_required
def api_delete_admin(username):
    if session["admin"].get("role") != "superadmin":
        return jsonify({"success": False, "message": "仅超级管理员可操作"})

    db = get_db()
    ok, msg = db.admin_delete(username)
    return jsonify({"success": ok, "message": msg})
