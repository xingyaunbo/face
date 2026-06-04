"""
用户管理蓝图

路由:
  GET  /users                用户列表页
  GET  /api/users/<user_id>  获取用户详情 (JSON)
  PUT  /api/users/<user_id>  更新用户信息 (JSON)
  DELETE /api/users/<user_id> 删除用户 (JSON)
"""

from flask import Blueprint, render_template, request, session, jsonify

from admin.auth import login_required, get_db, get_company


users_bp = Blueprint("users", __name__)


@users_bp.route("/users")
@login_required
def users():
    db = get_db()
    db.reload_features()
    search = request.args.get("search", "").strip()
    all_users = db.get_all_users()

    if search:
        all_users = [u for u in all_users
                     if search.lower() in u.get("name", "").lower()
                     or search.lower() in u.get("user_id", "").lower()
                     or search.lower() in u.get("department", "").lower()]

    return render_template("users.html",
        users=all_users, search=search,
        admin=session["admin"], company=get_company(),
    )


@users_bp.route("/api/users/<user_id>", methods=["GET"])
@login_required
def api_get_user(user_id):
    db = get_db()
    db.reload_features()
    info = db.get_user_info(user_id)
    if info:
        return jsonify({"success": True, "data": info})
    return jsonify({"success": False, "message": "用户不存在"})


@users_bp.route("/api/users/<user_id>", methods=["PUT"])
@login_required
def api_update_user(user_id):
    db = get_db()
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "message": "无效数据"})

    db.update_user(
        user_id,
        name=data.get("name"),
        department=data.get("department"),
        phone=data.get("phone"),
        email=data.get("email"),
    )
    return jsonify({"success": True, "message": "更新成功"})


@users_bp.route("/api/users/<user_id>", methods=["DELETE"])
@login_required
def api_delete_user(user_id):
    db = get_db()
    db.delete(user_id)
    return jsonify({"success": True, "message": "删除成功"})
