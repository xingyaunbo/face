"""
认证模块 — 登录/登出路由 + login_required 装饰器

使用方式:
    from admin.auth import login_required, auth_bp
    app.register_blueprint(auth_bp)
"""

from functools import wraps

from flask import (
    Blueprint, render_template, request, redirect,
    url_for, session,
)


auth_bp = Blueprint("auth", __name__)


def login_required(f):
    """Session 认证装饰器"""
    @wraps(f)
    def decorated(*args, **kwargs):
        if "admin" not in session:
            return redirect(url_for("auth.login"))
        return f(*args, **kwargs)
    return decorated


# ── 依赖注入：db 实例由 app 工厂设置 ──────────────────────────
_db = None


def init_db(database):
    global _db
    _db = database


def get_db():
    return _db


# ── 辅助：获取公司名称 ────────────────────────────────────────
_company = "智能门禁系统"


def init_company(name):
    global _company
    _company = name


def get_company():
    return _company


# ── 路由 ──────────────────────────────────────────────────────
@auth_bp.route("/")
def index():
    if "admin" in session:
        return redirect(url_for("dashboard.dashboard"))
    return redirect(url_for("auth.login"))


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        admin_info = get_db().admin_login(username, password)
        if admin_info:
            session["admin"] = admin_info
            session.permanent = True
            return redirect(url_for("dashboard.dashboard"))
        else:
            error = "用户名或密码错误"
    return render_template("login.html", error=error, company=get_company(), admin=None)


@auth_bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))
