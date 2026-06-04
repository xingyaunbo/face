"""
智能门禁打卡系统 - Flask 管理后台
应用工厂 + 入口

模块结构:
  admin/
    auth.py               认证（登录/登出 + login_required 装饰器）
    routes_dashboard.py   仪表盘
    routes_users.py       用户管理
    routes_records.py     打卡记录
    routes_settings.py    系统设置
    routes_api.py         通用 API
    templates/            Jinja2 模板

启动:
  python -m admin.app
  python admin/app.py
  python scripts/run_admin.py
"""

import os
import sys
from datetime import timedelta

from flask import Flask

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.database import FaceDatabase
from src.config import (
    FLASK_HOST, FLASK_PORT, FLASK_SECRET_KEY,
    SESSION_LIFETIME_MINUTES, COMPANY_NAME,
)


def create_app():
    """Flask 应用工厂"""
    app = Flask(__name__, template_folder="templates")
    app.secret_key = FLASK_SECRET_KEY
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(minutes=SESSION_LIFETIME_MINUTES)

    # ── 全局错误日志 ──
    @app.errorhandler(500)
    def internal_error(e):
        import traceback
        traceback.print_exc()
        return "<h1>500 Internal Server Error</h1><pre>{}</pre>".format(
            traceback.format_exc()), 500

    # ── 上下文处理器：确保所有模板都能访问 admin ──
    @app.context_processor
    def inject_admin():
        from flask import session
        return {"admin": session.get("admin", None)}

    # ── 单例数据库（所有蓝图共享） ──
    db = FaceDatabase()
    app.config["_DB"] = db

    # ── 注入到 auth 模块 ──
    from admin import auth
    auth.init_db(db)
    auth.init_company(COMPANY_NAME)

    # ── 注册蓝图 ──
    from admin.routes_dashboard import dashboard_bp
    from admin.routes_users import users_bp
    from admin.routes_records import records_bp
    from admin.routes_settings import settings_bp
    from admin.routes_api import api_bp

    app.register_blueprint(auth.auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(users_bp)
    app.register_blueprint(records_bp)
    app.register_blueprint(settings_bp)
    app.register_blueprint(api_bp)

    return app


def run_server(host=None, port=None, debug=False):
    """启动 Flask 管理后台"""
    app = create_app()
    h = host or FLASK_HOST
    p = port or FLASK_PORT
    print("=" * 50)
    print("  智能门禁打卡系统 - 管理后台")
    print("  地址: http://{}:{}".format(h, p))
    print("  默认管理员: admin / admin123")
    print("=" * 50)
    app.run(host=h, port=p, debug=debug, threaded=True)


if __name__ == "__main__":
    run_server(debug=False)
