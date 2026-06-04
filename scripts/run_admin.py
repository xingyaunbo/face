#!/usr/bin/env python3
"""
智能门禁打卡系统 - Web 管理后台启动脚本
启动 Flask 管理后台服务器
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from admin.app import run_server

if __name__ == "__main__":
    port = 5000
    if len(sys.argv) > 1:
        port = int(sys.argv[1])

    print("============================================")
    print("  智能门禁打卡系统 - Web 管理后台")
    print("  默认管理员: admin / admin123")
    print("  访问地址: http://localhost:{}".format(port))
    print("============================================")

    run_server(host="0.0.0.0", port=port, debug=False)
