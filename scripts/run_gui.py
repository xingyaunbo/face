#!/usr/bin/env python3
"""
RK3576 人脸识别系统 GUI 启动脚本
双击运行或在终端执行，启动 PyQt5 图形界面
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.gui import main


if __name__ == "__main__":
    main()
