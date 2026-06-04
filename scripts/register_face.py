#!/usr/bin/env python3
"""
人脸注册脚本
从图像文件注册人脸到数据库
"""

import os
import sys
import argparse
import cv2

# 添加项目根目录到 sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recognizer import FaceRecognizer


def main():
    parser = argparse.ArgumentParser(
        description="RK3576 人脸注册工具 - 从图像文件注册人脸"
    )
    parser.add_argument(
        "image", type=str,
        help="包含人脸的图像文件路径"
    )
    parser.add_argument(
        "-n", "--name", type=str, required=True,
        help="人员姓名"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="列出所有已注册用户"
    )
    parser.add_argument(
        "--delete", type=str, metavar="USER_ID",
        help="删除指定用户"
    )

    args = parser.parse_args()

    # ---- 初始化 ----
    print("正在加载 NPU 模型...")
    recognizer = FaceRecognizer()
    recognizer.init()

    try:
        if args.list:
            # 列出所有用户
            users = recognizer.database.get_all_users()
            if not users:
                print("\n数据库为空，暂无注册用户。")
                return

            print("\n" + "=" * 60)
            print(f"  已注册用户 ({len(users)} 人)")
            print("=" * 60)
            for u in users:
                print(f"  ID: {u['user_id']:8s}  姓名: {u['name']}")
                print(f"    注册时间: {u['registered_at']}")
                if u.get('image_path'):
                    print(f"    图像: {u['image_path']}")
                print()
            return

        if args.delete:
            recognizer.database.delete(args.delete)
            recognizer.database.save()
            print(f"用户 {args.delete} 已删除。")
            return

        # ---- 注册 ----
        image_path = args.image
        if not os.path.exists(image_path):
            print(f"错误: 图像文件不存在: {image_path}")
            sys.exit(1)

        img = cv2.imread(image_path)
        if img is None:
            print(f"错误: 无法读取图像文件: {image_path}")
            sys.exit(1)

        print(f"\n图像尺寸: {img.shape[1]}x{img.shape[0]}")
        print(f"注册姓名: {args.name}")

        user_id = recognizer.register_face(args.name, img)

        print(f"\n注册成功！")
        print(f"  用户ID: {user_id}")
        print(f"  姓名:   {args.name}")
        print(f"  数据库: {len(recognizer.database)} 人")

    finally:
        recognizer.print_stats()
        recognizer.release()


if __name__ == "__main__":
    main()
