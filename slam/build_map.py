"""SLAM 建图脚本。

启动 slam_toolbox → 驱动机器人探索 turtlebot3_world → 保存地图。

用法:
    export TURTLEBOT3_MODEL=burger
    python3 slam/build_map.py
"""

import os
import sys
import time
import rclpy
from rclpy.node import Node


def main():
    rclpy.init()
    node = Node("build_map")

    # ---- 1. 启动 slam_toolbox ----
    from slam.conftest import SlamInstance
    slam = SlamInstance()
    print("[1/4] 启动 slam_toolbox ...")
    slam.start()
    time.sleep(5)

    # ---- 2. 等 SLAM 就绪 ----
    from slam.conftest import wait_for_slam_ready
    print("[2/4] 等待 SLAM 就绪 (可能需要 30s) ...")
    wait_for_slam_ready(node, timeout=90.0)
    print("       SLAM 就绪，开始探索建图")

    # ---- 3. 探索建图 ----
    from slam.conftest import drive_robot_square, drive_robot_figure8
    print("[3/4] 探索建图 ...")

    # 走矩形
    print("       走矩形路径 ...")
    drive_robot_square(node, side_duration=3.0)
    time.sleep(2.0)

    # 走 8 字形（回环）
    print("       走 8 字形路径 ...")
    for _ in range(2):
        drive_robot_figure8(node, segment_duration=2.5)
        time.sleep(1.0)

    # 多走一圈矩形
    print("       再走矩形路径 ...")
    drive_robot_square(node, side_duration=3.0)
    time.sleep(3.0)

    # ---- 4. 保存地图 ----
    from slam.conftest import save_map
    maps_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "maps"
    )
    print(f"[4/4] 保存地图到 {maps_dir}/turtlebot3_custom_map ...")
    yaml_path = save_map(node, maps_dir, map_name="turtlebot3_custom_map")
    print(f"       保存成功: {yaml_path}")

    # ---- 清理 ----
    slam.stop()
    node.destroy_node()
    rclpy.shutdown()
    print("完成。")


if __name__ == "__main__":
    main()
