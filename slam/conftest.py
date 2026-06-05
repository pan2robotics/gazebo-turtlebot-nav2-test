"""SLAM 测试专用 fixtures。

提供 slam_toolbox 生命周期管理和建图辅助工具。
依赖 root conftest.py 中的 ros_node/ros_context fixture。
"""

import os
import time
import math
import subprocess
import signal
import pytest
import rclpy
from typing import Optional


# ============================================================
# SlamInstance — 管理 slam_toolbox 进程
# ============================================================


class SlamInstance:
    """管理 slam_toolbox 进程。

    用法：
        slam = SlamInstance()
        slam.start()
        # ... 运行测试 ...
        slam.stop()
    """

    def __init__(self):
        self._process: Optional[subprocess.Popen] = None

    def start(self) -> None:
        """启动 slam_toolbox online_async 节点。

        启动前先 teleport 机器人到 spawn 位置，防止翻倒/脱位。
        需要 rclpy 已初始化（由 ros_context session fixture 保证）。
        """
        # 创建临时节点用于 teleport
        node = rclpy.create_node("_slam_init_tmp")
        try:
            from nav2.conftest import teleport_robot
            teleport_robot(node, target_x=-2.0, target_y=-0.5, target_yaw=0.0)
        finally:
            node.destroy_node()

        env = os.environ.copy()
        env["TURTLEBOT3_MODEL"] = "burger"

        cmd = [
            "ros2", "launch", "slam_toolbox", "online_async_launch.py",
            "use_sim_time:=true",
        ]

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            preexec_fn=os.setsid,
        )

    def stop(self) -> None:
        """停止 slam_toolbox 并清理所有子进程。"""
        if self._process is not None:
            try:
                os.killpg(os.getpgid(self._process.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(self._process.pid), signal.SIGKILL)
                self._process.wait(timeout=5)
            self._process = None


# ============================================================
# SLAM Fixtures
# ============================================================


@pytest.fixture(scope="session")
def slam_process(ros_context, request):
    """启动 slam_toolbox（仅在 --slam 模式下）。

    session 级别 fixture，所有 SLAM 测试共享同一个 slam_toolbox 实例。
    依赖 ros_context 保证 rclpy 已初始化（teleport 用）。
    """
    slam = SlamInstance()
    slam.start()
    yield slam
    slam.stop()


# ============================================================
# SLAM 辅助工具
# ============================================================


def wait_for_slam_ready(ros_node, timeout: float = 60.0) -> bool:
    """等待 SLAM 就绪：/map topic 有非零尺寸数据且 map->odom TF 存在。

    slam_toolbox 启动后需要：
    1. 收到激光数据才开始建图
    2. 首次建图后发布 /map（初始为 0×0，需要机器人稍微移动触发扩展）
    3. 同时发布 map->odom TF

    Args:
        ros_node: ROS2 节点
        timeout: 最长等待时间

    Returns:
        True 如果就绪

    Raises:
        TimeoutError: 超时未就绪
    """
    from nav_msgs.msg import OccupancyGrid
    from common.topic_monitor import wait_for_topic

    # 阶段 1: 稍微移动机器人，触发 slam_toolbox 扩展初始地图
    # slam_toolbox online_async 的初始 /map 尺寸为 0×0，
    # 需要机器人移动一点点让激光扫描到数据才能扩展地图。
    publish_cmd_vel(ros_node, linear_x=0.05, angular_z=0.0, duration=1.0)
    time.sleep(0.5)

    # 阶段 3: 等 /map 出现且地图尺寸非零
    start = time.time()
    while time.time() - start < timeout:
        try:
            msgs = wait_for_topic(ros_node, "/map", OccupancyGrid,
                                  timeout=5.0, min_messages=1)
            if msgs and msgs[0].info.width > 0 and msgs[0].info.height > 0:
                break
        except TimeoutError:
            pass
        rclpy.spin_once(ros_node, timeout_sec=0.5)
    else:
        raise TimeoutError(f"SLAM 未就绪: /map 未在 {timeout}s 内获得非零尺寸数据。"
                           f"检查 Gazebo 是否在运行且 turtlebot3 激光数据正常。")

    # 阶段 2: 等 map->odom TF（slam_toolbox 在首次建图时发布）
    from common.topic_monitor import get_tf_frames
    start = time.time()
    while time.time() - start < timeout:
        frames = get_tf_frames(ros_node, timeout=5.0)
        normalized = {f.lstrip('/') for f in frames}
        if "map" in normalized:
            return True
        rclpy.spin_once(ros_node, timeout_sec=0.5)

    raise TimeoutError(f"SLAM 未就绪: map->odom TF 未在 {timeout}s 内出现")


def _get_latest_scan(ros_node, timeout: float = 2.0):
    """获取最新激光扫描数据。"""
    from sensor_msgs.msg import LaserScan

    latest = []

    def _cb(msg):
        latest.append(msg)

    sub = ros_node.create_subscription(LaserScan, "/scan", _cb, 10)
    start = time.time()
    while not latest and time.time() - start < timeout:
        rclpy.spin_once(ros_node, timeout_sec=0.1)
    ros_node.destroy_subscription(sub)
    return latest[0] if latest else None


def _min_forward_distance(scan, angle_range: float = 0.5) -> float:
    """返回前方 angle_range 弧度内的最小距离 (m)。"""
    if scan is None:
        return float("inf")
    # 前方 = angle 0 附近
    center_idx = len(scan.ranges) // 2
    half_width = int(angle_range / scan.angle_increment / 2)
    start = max(0, center_idx - half_width)
    end = min(len(scan.ranges), center_idx + half_width)
    values = [r for r in scan.ranges[start:end]
              if scan.range_min <= r <= scan.range_max]
    return min(values) if values else float("inf")


def publish_cmd_vel(ros_node, linear_x: float, angular_z: float,
                     duration: float, rate: float = 10.0,
                     stop_distance: float = 0.25):
    """以固定速率向 /cmd_vel 发布速度指令，激光检测到障碍物自动停止。

    驱动 TurtleBot3 在环境中移动以建立地图。
    前方障碍物距离 < stop_distance 时自动停止，防止碰撞。

    Args:
        ros_node: ROS2 节点
        linear_x: 线速度 (m/s)
        angular_z: 角速度 (rad/s)
        duration: 持续时间 (s)
        rate: 发布频率 (Hz)
        stop_distance: 前方障碍物安全距离 (m)
    """
    from geometry_msgs.msg import Twist

    pub = ros_node.create_publisher(Twist, "/cmd_vel", 10)
    msg = Twist()
    msg.linear.x = linear_x
    msg.angular.z = angular_z

    end = time.time() + duration
    period = 1.0 / rate
    while time.time() < end:
        # 只在前向移动时检查激光（旋转时不需要）
        if linear_x > 0.01:
            scan = _get_latest_scan(ros_node)
            d = _min_forward_distance(scan)
            if d < stop_distance:
                break

        pub.publish(msg)
        rclpy.spin_once(ros_node, timeout_sec=period)

    # 停止
    stop_msg = Twist()
    pub.publish(stop_msg)
    rclpy.spin_once(ros_node, timeout_sec=0.2)
    ros_node.destroy_publisher(pub)


def drive_robot_square(ros_node, side_duration: float = 4.0,
                        linear_speed: float = 0.15, angular_speed: float = 0.5):
    """驱动 TurtleBot3 走一个矩形路径进行建图。

    路径: 前进 → 左转90° → 前进 → 左转90° → 前进 → 左转90° → 前进 → 左转90°
    完成一圈后回到起点附近。

    Args:
        ros_node: ROS2 节点
        side_duration: 每条边的行进时长 (s)
        linear_speed: 前进线速度 (m/s)
        angular_speed: 转弯角速度 (rad/s)
    """
    turn_duration = (math.pi / 2) / angular_speed  # 90° turn

    for i in range(4):
        # 前进
        publish_cmd_vel(ros_node, linear_speed, 0.0, side_duration)
        time.sleep(0.5)  # 暂停让 SLAM 处理数据

        # 左转 90°
        publish_cmd_vel(ros_node, 0.0, angular_speed, turn_duration)
        time.sleep(0.5)


def drive_robot_figure8(ros_node, segment_duration: float = 3.0,
                         linear_speed: float = 0.15, angular_speed: float = 0.5):
    """驱动 TurtleBot3 走一个 8 字形路径进行建图。

    8 字形路径能产生更多回环，有利于 SLAM 优化。

    Args:
        ros_node: ROS2 节点
        segment_duration: 每段弧线的行进时长 (s)
        linear_speed: 前进线速度 (m/s)
        angular_speed: 转弯角速度 (rad/s)
    """
    # 右半圈
    publish_cmd_vel(ros_node, linear_speed, -angular_speed, segment_duration)
    time.sleep(0.3)
    # 左半圈
    publish_cmd_vel(ros_node, linear_speed, angular_speed, segment_duration * 2)
    time.sleep(0.3)
    # 右半圈回来
    publish_cmd_vel(ros_node, linear_speed, -angular_speed, segment_duration)
    time.sleep(0.3)


def save_map(ros_node, output_dir: str, map_name: str = "slam_map",
              timeout: float = 30.0) -> str:
    """调用 nav2_map_server 的 map_saver_cli 保存当前 SLAM 地图。

    这会在指定目录下生成 map.yaml 和 map.pgm 文件。

    Args:
        ros_node: ROS2 节点（仅用于等待服务就绪）
        output_dir: 输出目录
        map_name: 地图文件名（不含扩展名）
        timeout: 等待超时

    Returns:
        保存的 map.yaml 路径

    Raises:
        RuntimeError: 保存失败
    """
    os.makedirs(output_dir, exist_ok=True)
    map_path = os.path.join(output_dir, map_name)

    env = os.environ.copy()
    env["TURTLEBOT3_MODEL"] = "burger"

    result = subprocess.run(
        ["ros2", "run", "nav2_map_server", "map_saver_cli",
         "-f", map_path, "--ros-args", "-p", "use_sim_time:=true"],
        capture_output=True, text=True, timeout=timeout, env=env
    )

    yaml_path = f"{map_path}.yaml"
    if result.returncode != 0 or not os.path.exists(yaml_path):
        raise RuntimeError(f"地图保存失败: {result.stderr.strip()}")

    return yaml_path


def get_map_info(ros_node, timeout: float = 10.0):
    """获取当前 /map 的基本信息。

    Returns:
        dict: {width, height, resolution, origin_x, origin_y, data_size,
               num_free, num_occupied, num_unknown}
        如果超时返回 None
    """
    from nav_msgs.msg import OccupancyGrid
    from common.topic_monitor import wait_for_topic

    try:
        msgs = wait_for_topic(ros_node, "/map", OccupancyGrid,
                              timeout=timeout, min_messages=1)
    except TimeoutError:
        return None

    msg = msgs[0]
    data = msg.data
    num_free = sum(1 for v in data if v == 0)
    num_occupied = sum(1 for v in data if v == 100)
    num_unknown = sum(1 for v in data if v == -1)

    return {
        "width": msg.info.width,
        "height": msg.info.height,
        "resolution": msg.info.resolution,
        "origin_x": msg.info.origin.position.x,
        "origin_y": msg.info.origin.position.y,
        "data_size": len(data),
        "num_free": num_free,
        "num_occupied": num_occupied,
        "num_unknown": num_unknown,
    }
