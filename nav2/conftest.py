"""Nav2 测试专用 fixtures。

提供 Nav2 导航栈生命周期管理和导航辅助工具。
依赖 root conftest.py 中的 ros_node/ros_context fixture。

设计参考: nav2_system_tests/src/system/nav_to_pose_tester_node.py (官方)
"""

import time
import math
import pytest
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

_initial_pose_set = False

# ---- 复位工具：E2E 导航测试把机器人开走后，后续测试需要重新定位 ----

def teleport_robot(ros_node, target_x: float = -2.0, target_y: float = -0.5,
                   target_yaw: float = 0.0, timeout: float = 10.0) -> bool:
    """通过 Gazebo 服务将机器人传送回已知位置。

    Gazebo 的 /gazebo/set_entity_state 服务可以瞬间移动模型。
    传送后重置 AMCL，确保定位与物理位置一致。
    """
    from gazebo_msgs.srv import SetEntityState
    from gazebo_msgs.msg import EntityState
    from geometry_msgs.msg import Pose, Twist

    client = ros_node.create_client(SetEntityState, "/gazebo/set_entity_state")
    if not client.wait_for_service(timeout_sec=5.0):
        return False

    state = EntityState()
    state.name = "turtlebot3_burger"
    state.pose = Pose()
    state.pose.position.x = target_x
    state.pose.position.y = target_y
    state.pose.position.z = 0.0
    state.pose.orientation.w = math.cos(target_yaw / 2.0)
    state.pose.orientation.z = math.sin(target_yaw / 2.0)
    state.twist = Twist()
    state.reference_frame = "world"

    future = client.call_async(SetEntityState.Request(state=state))
    rclpy.spin_until_future_complete(ros_node, future, timeout_sec=timeout)
    ros_node.destroy_client(client)
    return future.result() is not None and future.result().success


def reinitialize_amcl(ros_node, x: float = -2.0, y: float = -0.5,
                      yaw: float = 0.0, timeout: float = 15.0) -> bool:
    """强制重新设置 AMCL 初始位姿（绕过 _initial_pose_set 缓存）。"""
    global _initial_pose_set
    _initial_pose_set = False
    return set_initial_pose(ros_node, x=x, y=y, yaw=yaw, timeout=timeout)


def _clear_global_costmap(ros_node, timeout: float = 15.0) -> bool:
    """清除 global costmap，等 static+inflation 重发布。

    E2E 测试的 LIDAR 累积数据 teleport 后 raytracing 清不到远处，
    导致 planner 在 >2.5m 目标上返回空路径。
    清除后 LIDAR 只能重标 2.5m 内障碍物，远处保持 clean。
    """
    from nav2_msgs.srv import ClearEntireCostmap
    from nav_msgs.msg import OccupancyGrid
    import threading

    client = ros_node.create_client(
        ClearEntireCostmap, "/global_costmap/clear_entirely_global_costmap"
    )
    if not client.wait_for_service(timeout_sec=5.0):
        ros_node.destroy_client(client)
        return False

    future = client.call_async(ClearEntireCostmap.Request())
    rclpy.spin_until_future_complete(ros_node, future, timeout_sec=5.0)
    ros_node.destroy_client(client)
    if future.result() is None:
        return False

    # 等 costmap 重发布（update_frequency=1Hz，最多等 15s）
    received = threading.Event()

    def _cb(msg: OccupancyGrid):
        received.set()

    sub = ros_node.create_subscription(
        OccupancyGrid, "/global_costmap/costmap_raw", _cb, nav2_qos()
    )
    start = time.time()
    while not received.is_set() and time.time() - start < timeout:
        rclpy.spin_once(ros_node, timeout_sec=0.2)
    ros_node.destroy_subscription(sub)
    return received.is_set()


def nav2_qos(depth=10):
    """Nav2 兼容的 QoS profile。

    Nav2 节点使用 RELIABLE + TRANSIENT_LOCAL 发布关键 topic
    (costmap, map, amcl_pose 等)。BEST_EFFORT subscriber 无法
    匹配 RELIABLE publisher，会收不到数据。
    """
    return QoSProfile(
        depth=depth,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
    )


@pytest.fixture(scope="session")
def nav2_process(request):
    """启动 Nav2 导航栈（仅在 --nav2 模式下）。

    session 级别 fixture，所有 Nav2 测试共享同一个 Nav2 实例。
    """
    from common.nav2_fixture import Nav2Instance, find_nav2_params, find_project_map, find_custom_map

    map_choice = request.config.getoption("--nav2-map", default="custom")
    if map_choice == "custom":
        map_path = find_custom_map()
    else:
        map_path = find_project_map()

    nav2 = Nav2Instance(
        map_path=map_path,
        params_path=find_nav2_params("burger"),
    )
    nav2.start()
    yield nav2
    nav2.stop()


def _wait_for_lifecycle_node_active(ros_node, node_name: str, timeout: float = 60.0):
    """轮询等待 lifecycle 节点进入 active 状态。

    仿官方 NavTester.wait_for_node_active()。
    autostart:=true 只通知 lifecycle_manager 开始 transition，
    但节点真正进入 active 需要时间。不等待就直接调 action server
    会收到 "goal rejected"。

    原理:
        每个 lifecycle 节点暴露 /<node_name>/get_state service，
        返回 current_state.id: 1=unconfigured, 2=inactive, 3=active, 4=finalized。
    """
    from lifecycle_msgs.srv import GetState

    service = f"/{node_name}/get_state"
    client = ros_node.create_client(GetState, service)

    start = time.time()
    while time.time() - start < timeout:
        if client.wait_for_service(timeout_sec=2.0):
            break
        rclpy.spin_once(ros_node, timeout_sec=0.5)
    else:
        raise TimeoutError(f"lifecycle node '{node_name}' 的 get_state service 未出现")

    req = GetState.Request()
    while time.time() - start < timeout:
        future = client.call_async(req)
        rclpy.spin_until_future_complete(ros_node, future, timeout_sec=5.0)
        if future.result() is not None:
            state_id = future.result().current_state.id
            # PRIMARY_STATE_ACTIVE == 3
            if state_id == 3:
                ros_node.destroy_client(client)
                return
        time.sleep(2.0)

    ros_node.destroy_client(client)
    raise TimeoutError(f"lifecycle node '{node_name}' 未在 {timeout}s 内进入 active")


def set_initial_pose(ros_node, x=0.0, y=0.0, yaw=0.0, timeout=10.0):
    """向 AMCL 发送初始位姿。

    headless 模式下没有 RViz 的 "2D Pose Estimate" 按钮，
    必须用程序发送 /initialpose 来初始化粒子滤波。
    没有 initialpose → AMCL 不发布 /amcl_pose 和 map→odom TF → planner 返回空路径。
    """
    from geometry_msgs.msg import PoseWithCovarianceStamped

    init_pose = PoseWithCovarianceStamped()
    init_pose.header.frame_id = "map"
    init_pose.header.stamp = ros_node.get_clock().now().to_msg()
    init_pose.pose.pose.position.x = x
    init_pose.pose.pose.position.y = y
    init_pose.pose.pose.position.z = 0.0
    init_pose.pose.pose.orientation.w = math.cos(yaw / 2.0)
    init_pose.pose.pose.orientation.z = math.sin(yaw / 2.0)
    init_pose.pose.covariance[0] = 0.25
    init_pose.pose.covariance[7] = 0.25
    init_pose.pose.covariance[35] = 0.0685

    pub = ros_node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
    for _ in range(5):
        pub.publish(init_pose)
        rclpy.spin_once(ros_node, timeout_sec=0.2)
    ros_node.destroy_publisher(pub)

    from geometry_msgs.msg import PoseWithCovarianceStamped as PWC
    from common.topic_monitor import wait_for_topic as _wait

    try:
        _wait(ros_node, "/amcl_pose", PWC, timeout=timeout, min_messages=1, qos=nav2_qos())
        return True
    except TimeoutError:
        return False


def wait_for_nav2_ready(ros_node, timeout: float = 120.0,
                        reset_pose: bool = False) -> bool:
    """等待 Nav2 导航栈完全就绪。

    Nav2 启动依赖链（顺序不能乱）:
        map_server active → amcl active → 设 initialpose
        → map→odom TF 出现 → planner/controller/behavior 可激活
        → bt_navigator 最后激活

    如果先等 bt_navigator 再设 initialpose，bt_navigator 会因为
    global_costmap 找不到 map frame 而卡在 inactive，永远起不来。

    参考: nav2_system_tests NavTester.run_all_tests()
          wait_for_node_active('amcl') → wait_for_initial_pose()
          → wait_for_node_active('bt_navigator')

    Args:
        reset_pose: 如果 True，强制传送机器人回起点并重新初始化 AMCL。
                    E2E 导航测试后需要这个来保证后续测试不受位置污染。
    """
    global _initial_pose_set
    from common.topic_monitor import topic_exists as _topic_exists

    # ---- 可选的强制复位：E2E 测试把机器人开走后，传送回来 ----
    if reset_pose:
        teleport_robot(ros_node)
        _initial_pose_set = False
        time.sleep(2.0)  # 等仿真物理状态稳定

    # ============================================================
    # 阶段 1: 等定位链 (map_server + amcl)
    # ============================================================
    _wait_for_lifecycle_node_active(ros_node, "map_server", timeout=30.0)
    _wait_for_lifecycle_node_active(ros_node, "amcl", timeout=30.0)

    # ============================================================
    # 阶段 2: 设 AMCL 初始位姿，发布 map→odom TF
    # ============================================================
    if not _initial_pose_set:
        ok = set_initial_pose(ros_node, x=-2.0, y=-0.5, yaw=0.0, timeout=15.0)
        if not ok:
            raise TimeoutError("AMCL 未响应 initialpose，/amcl_pose 未发布")
        _initial_pose_set = True

    # ============================================================
    # 阶段 3: 等 map→odom TF 出现（global_costmap 依赖它）
    # ============================================================
    start = time.time()
    while time.time() - start < 30.0:
        from common.topic_monitor import get_tf_frames
        frames = get_tf_frames(ros_node, timeout=5.0)
        normalized = {f.lstrip('/') for f in frames}
        if "map" in normalized:
            break
        rclpy.spin_once(ros_node, timeout_sec=0.5)
    else:
        raise TimeoutError("map→odom TF 未在 30s 内出现")

    # ============================================================
    # 阶段 4: TF 就绪后，等导航链节点 active
    # ============================================================
    # 关键节点：缺任何一个 navigation action server 都不会接受 goal
    critical_nodes = [
        "planner_server",
        "controller_server",
        "behavior_server",
        "bt_navigator",
    ]
    for node_name in critical_nodes:
        _wait_for_lifecycle_node_active(ros_node, node_name, timeout=30.0)

    # 非关键节点：即使不 active 也不影响导航，只做 best-effort 检查
    optional_nodes = [
        "velocity_smoother",
        "waypoint_follower",
    ]
    for node_name in optional_nodes:
        try:
            _wait_for_lifecycle_node_active(ros_node, node_name, timeout=10.0)
        except TimeoutError:
            pass

    # ============================================================
    # 阶段 4.5: 清 global costmap（reset_pose 路径）
    # ============================================================
    # 不清的话 planner test >2.5m 目标会被 E2E 测试残留的旧 LIDAR 数据挡住
    if reset_pose:
        _clear_global_costmap(ros_node)

    # ============================================================
    # 阶段 5: 等关键 topic
    # ============================================================
    start = time.time()
    critical_topics = [
        "/map",
        "/global_costmap/costmap_raw",
        "/local_costmap/costmap_raw",
        "/plan",
    ]
    while time.time() - start < timeout:
        if all(_topic_exists(ros_node, t, timeout=2.0) for t in critical_topics):
            return True
        rclpy.spin_once(ros_node, timeout_sec=0.5)

    missing = [t for t in critical_topics if not _topic_exists(ros_node, t, timeout=1.0)]
    raise TimeoutError(f"Nav2 topic 未就绪, 缺失: {missing}")


def get_current_pose(ros_node, timeout=5.0):
    """从 amcl_pose 获取机器人当前位姿 (map frame)。"""
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from common.topic_monitor import wait_for_topic

    msgs = wait_for_topic(
        ros_node, "/amcl_pose", PoseWithCovarianceStamped,
        timeout=timeout, min_messages=1, qos=nav2_qos()
    )
    return msgs[-1].pose.pose
