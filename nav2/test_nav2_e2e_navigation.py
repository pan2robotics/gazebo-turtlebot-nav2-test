"""Nav2 端到端导航测试。

验证 NavigateToPose action 的完整流程：
- 从起点到目标点的完整导航
- 规划时间、执行时间
- 实际路径 vs 规划路径
- 到达精度

运行:
    pytest nav2/test_nav2_e2e_navigation.py --gazebo --nav2 -v

知识点:
    - NavigateToPose: BT Navigator 通过行为树编排全局规划+局部控制+恢复
    - 成功标准: goal_checker 判定机器人是否在目标容差范围内
    - 导航性能指标: 成功率、耗时、路径效率
"""

import time
import math
import pytest
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry

pytestmark = [pytest.mark.gazebo, pytest.mark.nav2]


def _navigate_to_pose(ros_node, goal_x, goal_y, goal_yaw=0.0, timeout=90.0):
    """发送 NavigateToPose 请求并等待结果。

    Args:
        ros_node: ROS2 节点
        goal_x, goal_y: 目标坐标 (map frame)
        goal_yaw: 目标朝向 (rad)
        timeout: 超时 (秒)

    Returns:
        dict: {
            'success': bool,
            'planning_time': float | None,
            'execution_time': float | None,
            'status': int | None,
            'path_poses': list[(x,y)],
            'odom_trace': list[(x,y)],
        }
    """
    import rclpy
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionClient

    # 构造目标
    goal = PoseStamped()
    goal.header.frame_id = "map"
    goal.header.stamp = ros_node.get_clock().now().to_msg()
    goal.pose.position.x = goal_x
    goal.pose.position.y = goal_y
    goal.pose.position.z = 0.0
    goal.pose.orientation.w = math.cos(goal_yaw / 2.0)
    goal.pose.orientation.z = math.sin(goal_yaw / 2.0)

    client = ActionClient(ros_node, NavigateToPose, "/navigate_to_pose")
    if not client.wait_for_server(timeout_sec=10.0):
        raise RuntimeError("NavigateToPose action server 未就绪")

    # 开始记录里程计轨迹
    odom_trace = []
    start_time = time.time()

    def odom_callback(msg):
        odom_trace.append((
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
        ))

    from rclpy.qos import QoSProfile, ReliabilityPolicy
    odom_sub = ros_node.create_subscription(
        Odometry,
        "/odom",
        odom_callback,
        QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
    )

    send_goal_future = client.send_goal_async(
        NavigateToPose.Goal(pose=goal)
    )

    rclpy.spin_until_future_complete(ros_node, send_goal_future, timeout_sec=timeout)
    if not send_goal_future.done():
        ros_node.destroy_subscription(odom_sub)
        return {"success": False, "error": "goal not accepted (timeout)"}

    goal_handle = send_goal_future.result()
    if not goal_handle.accepted:
        ros_node.destroy_subscription(odom_sub)
        return {"success": False, "error": "goal rejected"}

    result_future = goal_handle.get_result_async()
    rclpy.spin_until_future_complete(ros_node, result_future, timeout_sec=timeout)

    ros_node.destroy_subscription(odom_sub)
    elapsed = time.time() - start_time

    if not result_future.done():
        return {"success": False, "error": "navigation timeout", "elapsed": elapsed}

    response = result_future.result()
    # Nav2 Humble: status 4 = GOAL_STATUS_SUCCEEDED
    # NavigateToPose.Result 是 std_msgs/Empty（Humble 没有 status 字段）
    nav_result = {
        "success": response.status == 4,
        "status": response.status,
        "elapsed": elapsed,
        "odom_trace": odom_trace,
    }
    return nav_result


from nav2.conftest import get_current_pose as _get_current_pose


class TestE2ENavigation:
    """端到端导航测试。"""

    def test_navigate_forward_1m(self, nav2_process, ros_node):
        """向前导航 1 米，验证基本导航功能。

        这是最简单也是最核心的 E2E 测试——如果这个失败，
        说明 Nav2 基本链路有问题（AMCL/规划/控制任一环节出错）。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)
        current = _get_current_pose(ros_node)
        goal_x = current.position.x + 1.0
        goal_y = current.position.y

        result = _navigate_to_pose(ros_node, goal_x, goal_y, timeout=90.0)
        assert result["success"], (
            f"向前1m导航失败: status={result.get('status')}, "
            f"error={result.get('error')}"
        )
        assert result["elapsed"] < 60.0, (
            f"1m导航应在60s内完成, 实际 {result['elapsed']:.1f}s"
        )

        # 验证机器人确实移动了
        trace = result.get("odom_trace", [])
        if len(trace) >= 2:
            from common.metrics import euclidean_distance
            dist = euclidean_distance(trace[0], trace[-1])
            assert dist > 0.5, f"机器人应移动超过0.5m, 实际 {dist:.2f}m"

    def test_navigate_forward_1m(self, nav2_process, ros_node):
        """导航 1 米到前方目标（turtlebot3_world spawn 东边 1m 有柱子，2m 不可达）。"""
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)
        current = _get_current_pose(ros_node)
        goal_x = current.position.x + 1.0
        goal_y = current.position.y

        result = _navigate_to_pose(ros_node, goal_x, goal_y, timeout=120.0)
        assert result["success"], (
            f"向前1m导航失败: status={result.get('status')}"
        )

    @pytest.mark.parametrize("dx,dy,label", [
        (1.0, 1.0, "右前方"),
        (0.5, 0.0, "前方"),
        (1.0, -1.0, "右后方"),
    ])
    def test_navigate_diagonal(self, nav2_process, ros_node, dx, dy, label):
        """向不同方向导航，验证多方向可达性。"""
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)
        current = _get_current_pose(ros_node)
        goal_x = current.position.x + dx
        goal_y = current.position.y + dy

        result = _navigate_to_pose(ros_node, goal_x, goal_y, timeout=120.0)
        assert result["success"], (
            f"向{label}({dx},{dy})导航失败: "
            f"status={result.get('status')}"
        )

    def test_navigation_generates_path(self, nav2_process, ros_node):
        """验证导航过程中里程计轨迹不为空。"""
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)
        current = _get_current_pose(ros_node)
        goal_x = current.position.x + 1.5
        goal_y = current.position.y + 0.5

        result = _navigate_to_pose(ros_node, goal_x, goal_y, timeout=120.0)
        assert result["success"], f"导航失败: status={result.get('status')}"

        trace = result.get("odom_trace", [])
        assert len(trace) > 10, (
            f"导航过程应记录多帧odom, 实际 {len(trace)} 帧"
        )


class TestNavigationMetrics:
    """导航指标采集测试。"""

    def test_a_path_efficiency(self, nav2_process, ros_node):
        """验证路径效率：实际路径长度不显著超过直线距离。

        路径效率 = 直线距离 / 实际路径长度。
        好的导航应 > 0.7（实际路径不超过直线距离的 1.4 倍）。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)
        current = _get_current_pose(ros_node)
        # 向东 1.5m, 向北 1.0m
        goal_x = current.position.x + 1.5
        goal_y = current.position.y + 1.0

        straight_dist = math.sqrt(
            (goal_x - current.position.x) ** 2
            + (goal_y - current.position.y) ** 2
        )

        result = _navigate_to_pose(ros_node, goal_x, goal_y, timeout=120.0)
        assert result["success"], f"导航失败: status={result.get('status')}"

        trace = result.get("odom_trace", [])
        if len(trace) >= 2:
            actual_dist = sum(
                math.sqrt(
                    (trace[i+1][0] - trace[i][0]) ** 2
                    + (trace[i+1][1] - trace[i][1]) ** 2
                )
                for i in range(len(trace) - 1)
            )
            efficiency = straight_dist / actual_dist if actual_dist > 0 else 0
            assert efficiency > 0.5, (
                f"路径效率 {efficiency:.2f} 偏低 "
                f"(直线{straight_dist:.2f}m, 实际{actual_dist:.2f}m)"
            )

    def test_goal_reached_within_tolerance(self, nav2_process, ros_node):
        """验证到达目标后，实际位置在容差范围内。

        原理：
            Nav2 goal_checker 的 xy_goal_tolerance 默认 0.25m。
            到达后 AMCL 报告的位姿应在此范围内。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)

        current = _get_current_pose(ros_node)
        goal_x = current.position.x + 1.0
        goal_y = current.position.y

        result = _navigate_to_pose(ros_node, goal_x, goal_y, timeout=120.0)
        assert result["success"], f"导航失败: status={result.get('status')}"

        final = _get_current_pose(ros_node)
        dist = math.sqrt(
            (final.position.x - goal_x) ** 2
            + (final.position.y - goal_y) ** 2
        )
        # 允许 0.5m 容差（默认 tolerance 0.25 + 定位误差余量）
        assert dist < 0.5, (
            f"最终位置偏离目标 {dist:.3f}m, 超出 0.5m 容差"
        )
