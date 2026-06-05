"""Nav2 全局路径规划器测试。

验证 ComputePathToPose action server：
- 规划成功返回非空路径
- 路径起点接近机器人当前位置
- 路径终点接近目标位置
- 路径长度合理

运行:
    pytest nav2/test_nav2_planner.py --gazebo --nav2 -v

知识点:
    - NavFn/Smac Planner: 使用 A* 或 Dijkstra 在代价地图上搜索路径
    - /compute_path_to_pose action: 只规划不执行
    - 路径在空地图上应接近直线，在迷宫地图上应绕开墙壁
"""

import time
import math
import pytest
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry

pytestmark = [pytest.mark.gazebo, pytest.mark.nav2]


def _plan_path(ros_node, goal_x, goal_y, goal_yaw=0.0, timeout=15.0):
    """向 /compute_path_to_pose action server 发送规划请求。

    Args:
        ros_node: ROS2 节点
        goal_x, goal_y: 目标坐标 (map frame)
        goal_yaw: 目标朝向 (rad)
        timeout: 超时 (秒)

    Returns:
        nav_msgs/Path 或 None (失败时)
    """
    import rclpy
    from nav2_msgs.action import ComputePathToPose
    from rclpy.action import ActionClient

    goal = PoseStamped()
    goal.header.frame_id = "map"
    goal.header.stamp = ros_node.get_clock().now().to_msg()
    goal.pose.position.x = goal_x
    goal.pose.position.y = goal_y
    goal.pose.position.z = 0.0
    goal.pose.orientation.w = math.cos(goal_yaw / 2.0)
    goal.pose.orientation.z = math.sin(goal_yaw / 2.0)

    client = ActionClient(ros_node, ComputePathToPose, "/compute_path_to_pose")

    if not client.wait_for_server(timeout_sec=5.0):
        raise RuntimeError("ComputePathToPose action server 未就绪")

    send_goal_future = client.send_goal_async(
        ComputePathToPose.Goal(goal=goal, planner_id="GridBased")
    )

    rclpy.spin_until_future_complete(ros_node, send_goal_future, timeout_sec=timeout)
    if not send_goal_future.done() or not send_goal_future.result().accepted:
        return None

    goal_handle = send_goal_future.result()
    result_future = goal_handle.get_result_async()
    rclpy.spin_until_future_complete(ros_node, result_future, timeout_sec=timeout)

    if not result_future.done():
        return None

    result = result_future.result().result
    return result.path


from nav2.conftest import get_current_pose as _get_current_pose


class TestPathPlanning:
    """路径规划测试。"""

    def test_plan_to_nearby_goal(self, nav2_process, ros_node):
        """规划到附近可达点的路径。

        原理：
            在机器人前方 1m 处设置目标，路径应包含多个 waypoint，
            且路径起点靠近机器人。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)

        current = _get_current_pose(ros_node)
        goal_x = current.position.x + 1.0
        goal_y = current.position.y

        path = _plan_path(ros_node, goal_x, goal_y)
        assert path is not None, "路径规划失败(返回 None)"
        assert len(path.poses) > 0, "规划路径不应为空"

        # 验证路径起点靠近当前位置
        start = path.poses[0].pose.position
        dist_to_start = math.sqrt(
            (start.x - current.position.x) ** 2 + (start.y - current.position.y) ** 2
        )
        assert dist_to_start < 2.0, (
            f"路径起点应靠近机器人, 距离={dist_to_start:.2f}m"
        )

        # 验证路径终点靠近目标
        end = path.poses[-1].pose.position
        dist_to_goal = math.sqrt(
            (end.x - goal_x) ** 2 + (end.y - goal_y) ** 2
        )
        assert dist_to_goal < 1.0, (
            f"路径终点应靠近目标, 距离={dist_to_goal:.2f}m"
        )

    def test_plan_to_distant_goal(self, nav2_process, ros_node):
        """规划到远处目标的路径，验证路径长度合理。"""
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)

        current = _get_current_pose(ros_node)
        goal_x = current.position.x + 3.5
        goal_y = current.position.y

        path = _plan_path(ros_node, goal_x, goal_y)
        assert path is not None, "远距离路径规划失败"
        assert len(path.poses) >= 5, (
            f"远距离路径应包含更多waypoint, 实际 {len(path.poses)}"
        )

    def test_plan_multiple_directions(self, nav2_process, ros_node):
        """多方向规划：验证规划器在各个方向都能工作。

        原理：
            在机器人周围的几个方向设目标，确保不是只能向前规划。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)

        current = _get_current_pose(ros_node)
        cx, cy = current.position.x, current.position.y

        directions = [
            (0, 1.0, "正前方"),
            (0, -1.0, "正后方"),
            (1.0, 0, "右方"),
            (-0.5, 0, "左方"),
        ]

        for dx, dy, label in directions:
            path = _plan_path(ros_node, cx + dx, cy + dy)
            assert path is not None, f"向{label}规划失败"
            assert len(path.poses) > 0, f"向{label}规划路径为空"

    def test_planning_consistency(self, nav2_process, ros_node):
        """验证同一目标多次规划结果一致。

        原理：
            对同一目标进行多次规划，路径长度应基本一致。
            如果差异很大，说明代价地图不稳定或规划器有随机因素。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)

        current = _get_current_pose(ros_node)
        goal_x = current.position.x + 3.0
        goal_y = current.position.y

        path_lengths = []
        for _ in range(3):
            path = _plan_path(ros_node, goal_x, goal_y)
            assert path is not None, "多次规划中某次失败"
            length = sum(
                math.sqrt(
                    (path.poses[i+1].pose.position.x - path.poses[i].pose.position.x)**2
                    + (path.poses[i+1].pose.position.y - path.poses[i].pose.position.y)**2
                )
                for i in range(len(path.poses) - 1)
            )
            path_lengths.append(length)

        avg = sum(path_lengths) / len(path_lengths)
        max_dev = max(abs(l - avg) for l in path_lengths)
        assert max_dev < avg * 0.3, (
            f"多次规划路径长度应一致, 偏差 {max_dev:.2f}m / 平均 {avg:.2f}m"
        )
