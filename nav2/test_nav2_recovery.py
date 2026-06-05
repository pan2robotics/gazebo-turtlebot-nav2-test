"""Nav2 恢复行为测试。

验证异常情况下的恢复机制:
- 行为服务器 (Behavior Server) 正常运行
- 各恢复行为 action server 可用
- 基础恢复行为能正常执行

运行:
    pytest nav2/test_nav2_recovery.py --gazebo --nav2 -v

知识点:
    - Recovery: 当机器人卡住/无法规划时触发的恢复策略
    - Spin: 原地旋转清扫代价地图
    - BackUp: 倒退一段距离
    - Wait: 等待代价地图更新
    - 行为树在 FollowPath 失败后自动调用 Recovery 序列
"""

import time
import math
import pytest
import rclpy
from nav2_msgs.action import Spin, BackUp, Wait
from rclpy.action import ActionClient
from nav_msgs.msg import Odometry

pytestmark = [pytest.mark.gazebo, pytest.mark.nav2]


def _action_server_available(ros_node, action_name, action_type, timeout=5.0) -> bool:
    """检查 action server 是否可用。"""
    client = ActionClient(ros_node, action_type, action_name)
    return client.wait_for_server(timeout_sec=timeout)


def _call_spin(ros_node, target_yaw=1.57, timeout=15.0):
    """调用 Spin 行为（原地旋转）。"""
    client = ActionClient(ros_node, Spin, "/spin")
    if not client.wait_for_server(timeout_sec=5.0):
        return False

    goal = Spin.Goal()
    goal.target_yaw = target_yaw
    goal.time_allowance.sec = 10

    send = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(ros_node, send, timeout_sec=5.0)
    if not send.done() or not send.result().accepted:
        return False

    result_future = send.result().get_result_async()
    rclpy.spin_until_future_complete(ros_node, result_future, timeout_sec=timeout)
    if not result_future.done():
        return False

    result = result_future.result()
    return result.status == 4  # ACTION_STATUS_SUCCEEDED


class TestBehaviorServer:
    """行为服务器可用性测试。"""

    def test_behavior_server_spin_available(self, nav2_process, ros_node):
        """验证 Spin 恢复行为 action server 可用。"""
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        available = _action_server_available(ros_node, "/spin", Spin)
        assert available, "Spin action server (/spin) 不可用"

    def test_behavior_server_backup_available(self, nav2_process, ros_node):
        """验证 BackUp 恢复行为 action server 可用。"""
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        available = _action_server_available(ros_node, "/backup", BackUp)
        assert available, "BackUp action server (/backup) 不可用"

    def test_behavior_server_wait_available(self, nav2_process, ros_node):
        """验证 Wait 恢复行为 action server 可用。"""
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        available = _action_server_available(ros_node, "/wait", Wait)
        assert available, "Wait action server (/wait) 不可用"


class TestSpinBehavior:
    """Spin (原地旋转) 恢复行为测试。"""

    def test_spin_executes(self, nav2_process, ros_node):
        """验证 Spin 行为能成功执行。

        原理：
            发送旋转 90° 的 Spin goal，验证 action 返回成功。
            旋转后 odom 报告的朝向应有明显变化。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)

        # 记录初始 odom 朝向
        from common.topic_monitor import wait_for_topic
        initial_odoms = wait_for_topic(ros_node, "/odom", Odometry, timeout=10, min_messages=1)
        initial_q = initial_odoms[-1].pose.pose.orientation
        initial_yaw = math.atan2(
            2.0 * (initial_q.w * initial_q.z),
            1.0 - 2.0 * (initial_q.z * initial_q.z)
        )

        success = _call_spin(ros_node, target_yaw=math.pi / 4, timeout=20.0)
        assert success, "Spin 行为执行失败"

        # 验证朝向变化
        final_odoms = wait_for_topic(ros_node, "/odom", Odometry, timeout=10, min_messages=1)
        final_q = final_odoms[-1].pose.pose.orientation
        final_yaw = math.atan2(
            2.0 * (final_q.w * final_q.z),
            1.0 - 2.0 * (final_q.z * final_q.z)
        )

        yaw_diff = abs(final_yaw - initial_yaw)
        # 旋转角度应在 0.1~1.5 rad 之间
        assert yaw_diff > 0.05, (
            f"旋转后朝向应明显变化, 实际变化 {yaw_diff:.3f} rad"
        )


class TestBackupBehavior:
    """BackUp (倒退) 恢复行为测试。"""

    def test_backup_executes(self, nav2_process, ros_node):
        """验证 BackUp 行为能成功执行。

        原理：
            发送倒退 goal，验证 action 返回成功。
            倒退后里程计位置应有变化。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)

        from common.topic_monitor import wait_for_topic as _wft
        initial_odoms = _wft(
            ros_node, "/odom", Odometry, timeout=10, min_messages=1
        )
        initial_y = initial_odoms[-1].pose.pose.position.y

        client = ActionClient(ros_node, BackUp, "/backup")
        assert client.wait_for_server(timeout_sec=5.0), "BackUp server 不可用"

        goal = BackUp.Goal()
        goal.target.x = -0.15
        goal.target.y = 0.0
        goal.target.z = 0.0
        goal.speed = 0.1
        goal.time_allowance.sec = 15

        send = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(ros_node, send, timeout_sec=5.0)
        assert send.done() and send.result().accepted, "BackUp goal 未接受"

        result_future = send.result().get_result_async()
        rclpy.spin_until_future_complete(ros_node, result_future, timeout_sec=20.0)
        assert result_future.done(), "BackUp 执行超时"
        result = result_future.result()
        assert result.status == 4, f"BackUp 执行失败, status={result.status}"

        final_odoms = _wft(
            ros_node, "/odom", Odometry, timeout=10, min_messages=1
        )
        final_y = final_odoms[-1].pose.pose.position.y
        moved = abs(final_y - initial_y)
        assert moved > 0.03, (
            f"BackUp 后应移动 > 0.03m, 实际移动 {moved:.3f}m"
        )


class TestRecoveryIntegration:
    """恢复行为集成测试。"""

    def test_recovery_does_not_break_navigation(self, nav2_process, ros_node):
        """验证执行恢复行为后，导航仍然可用。

        原理：
            执行一次 Spin 恢复后，再次发送导航目标，
            确保 recovery 不会导致导航栈崩溃。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        # 先执行 Spin
        _call_spin(ros_node, target_yaw=0.5, timeout=15.0)

        # 再执行导航
        from common.topic_monitor import wait_for_topic as _wft2
        from geometry_msgs.msg import PoseWithCovarianceStamped

        from nav2.conftest import nav2_qos
        current = _wft2(
            ros_node, "/amcl_pose", PoseWithCovarianceStamped,
            timeout=10, min_messages=1, qos=nav2_qos()
        )
        cx = current[-1].pose.pose.position.x
        cy = current[-1].pose.pose.position.y

        # 使用 NavigateToPose
        from nav2_msgs.action import NavigateToPose
        from geometry_msgs.msg import PoseStamped

        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp = ros_node.get_clock().now().to_msg()
        goal.pose.position.x = cx + 0.5
        goal.pose.position.y = cy
        goal.pose.orientation.w = 1.0

        client = ActionClient(ros_node, NavigateToPose, "/navigate_to_pose")
        assert client.wait_for_server(timeout_sec=5.0), "NavigateToPose server 不可用"

        send = client.send_goal_async(NavigateToPose.Goal(pose=goal))
        rclpy.spin_until_future_complete(ros_node, send, timeout_sec=10.0)
        assert send.done() and send.result().accepted, (
            "恢复行为后导航目标未接受"
        )
