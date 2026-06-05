"""鲁棒性测试：验证系统在异常条件下的行为。

测试场景包括:
    - 高频指令压力测试
    - 边界值 cmd_vel
    - 极端转向指令

运行:
    pytest robustness/ --gazebo -v

知识点:
    - 压力测试: 超出正常使用范围的输入
    - 机器人不应因为异常输入而崩溃或产生不安全行为
"""

import time
import pytest
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from common.topic_monitor import wait_for_topic

pytestmark = pytest.mark.gazebo


class TestCmdVelStress:
    """cmd_vel 压力测试。"""

    def test_rapid_velocity_changes(self, ros_node):
        """快速改变速度方向，不应导致仿真崩溃。

        真实场景模拟: 避障时频繁切换方向。
        """
        publisher = ros_node.create_publisher(Twist, "/cmd_vel", 10)

        patterns = [
            (0.1, 0.0),    # 前进
            (-0.1, 0.0),   # 后退
            (0.0, 0.5),    # 左转
            (0.0, -0.5),   # 右转
            (0.1, 0.5),    # 前进+左转
            (-0.1, -0.5),  # 后退+右转
        ]

        for linear, angular in patterns:
            cmd = Twist()
            cmd.linear.x = linear
            cmd.angular.z = angular

            # 每个方向持续 0.3 秒
            start = time.time()
            while time.time() - start < 0.3:
                publisher.publish(cmd)
                import rclpy
                rclpy.spin_once(ros_node, timeout_sec=0.02)

        # 停止
        stop = Twist()
        publisher.publish(stop)
        ros_node.destroy_publisher(publisher)

        # 验证: 仿真未崩溃，odom 仍在发布
        msgs = wait_for_topic(ros_node, "/odom", Odometry, timeout=10)
        assert len(msgs) > 0, "压力测试后 odom 应仍在发布"

    def test_high_frequency_cmd_vel(self, ros_node):
        """高频发送 cmd_vel（高于仿真频率）。

        预期: 系统不应崩溃，控制器应能处理（可能丢帧但不死机）。
        """
        publisher = ros_node.create_publisher(Twist, "/cmd_vel", 10)

        cmd = Twist()
        cmd.linear.x = 0.1

        # 以 ~100 Hz 发送 2 秒
        start = time.time()
        while time.time() - start < 2.0:
            publisher.publish(cmd)
            import rclpy
            rclpy.spin_once(ros_node, timeout_sec=0.01)

        ros_node.destroy_publisher(publisher)

        # 验证 odom 仍在
        msgs = wait_for_topic(ros_node, "/odom", Odometry, timeout=10)
        assert len(msgs) > 0


class TestBoundaryValues:
    """边界值测试。"""

    def test_zero_cmd_vel(self, ros_node):
        """零速度指令不应引起异常。"""
        publisher = ros_node.create_publisher(Twist, "/cmd_vel", 10)

        cmd = Twist()  # 全零
        for _ in range(50):
            publisher.publish(cmd)
            import rclpy
            rclpy.spin_once(ros_node, timeout_sec=0.02)

        ros_node.destroy_publisher(publisher)

        msgs = wait_for_topic(ros_node, "/odom", Odometry, timeout=10)
        assert len(msgs) > 0

    @pytest.mark.parametrize("linear,angular,label", [
        (0.22, 0.0, "max_linear"),
        (0.0, 2.84, "max_angular"),
        (-0.22, 0.0, "max_reverse"),
        (0.22, 2.84, "max_both"),
    ])
    def test_max_velocity_values(self, ros_node, linear, angular, label):
        """发送最大速度指令，确保不崩溃。

        TurtleBot3 Burger 最大线速度 0.22 m/s, 最大角速度 2.84 rad/s。
        """
        publisher = ros_node.create_publisher(Twist, "/cmd_vel", 10)

        cmd = Twist()
        cmd.linear.x = linear
        cmd.angular.z = angular

        start = time.time()
        while time.time() - start < 1.0:
            publisher.publish(cmd)
            import rclpy
            rclpy.spin_once(ros_node, timeout_sec=0.02)

        # 停止
        stop = Twist()
        publisher.publish(stop)
        ros_node.destroy_publisher(publisher)

        msgs = wait_for_topic(ros_node, "/odom", Odometry, timeout=10)
        assert len(msgs) > 0, f"最大速度({label})指令后 odom 仍应发布"
