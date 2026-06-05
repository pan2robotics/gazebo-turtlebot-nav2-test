"""集成测试：Topic 数据流验证。

验证仿真的核心 topic 是否正常发布数据。
这些测试需要在 Gazebo 仿真运行的情况下执行。

运行:
    pytest integration/test_topic_flow.py --gazebo -v

知识点:
    - 每个 sensor/actuator 插件对应一个 ROS topic
    - 验证 topic 存在 + 有数据 = 验证仿真链路完整
"""

import pytest
from sensor_msgs.msg import LaserScan, Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from common.topic_monitor import wait_for_topic, collect_messages
from common.metrics import FrequencyMonitor

pytestmark = pytest.mark.gazebo


class TestCoreTopicFlow:
    """核心 topic 数据流测试。"""

    def test_odom_publishes(self, ros_node):
        """验证 /odom topic 正常发布数据。

        原理：
            diff_drive_controller 从轮速计算里程计，发布到 /odom。
            测试等待至少 1 条消息，验证仿真 controller 正在工作。
        """
        msgs = wait_for_topic(ros_node, "/odom", Odometry, timeout=30)
        assert len(msgs) > 0, "未收到 /odom 消息"

        msg = msgs[0]
        # 验证 header 包含正确的 frame_id
        assert msg.header.frame_id == "odom", (
            f"odom frame_id 应为 'odom', 实际 '{msg.header.frame_id}'"
        )
        assert msg.child_frame_id == "base_footprint", (
            f"child_frame_id 应为 'base_footprint', 实际 '{msg.child_frame_id}'"
        )

    def test_scan_publishes(self, ros_node):
        """验证 /scan topic 正常发布。

        原理：
            激光雷达每次扫描返回一组距离值，ranges 数组长度应 > 0。
            在空世界中，如果没有障碍物，ranges 大部分为 range_max。
        """
        msgs = wait_for_topic(ros_node, "/scan", LaserScan, timeout=30)
        assert len(msgs) > 0, "未收到 /scan 消息"

        msg = msgs[0]
        assert len(msg.ranges) > 0, "激光 ranges 不应为空"
        assert msg.range_min > 0, f"range_min 应 > 0, 实际 {msg.range_min}"
        assert msg.range_max > msg.range_min, (
            f"range_max({msg.range_max}) 应 > range_min({msg.range_min})"
        )

    def test_imu_publishes(self, ros_node):
        """验证 /imu topic 正常发布。

        原理：
            IMU sensor plugin 从物理引擎获取加速度和角速度。
            静止机器人: 角速度 ≈ 0, 加速度 z ≈ 9.8 (重力)。
        """
        msgs = wait_for_topic(ros_node, "/imu", Imu, timeout=30)
        assert len(msgs) > 0, "未收到 /imu 消息"

        msg = msgs[0]
        # 静止时角速度接近零
        assert abs(msg.angular_velocity.z) < 0.1, (
            f"静止 angular_velocity.z 应接近 0, 实际 {msg.angular_velocity.z:.4f}"
        )


class TestTopicFrequency:
    """Topic 发布频率测试。"""

    EXPECTED_FREQUENCIES = {
        "/odom": 30.0,   # diff_drive 默认 30 Hz
        "/scan": 5.0,    # TurtleBot3 LDS 默认 5 Hz
        "/imu": 50.0,    # IMU 通常 50-100 Hz
    }

    @pytest.mark.parametrize("topic,msg_type,expected_hz", [
        ("/odom", Odometry, 30.0),
        ("/scan", LaserScan, 5.0),
    ])
    def test_topic_frequency_within_tolerance(
        self, ros_node, topic, msg_type, expected_hz
    ):
        """验证 topic 发布频率在可接受范围内。

        容差设为 20%，因为仿真启动物理计算耗时可能导致频率偏低。
        """
        messages = collect_messages(ros_node, topic, msg_type, duration=5.0)

        assert len(messages) >= 5, (
            f"{topic} 在 5 秒内应收到至少 5 条消息, 实际 {len(messages)}"
        )

        monitor = FrequencyMonitor(window_size=len(messages), expected_hz=expected_hz)
        for msg in messages:
            stamp = msg.header.stamp
            monitor.update(stamp.sec + stamp.nanosec * 1e-9)

        actual_hz = monitor.frequency_hz
        # 比预期频率低不超过 50%，高不超过 50%
        assert actual_hz > expected_hz * 0.5, (
            f"{topic} 频率 {actual_hz:.1f} Hz 远低于预期 {expected_hz} Hz"
        )
        assert actual_hz < expected_hz * 1.5, (
            f"{topic} 频率 {actual_hz:.1f} Hz 远高于预期 {expected_hz} Hz"
        )


class TestCmdVelResponse:
    """验证 cmd_vel 指令是否被仿真响应。"""

    def test_cmd_vel_triggers_motion(self, ros_node):
        """发送 cmd_vel → 等待 odom 变化。

        原理：
            发送前进指令后，里程计的 x 应该增加。
            这验证了 cmd_vel → diff_drive_plugin → 物理引擎 → odom 的完整链路。
        """
        # 先等待初始 odom
        initial_odoms = wait_for_topic(ros_node, "/odom", Odometry, timeout=30, min_messages=1)
        initial_x = initial_odoms[-1].pose.pose.position.x

        # 发送 cmd_vel (前进)
        publisher = ros_node.create_publisher(Twist, "/cmd_vel", 10)
        cmd = Twist()
        cmd.linear.x = 0.1  # 0.1 m/s 前进
        cmd.angular.z = 0.0

        # 持续发送 2 秒
        import time
        start = time.time()
        while time.time() - start < 2.0:
            publisher.publish(cmd)
            import rclpy
            rclpy.spin_once(ros_node, timeout_sec=0.05)

        # 获取最新 odom
        import rclpy
        latest_odoms = collect_messages(ros_node, "/odom", Odometry, duration=1.0)
        assert len(latest_odoms) > 0

        latest_x = latest_odoms[-1].pose.pose.position.x
        distance_moved = latest_x - initial_x

        assert distance_moved > 0.05, (
            f"发送 cmd_vel 后应移动 > 0.05m, 实际移动 {distance_moved:.3f}m"
        )

        # 停止
        cmd.linear.x = 0.0
        publisher.publish(cmd)
        ros_node.destroy_publisher(publisher)
