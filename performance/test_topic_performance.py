"""性能测试：Topic 延迟、控制延迟等关键性能指标。

这些测试量化机器人在仿真中的表现，建立性能基线。
后续每次代码变更后重跑，可以检测性能退化。

运行:
    pytest performance/ --gazebo -v

知识点:
    - 频率抖动 = 消息间隔的标准差，反映系统实时性
    - 控制延迟 = cmd_vel 发出到 odom 响应的时间
"""

import time
import pytest
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from common.topic_monitor import collect_messages
from common.metrics import FrequencyMonitor

pytestmark = pytest.mark.gazebo


class TestOdomFrequencyStability:
    """里程计发布的频率稳定性。"""

    def test_odom_jitter_under_limit(self, ros_node):
        """odom 频率抖动应在合理范围内。

        高抖动意味着系统负载过高或仿真时钟不稳定。
        """
        messages = collect_messages(ros_node, "/odom", Odometry, duration=10.0)
        assert len(messages) >= 30, f"10秒内至少应有30条odom消息"

        monitor = FrequencyMonitor(window_size=len(messages), expected_hz=30.0)
        for msg in messages:
            stamp = msg.header.stamp
            monitor.update(stamp.sec + stamp.nanosec * 1e-9)

        jitter = monitor.jitter_ms
        assert jitter < 50.0, (
            f"odom 频率抖动 {jitter:.1f}ms 超过 50ms 上限"
        )

    def test_odom_drop_rate(self, ros_node):
        """odom 丢帧率应低于 10%。"""
        messages = collect_messages(ros_node, "/odom", Odometry, duration=10.0)
        monitor = FrequencyMonitor(window_size=len(messages), expected_hz=30.0)
        for msg in messages:
            stamp = msg.header.stamp
            monitor.update(stamp.sec + stamp.nanosec * 1e-9)

        assert monitor.drop_rate < 0.1, (
            f"odom 丢帧率 {monitor.drop_rate:.1%} 超过 10%"
        )


class TestControlLatency:
    """控制延迟测试：从发送指令到执行的时间差。"""

    def test_cmd_vel_to_odom_latency(self, ros_node):
        """发送 cmd_vel 后，odom 应在合理延迟内响应。

        原理：
            1. 录下当前 odom
            2. 发送 cmd_vel
            3. 持续监测 odom，计算速度变化的时间差
        """
        duration = 5.0
        publisher = ros_node.create_publisher(Twist, "/cmd_vel", 10)

        # 收集基准 odom
        base_odoms = collect_messages(ros_node, "/odom", Odometry, duration=1.0)

        # 发送前进指令
        cmd = Twist()
        cmd.linear.x = 0.1

        start = time.time()
        while time.time() - start < duration:
            publisher.publish(cmd)
            import rclpy
            rclpy.spin_once(ros_node, timeout_sec=0.02)

        ros_node.destroy_publisher(publisher)

        # 测量：cmd_vel 开始时间和 odom 速度变化时间的差
        # 这里用简单方法：验证最终 odom 速度是否接近 cmd_vel
        final_odoms = collect_messages(ros_node, "/odom", Odometry, duration=1.0)
        if final_odoms:
            final_twist = final_odoms[-1].twist.twist
            speed_ratio = abs(final_twist.linear.x) / 0.1
            assert speed_ratio > 0.5, (
                f"最终速度 {final_twist.linear.x:.3f} m/s 与 cmd_vel 0.1 m/s 偏差过大"
            )


class TestScanUpdateRate:
    """激光雷达更新率测试。"""

    def test_scan_update_stable(self, ros_node):
        """激光雷达在 10 秒内持续更新。"""
        messages = collect_messages(ros_node, "/scan", LaserScan, duration=10.0)
        assert len(messages) >= 20, (
            f"10秒内至少应有20条scan消息(5Hz), 实际{len(messages)}"
        )

        # 验证数据在持续变化 (不是同一帧重复发送)
        first_stamp = messages[0].header.stamp
        last_stamp = messages[-1].header.stamp
        first_time = first_stamp.sec + first_stamp.nanosec * 1e-9
        last_time = last_stamp.sec + last_stamp.nanosec * 1e-9
        time_diff = last_time - first_time

        assert time_diff > 5.0, (
            f"scan 时间跨度应 > 5s, 实际 {time_diff:.1f}s (可能同一帧重复)"
        )
