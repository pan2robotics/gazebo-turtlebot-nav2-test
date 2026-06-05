"""Nav2 AMCL 定位测试。

验证自适应蒙特卡洛定位 (AMCL):
- 初始化后发布位姿
- 粒子分布合理
- 协方差在合理范围
- 发布 TF (map → odom)

运行:
    pytest nav2/test_nav2_localization.py --gazebo --nav2 -v

知识点:
    - AMCL: 粒子滤波定位，维护一组加权粒子估计机器人位姿
    - /amcl_pose: 加权平均后的最优位姿估计
    - map → odom TF: AMCL 估计的漂移修正变换
    - 协方差: 反映定位不确定性，应随时间收敛
"""

import math
import pytest
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseArray
from nav_msgs.msg import Odometry
from common.topic_monitor import wait_for_topic, collect_messages
from common.metrics import FrequencyMonitor

pytestmark = [pytest.mark.gazebo, pytest.mark.nav2]


class TestAMCLInitialization:
    """AMCL 初始化测试。"""

    def test_amcl_pose_publishes(self, nav2_process, ros_node):
        """验证 AMCL 初始化后发布位姿估计。

        原理：
            AMCL 从 initial_pose 参数指定的位置开始初始化粒子集。
            在 Gazebo 中机器人从 (0,0) 附近启动，所以 AMCL 位姿应在此附近。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        from nav2.conftest import nav2_qos
        msgs = wait_for_topic(
            ros_node, "/amcl_pose", PoseWithCovarianceStamped,
            timeout=30, min_messages=1, qos=nav2_qos()
        )
        assert len(msgs) > 0, "未收到 /amcl_pose 消息"

        pose = msgs[-1].pose.pose
        # 初始位姿应在原点附近 (Gazebo 默认 spawn 位置)
        dist_from_origin = math.sqrt(pose.position.x**2 + pose.position.y**2)
        assert dist_from_origin < 5.0, (
            f"初始 AMCL 位姿应接近原点, 距离 {dist_from_origin:.2f}m"
        )

    def test_amcl_pose_has_header(self, nav2_process, ros_node):
        """验证 AMCL pose 包含正确的 header 信息。"""
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        from nav2.conftest import nav2_qos
        msgs = wait_for_topic(
            ros_node, "/amcl_pose", PoseWithCovarianceStamped,
            timeout=30, min_messages=1, qos=nav2_qos()
        )
        msg = msgs[-1]
        assert msg.header.frame_id == "map", (
            f"AMCL pose frame_id 应为 'map', 实际 '{msg.header.frame_id}'"
        )


class TestAMCLCovariance:
    """AMCL 协方差测试。"""

    def test_covariance_is_finite(self, nav2_process, ros_node):
        """验证 AMCL 协方差矩阵值有限。

        协方差矩阵包含 NaN 或 Inf 意味着定位发散。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node, reset_pose=True)

        from nav2.conftest import nav2_qos
        msgs = wait_for_topic(
            ros_node, "/amcl_pose", PoseWithCovarianceStamped,
            timeout=30, min_messages=1, qos=nav2_qos()
        )
        covariance = msgs[-1].pose.covariance

        # 6x6 协方差矩阵是 36 个元素的一维数组
        assert len(covariance) == 36, f"协方差应为36元素, 实际 {len(covariance)}"

        # 对角线元素应 > 0（方差必须为正）
        for i in [0, 7, 35]:  # x, y, yaw 方差（6x6矩阵对角位置）
            assert not math.isnan(covariance[i]), f"协方差[{i}] 为 NaN"
            assert not math.isinf(covariance[i]), f"协方差[{i}] 为 Inf"
            assert covariance[i] > 0, f"协方差[{i}] 应 > 0, 实际 {covariance[i]:.6f}"

    def test_covariance_converges(self, nav2_process, ros_node):
        """验证 AMCL 协方差随时间收敛（不确定性减小）。

        原理：
            持续收到激光数据后，粒子滤波应逐渐收敛。
            x/y 方向的方差应趋于稳定或减小。

            AMCL 的 update_min_d=0.25m / update_min_a=0.2rad 阈值意味着
            机器人静止时滤波器不更新、不发布新 amcl_pose。用慢速 cmd_vel
            驱动触发持续更新，inline 采集位姿做协方差分析。
        """
        import time as _time, rclpy
        from geometry_msgs.msg import Twist
        from nav2.conftest import wait_for_nav2_ready, nav2_qos

        wait_for_nav2_ready(ros_node, reset_pose=True)

        # 慢速原地旋转 30 秒，触发 AMCL 持续更新和发布
        pub = ros_node.create_publisher(Twist, "/cmd_vel", 10)
        cmd = Twist()
        cmd.angular.z = 0.3  # 0.3 rad/s > update_min_a=0.2, 触发滤波器更新

        messages = []
        def _cb(msg):
            messages.append(msg)

        sub = ros_node.create_subscription(
            PoseWithCovarianceStamped, "/amcl_pose", _cb, nav2_qos()
        )

        t0 = _time.time()
        while _time.time() - t0 < 30.0:
            pub.publish(cmd)
            rclpy.spin_once(ros_node, timeout_sec=0.1)

        ros_node.destroy_subscription(sub)
        cmd.angular.z = 0.0
        pub.publish(cmd)
        rclpy.spin_once(ros_node, timeout_sec=0.2)
        ros_node.destroy_publisher(pub)

        assert len(messages) >= 3, (
            f"30秒内至少应有3条amcl_pose消息(save_pose_rate=0.5Hz), 实际 {len(messages)}"
        )

        early_avg_x_var = sum(
            m.pose.covariance[0] for m in messages[:3]
        ) / 3.0
        late_avg_x_var = sum(
            m.pose.covariance[0] for m in messages[-3:]
        ) / 3.0

        assert late_avg_x_var < early_avg_x_var * 3.0, (
            f"协方差应收敛或稳定, early={early_avg_x_var:.4f}, late={late_avg_x_var:.4f}"
        )


class TestAMCLTF:
    """AMCL TF 发布测试。"""

    def test_map_to_odom_tf_exists(self, nav2_process, ros_node):
        """验证 AMCL 发布 map → odom 坐标变换。

        原理：
            AMCL 通过发布 map → odom TF 来修正里程计漂移。
            没有这个 TF，全局规划不可能正确工作。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        from common.topic_monitor import get_tf_frames
        frames = get_tf_frames(ros_node, timeout=30)
        normalized = {f.lstrip('/') for f in frames}

        assert "map" in normalized, (
            f"TF 树缺少 'map' frame: {sorted(normalized)}"
        )
        assert "odom" in normalized, (
            f"TF 树缺少 'odom' frame: {sorted(normalized)}"
        )


class TestAMCLOdomTracking:
    """AMCL 跟踪运动测试。"""

    def test_amcl_tracks_motion(self, nav2_process, ros_node):
        """验证 AMCL 能跟踪机器人运动。

        通过 cmd_vel 驱动机器人移动，验证 /amcl_pose 相应更新。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        import rclpy
        from geometry_msgs.msg import Twist

        # 获取初始位姿
        from nav2.conftest import nav2_qos
        initial = wait_for_topic(
            ros_node, "/amcl_pose", PoseWithCovarianceStamped,
            timeout=10, min_messages=1, qos=nav2_qos()
        )
        ix = initial[-1].pose.pose.position.x
        iy = initial[-1].pose.pose.position.y

        # 发送前进指令 — 移动足够距离确保 AMCL 检测到
        import time as _time
        pub = ros_node.create_publisher(Twist, "/cmd_vel", 10)
        cmd = Twist()
        cmd.linear.x = 0.15

        t_start = _time.time()
        while _time.time() - t_start < 4.0:
            pub.publish(cmd)
            rclpy.spin_once(ros_node, timeout_sec=0.05)

        cmd.linear.x = 0.0
        pub.publish(cmd)
        ros_node.destroy_publisher(pub)

        # 等 AMCL 追上
        _time.sleep(2.0)

        # 获取最终位姿
        from nav2.conftest import nav2_qos
        final = wait_for_topic(
            ros_node, "/amcl_pose", PoseWithCovarianceStamped,
            timeout=15, min_messages=1, qos=nav2_qos()
        )
        fx = final[-1].pose.pose.position.x
        fy = final[-1].pose.pose.position.y

        dist = math.sqrt((fx - ix)**2 + (fy - iy)**2)
        assert dist > 0.1, (
            f"AMCL 应检测到机器人移动 > 0.1m, 实际 {dist:.3f}m"
        )
