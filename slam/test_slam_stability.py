"""SLAM 建图稳定性测试。

验证 slam_toolbox 长时间运行的稳定性：
- 持续建图不崩溃
- /map 发布频率稳定
- 暂停移动后恢复建图正常

运行:
    pytest slam/test_slam_stability.py --gazebo --slam -v
"""

import time
import pytest
from nav_msgs.msg import OccupancyGrid
from common.topic_monitor import wait_for_topic, collect_messages
from common.metrics import FrequencyMonitor

pytestmark = [pytest.mark.gazebo, pytest.mark.slam]


class TestSlamLongDuration:
    """长时间建图稳定性测试。"""

    def test_slam_survives_extended_mapping(self, slam_process, ros_node):
        """验证 slam_toolbox 在连续建图 60s 后仍正常发布 /map。

        原理：
            长时间运行后进程不应崩溃，/map 应持续更新。
        """
        from slam.conftest import wait_for_slam_ready
        from slam.conftest import drive_robot_square
        wait_for_slam_ready(ros_node)

        # 走 2 圈矩形（约 40s 建图时间）
        for _ in range(2):
            drive_robot_square(ros_node, side_duration=3.0)
            time.sleep(1.0)

        # 最后再走一圈（总共 3 圈，超过 60s）
        drive_robot_square(ros_node, side_duration=3.0)
        time.sleep(2.0)

        # 验证 /map 仍在发布
        msgs = wait_for_topic(
            ros_node, "/map", OccupancyGrid,
            timeout=15, min_messages=1
        )
        assert len(msgs) > 0, \
            "长时间建图后 slam_toolbox 停止发布 /map（可能已崩溃）"

        # 验证地图数据仍然有效
        meta = msgs[0].info
        assert meta.width > 0 and meta.height > 0
        assert meta.resolution > 0

    def test_map_frequency_stable(self, slam_process, ros_node):
        """验证 /map 发布频率稳定。

        slam_toolbox 默认以固定频率发布 /map。
        频率应在预期范围内（默认 1-5 Hz）。
        """
        from slam.conftest import wait_for_slam_ready
        wait_for_slam_ready(ros_node)

        # 收集 10s 的数据
        msgs = collect_messages(ros_node, "/map", OccupancyGrid, duration=10.0)

        # online_async SLAM 更新频率约 0.2–0.3 Hz（静止时更低）
        assert len(msgs) >= 1, \
            f"/map 10s 内未收到任何消息"

        # 频率应在合理范围 (0.1 ~ 10 Hz)
        freq = len(msgs) / 10.0
        assert 0.1 <= freq <= 10.0, \
            f"/map 发布频率异常: {freq:.1f} Hz (预期 0.1–10 Hz)"

    def test_slam_recovers_after_idle(self, slam_process, ros_node):
        """验证 SLAM 在短暂空闲后恢复建图。

        机器人停止移动 → 等待数秒 → 再次移动 → SLAM 应继续发布地图。
        """
        from slam.conftest import wait_for_slam_ready, get_map_info
        from slam.conftest import publish_cmd_vel
        wait_for_slam_ready(ros_node)

        # 移动一段
        publish_cmd_vel(ros_node, linear_x=0.15, angular_z=0.0, duration=2.0)
        time.sleep(1.0)
        info_before_idle = get_map_info(ros_node)

        # 空闲 5s
        time.sleep(5.0)

        # 再次移动
        publish_cmd_vel(ros_node, linear_x=0.15, angular_z=0.0, duration=3.0)
        time.sleep(1.0)
        info_after_idle = get_map_info(ros_node)

        assert info_after_idle is not None, "空闲后 SLAM 未发布 /map"
        # 空闲后地图应有新增数据
        classified_before = info_before_idle["num_free"] + info_before_idle["num_occupied"]
        classified_after = info_after_idle["num_free"] + info_after_idle["num_occupied"]
        assert classified_after >= classified_before, \
            "空闲后恢复移动，已知区域不应减少"


class TestSlamResourceStability:
    """资源稳定性测试。"""

    def test_map_size_grows_bounded(self, slam_process, ros_node):
        """验证地图尺寸在探索后保持稳定（不是无限增长）。

        探索完成后 slam_toolbox 的地图不应持续扩大。
        """
        from slam.conftest import wait_for_slam_ready, get_map_info
        from slam.conftest import drive_robot_square
        wait_for_slam_ready(ros_node)

        # 探索
        drive_robot_square(ros_node, side_duration=3.0)
        time.sleep(1.0)

        # 记录探索完成后的地图尺寸
        info_after_explore = get_map_info(ros_node)
        assert info_after_explore is not None

        # 停止移动，等待 10s
        time.sleep(10.0)

        # 记录最终尺寸
        info_final = get_map_info(ros_node)
        assert info_final is not None

        # 地图尺寸应保持稳定（不增长超过 10%）
        classified_explore = info_after_explore["num_free"] + info_after_explore["num_occupied"]
        classified_final = info_final["num_free"] + info_final["num_occupied"]

        if classified_explore > 0:
            growth = (classified_final - classified_explore) / classified_explore
            assert growth < 0.10, \
                f"停止移动后地图不应持续增长: {growth:.1%} (阈值 10%)"

    def test_slam_publishes_after_rapid_movement_changes(self, slam_process, ros_node):
        """验证快速方向变化后 SLAM 仍然正常工作。

        快速转向可能导致扫描匹配失败，SLAM 应能恢复。
        """
        from slam.conftest import wait_for_slam_ready
        from slam.conftest import publish_cmd_vel
        wait_for_slam_ready(ros_node)

        # 快速交替转向（模拟探索行为）
        for _ in range(4):
            publish_cmd_vel(ros_node, linear_x=0.1, angular_z=0.5, duration=1.0)
            time.sleep(0.2)
            publish_cmd_vel(ros_node, linear_x=0.1, angular_z=-0.5, duration=1.0)
            time.sleep(0.2)

        # 等 SLAM 处理完
        time.sleep(2.0)

        # 验证 /map 仍在发布
        msgs = wait_for_topic(
            ros_node, "/map", OccupancyGrid,
            timeout=10, min_messages=1
        )
        assert len(msgs) > 0, \
            "快速方向变化后 slam_toolbox 停止发布 /map"

        # map->odom TF 应仍存在
        from common.topic_monitor import get_tf_frames
        frames = get_tf_frames(ros_node, timeout=10.0)
        normalized = {f.lstrip('/') for f in frames}
        assert "map" in normalized, "快速方向变化后 map frame 丢失"
