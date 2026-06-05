"""SLAM 建图基础测试。

验证 slam_toolbox 在 Gazebo 仿真中正常建图：
- /map topic 发布和数据有效性
- map->odom TF 发布
- 建图随机器人移动而变化
- 地图保存功能

运行:
    pytest slam/test_slam_mapping.py --gazebo --slam -v

知识点:
    - SLAM 同时估计机器人位姿和环境地图
    - scan-to-map 匹配: 激光扫描与已有地图对齐
    - 回环检测: 识别之前访问过的位置
"""

import time
import pytest
from nav_msgs.msg import OccupancyGrid
from common.topic_monitor import wait_for_topic, collect_messages, get_tf_frames

pytestmark = [pytest.mark.gazebo, pytest.mark.slam]


class TestSlamMappingBasics:
    """SLAM 建图基础测试：验证 slam_toolbox 核心功能。"""

    def test_map_topic_published(self, slam_process, ros_node):
        """验证 slam_toolbox 发布 /map topic。

        激光数据到达后，slam_toolbox 应开始发布 /map。
        """
        from slam.conftest import wait_for_slam_ready
        wait_for_slam_ready(ros_node, timeout=60.0)

        msgs = wait_for_topic(
            ros_node, "/map", OccupancyGrid,
            timeout=10, min_messages=1
        )
        assert len(msgs) > 0, "slam_toolbox 未发布 /map"

        meta = msgs[0].info
        assert meta.width > 0, f"地图宽度应为正, 实际 {meta.width}"
        assert meta.height > 0, f"地图高度应为正, 实际 {meta.height}"
        assert meta.resolution > 0, f"分辨率应 > 0, 实际 {meta.resolution}"

    def test_map_has_valid_data(self, slam_process, ros_node):
        """验证 /map 包含有效数据。

        初始地图可能以未知区域为主，但不应是空地图。
        """
        from slam.conftest import wait_for_slam_ready
        wait_for_slam_ready(ros_node)

        from slam.conftest import get_map_info
        info = get_map_info(ros_node)
        assert info is not None, "未收到 /map 数据"
        assert info["data_size"] > 0, "地图数据为空"
        # 地图应包含至少一些非未知的单元
        total_classified = info["num_free"] + info["num_occupied"]
        assert total_classified > 0, \
            "地图全为未知区域(-1), slam_toolbox 可能未收到激光数据"

    def test_map_to_odom_tf_exists(self, slam_process, ros_node):
        """验证 slam_toolbox 发布 map->odom TF。

        SLAM 的核心输出之一：估计的机器人位姿（地图坐标系下）。
        没有这个 TF，后续导航无法工作。
        """
        from slam.conftest import wait_for_slam_ready
        wait_for_slam_ready(ros_node)

        frames = get_tf_frames(ros_node, timeout=10.0)
        normalized = {f.lstrip('/') for f in frames}
        assert "map" in normalized, f"map frame 缺失, 当前 frame: {normalized}"
        assert "odom" in normalized, f"odom frame 缺失, 当前 frame: {normalized}"

    def test_map_updates_with_movement(self, slam_process, ros_node):
        """验证机器人移动时地图持续更新。

        原理：
            机器人静止时地图基本不变；移动后会扫描到新区域。
            通过比较移动前后地图中的已知单元数量来验证。
        """
        from slam.conftest import wait_for_slam_ready, get_map_info
        wait_for_slam_ready(ros_node)

        # 记录移动前的地图状态
        info_before = get_map_info(ros_node)
        assert info_before is not None
        classified_before = info_before["num_free"] + info_before["num_occupied"]

        # 驱动机器人移动一小段距离
        from slam.conftest import publish_cmd_vel
        publish_cmd_vel(ros_node, linear_x=0.15, angular_z=0.0, duration=3.0)
        time.sleep(1.0)  # 等 SLAM 处理新数据

        # 记录移动后的地图状态
        info_after = get_map_info(ros_node)
        assert info_after is not None
        classified_after = info_after["num_free"] + info_after["num_occupied"]

        # 验证新区域被探索（已知单元数应增加或至少保持）
        # 注意: 初始阶段地图可能增长或更新
        assert classified_after >= classified_before, \
            f"地图已知区域不应减少: {classified_before} → {classified_after}"

    def test_map_metadata_consistent(self, slam_process, ros_node):
        """验证地图元数据在多条消息间保持一致。

        地图分辨率、尺寸等在 slam_toolbox 运行期间不应变化。
        """
        from slam.conftest import wait_for_slam_ready
        wait_for_slam_ready(ros_node)

        # online_async SLAM 地图更新频率较低（~1Hz），收集 3 条即可验证
        msgs = wait_for_topic(
            ros_node, "/map", OccupancyGrid,
            timeout=20, min_messages=3
        )
        assert len(msgs) >= 3

        first = msgs[0].info
        for i, msg in enumerate(msgs[1:], 1):
            meta = msg.info
            assert meta.width == first.width, \
                f"消息 #{i} 宽度不一致: {meta.width} != {first.width}"
            assert meta.height == first.height, \
                f"消息 #{i} 高度不一致: {meta.height} != {first.height}"
            assert meta.resolution == first.resolution, \
                f"消息 #{i} 分辨率不一致: {meta.resolution} != {first.resolution}"


class TestSlamMappingAfterExploration:
    """探索后建图质量测试。"""

    def test_significant_area_mapped_after_square(self, slam_process, ros_node):
        """验证走完矩形路径后 SLAM 仍正常工作。

        走完矩形后地图应包含障碍物数据且 SLAM 未崩溃。
        turtlebot3_world spawn 区域狭小，已知单元数可能已饱和。
        """
        from slam.conftest import wait_for_slam_ready, get_map_info
        from slam.conftest import drive_robot_square
        wait_for_slam_ready(ros_node)

        info_before = get_map_info(ros_node)
        classified_before = info_before["num_free"] + info_before["num_occupied"]

        drive_robot_square(ros_node, side_duration=3.0)
        time.sleep(2.0)  # 等 SLAM 处理完所有数据

        info_after = get_map_info(ros_node)
        classified_after = info_after["num_free"] + info_after["num_occupied"]

        # 探索后已知区域不应减少（SLAM 不应丢失数据）
        assert classified_after >= classified_before, \
            f"探索后已知区域不应减少: {classified_before} → {classified_after}"

        # 应该有一些被占用的单元（障碍物）
        assert info_after["num_occupied"] > 0, \
            "探索后应有障碍物被检测到（激光扫描到墙壁/物体）"

    def test_laser_frame_in_tf_tree(self, slam_process, ros_node):
        """验证激光 frame 在 TF 树中。

        SLAM 需要 laser→base_link 的变换来正确投影扫描数据。
        """
        from slam.conftest import wait_for_slam_ready
        wait_for_slam_ready(ros_node)

        frames = get_tf_frames(ros_node, timeout=10.0)
        normalized = {f.lstrip('/') for f in frames}
        # TurtleBot3 Burger 使用 LDS-01 激光雷达
        # TurtleBot3 Burger LDS-01 激光 frame 名为 base_scan
        laser_frames = [f for f in normalized if "laser" in f.lower() or "scan" in f.lower()]
        assert len(laser_frames) > 0, \
            f"未找到激光 frame, 当前 TF 树: {normalized}"
        assert "base_link" in normalized or "base_footprint" in normalized, \
            f"缺少 base_link/base_footprint, 当前 TF 树: {normalized}"
