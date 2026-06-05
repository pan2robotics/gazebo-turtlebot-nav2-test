"""SLAM 建图质量测试。

验证 slam_toolbox 建图质量指标：
- 回环闭合检测（loop closure）
- 地图一致性
- 已知区域覆盖率
- 障碍物检测准确性

运行:
    pytest slam/test_slam_quality.py --gazebo --slam -v
"""

import time
import math
import pytest
from nav_msgs.msg import OccupancyGrid
from common.topic_monitor import wait_for_topic, collect_messages

pytestmark = [pytest.mark.gazebo, pytest.mark.slam]


class TestSlamLoopClosure:
    """回环闭合测试。"""

    def test_figure8_loop_closure_tf_stable(self, slam_process, ros_node):
        """验证 8 字形回环后 map->odom TF 不会漂移过大。

        原理：
            机器人走 8 字形回到起点附近时，SLAM 应识别回环，
            map->odom 的平移应相对稳定，不会无限增长。
            如果漂移过大，说明 SLAM 定位质量差。
        """
        from slam.conftest import wait_for_slam_ready
        from slam.conftest import drive_robot_figure8
        wait_for_slam_ready(ros_node)

        # 记录初始 map->odom
        import rclpy
        from tf2_msgs.msg import TFMessage

        def get_map_to_odom():
            """从 /tf 中提取最新的 map→odom 变换。"""
            msgs = collect_messages(ros_node, "/tf", TFMessage, duration=2.0)
            for msg in reversed(msgs):
                for t in msg.transforms:
                    if (t.header.frame_id.rstrip('/') == "map" and
                            t.child_frame_id.rstrip('/') == "odom"):
                        return (t.transform.translation.x,
                                t.transform.translation.y)
            return None

        initial = get_map_to_odom()
        assert initial is not None, "未找到初始 map→odom TF"

        # 走 8 字形路径 2 圈（增加回环机会）
        for _ in range(2):
            drive_robot_figure8(ros_node, segment_duration=2.5)
            time.sleep(1.0)

        current = get_map_to_odom()
        assert current is not None, "回环后未找到 map→odom TF"

        # map→odom 的漂移应在合理范围（< 2m）
        drift = math.hypot(current[0] - initial[0], current[1] - initial[1])
        assert drift < 2.0, \
            f"回环后 map→odom 漂移过大: {drift:.3f}m (阈值 2.0m)"

    def test_map_occupancy_ratio_reasonable(self, slam_process, ros_node):
        """验证地图占用率在合理范围。

        典型室内环境：5-15% 占用（墙壁+障碍物），其余为自由空间。
        如果占用率过高或过低说明建图异常。
        """
        from slam.conftest import wait_for_slam_ready, get_map_info
        from slam.conftest import drive_robot_square
        wait_for_slam_ready(ros_node)

        drive_robot_square(ros_node, side_duration=3.0)
        time.sleep(2.0)

        info = get_map_info(ros_node)
        assert info is not None

        total = info["num_free"] + info["num_occupied"]
        if total > 0:
            occupancy_ratio = info["num_occupied"] / total
            # 占用率应在合理范围（tight corridor 可达 50%）
            assert 0.005 <= occupancy_ratio <= 0.55, \
                f"占用率异常: {occupancy_ratio:.2%} (阈值 0.5%–55%)"


class TestSlamMapConsistency:
    """地图一致性测试。"""

    def test_no_duplicate_walls_when_revisiting(self, slam_process, ros_node):
        """验证重复访问同一区域不会产生重叠墙壁。

        原理：
            SLAM 应对齐新旧扫描数据，不应在已有墙壁旁再建一层墙壁。
            验证方法：回到初始区域后，占用单元数不应翻倍增加。
        """
        from slam.conftest import wait_for_slam_ready, get_map_info
        from slam.conftest import publish_cmd_vel
        wait_for_slam_ready(ros_node)

        # 阶段 1：前进一段距离并记录占用单元数
        publish_cmd_vel(ros_node, linear_x=0.15, angular_z=0.0, duration=3.0)
        time.sleep(1.0)
        info_after_first = get_map_info(ros_node)
        occupied_first = info_after_first["num_occupied"]

        # 阶段 2：转向并前进（继续探索新区域）
        publish_cmd_vel(ros_node, linear_x=0.0, angular_z=0.5, duration=math.pi)
        time.sleep(0.5)
        publish_cmd_vel(ros_node, linear_x=0.15, angular_z=0.0, duration=2.0)
        time.sleep(1.0)
        info_after_second = get_map_info(ros_node)
        occupied_second = info_after_second["num_occupied"]

        # 阶段 3：掉头回到初始区域
        publish_cmd_vel(ros_node, linear_x=0.0, angular_z=0.5, duration=math.pi)
        time.sleep(0.5)
        publish_cmd_vel(ros_node, linear_x=0.15, angular_z=0.0, duration=2.0)
        time.sleep(1.0)
        info_after_return = get_map_info(ros_node)
        occupied_return = info_after_return["num_occupied"]

        # 返回后占用单元不应比阶段 2 显著增加（< 50% 增长）
        max_expected = occupied_second * 1.5 if occupied_second > 0 else occupied_first * 2.0
        assert occupied_return <= max_expected, \
            f"返回区域后占用单元异常增长: 阶段2={occupied_second}, 返回后={occupied_return}"

    def test_map_data_not_corrupted(self, slam_process, ros_node):
        """验证 /map 消息数据完整、未被损坏。

        地图应包含有效的 occupancy 值（0=free, 100=occupied, -1=unknown）。
        """
        from slam.conftest import wait_for_slam_ready, get_map_info
        wait_for_slam_ready(ros_node)

        from slam.conftest import publish_cmd_vel
        publish_cmd_vel(ros_node, linear_x=0.1, angular_z=0.0, duration=3.0)
        time.sleep(3.0)

        info = get_map_info(ros_node)
        assert info is not None, "未收到 /map 数据"

        # 所有 occupancy 值必须在合法范围 {-1, 0..100}
        msgs = wait_for_topic(ros_node, "/map", OccupancyGrid, timeout=15, min_messages=1)
        data = msgs[0].data
        for i, v in enumerate(data):
            assert v in (-1,) + tuple(range(0, 101)), \
                f"非法 occupancy 值 {v} 在索引 {i}"
