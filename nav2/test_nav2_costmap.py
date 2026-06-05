"""Nav2 代价地图验证测试。

验证全局和局部代价地图的正确性：
- topic 正常发布
- 地图尺寸和分辨率合理
- 数据包含空闲/占用/未知区域
- 代价地图随激光数据更新

运行:
    pytest nav2/test_nav2_costmap.py --gazebo --nav2 -v

知识点:
    - 代价地图分层: static/obstacle/inflation layer
    - 全局代价地图: 固定坐标系(map), 覆盖整个已知区域
    - 局部代价地图: 滚动窗口(odom), 机器人周围 3mx3m
"""

import pytest
from nav2_msgs.msg import Costmap
from nav2_msgs.srv import GetCostmap
from nav_msgs.msg import OccupancyGrid
from common.topic_monitor import wait_for_topic, collect_messages
from common.metrics import FrequencyMonitor

pytestmark = [pytest.mark.gazebo, pytest.mark.nav2]


class TestGlobalCostmap:
    """全局代价地图测试。"""

    def test_global_costmap_publishes(self, nav2_process, ros_node):
        """验证全局代价地图 topic 正常发布。

        原理：
            global_costmap 由 map_server 提供的静态地图初始化，
            叠加激光扫描的障碍物层和膨胀层后发布。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        from nav2.conftest import nav2_qos
        msgs = wait_for_topic(
            ros_node, "/global_costmap/costmap_raw", Costmap,
            timeout=30, min_messages=1, qos=nav2_qos()
        )
        assert len(msgs) > 0, "未收到全局代价地图消息"

        costmap = msgs[0]
        meta = costmap.metadata
        assert meta.size_x > 0, "全局代价地图宽度应为正"
        assert meta.size_y > 0, "全局代价地图高度应为正"
        assert meta.resolution > 0, f"分辨率应 > 0, 实际 {meta.resolution}"

    def test_global_costmap_has_valid_data(self, nav2_process, ros_node):
        """验证全局代价地图包含有效数据。

        代价地图不应全为空(255)或全为未知(-1/255)。
        静态地图层应提供已知区域。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        from nav2.conftest import nav2_qos
        msgs = wait_for_topic(
            ros_node, "/global_costmap/costmap_raw", Costmap,
            timeout=30, min_messages=1, qos=nav2_qos()
        )
        costmap = msgs[-1].data

        total_cells = len(costmap)
        assert total_cells > 0, "代价地图为空"

        # 统计不同类型单元格
        free = sum(1 for c in costmap if c == 0)
        occupied = sum(1 for c in costmap if c > 0 and c < 254)
        unknown = sum(1 for c in costmap if c == 255)

        # 不能全为未知 — 静态地图应提供已知区域
        assert unknown < total_cells, "代价地图全为未知(255)，map_server 未正常加载"
        # 至少有一些空闲区域（空地图也是合法的）
        assert free > 0, "代价地图中应有空闲区域(可通行)"

    def test_global_costmap_frame_id(self, nav2_process, ros_node):
        """验证全局代价地图使用 map 坐标系。"""
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        from nav2.conftest import nav2_qos
        msgs = wait_for_topic(
            ros_node, "/global_costmap/costmap_raw", Costmap,
            timeout=30, min_messages=1, qos=nav2_qos()
        )
        frame = msgs[0].header.frame_id
        assert frame == "map", (
            f"全局代价地图 frame_id 应为 'map', 实际 '{frame}'"
        )


class TestLocalCostmap:
    """局部代价地图测试。"""

    def test_local_costmap_publishes(self, nav2_process, ros_node):
        """验证局部代价地图 topic 正常发布。"""
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        from nav2.conftest import nav2_qos
        msgs = wait_for_topic(
            ros_node, "/local_costmap/costmap_raw", Costmap,
            timeout=30, min_messages=1, qos=nav2_qos()
        )
        assert len(msgs) > 0, "未收到局部代价地图消息"

        costmap = msgs[0]
        meta = costmap.metadata
        assert meta.size_x > 0, "局部代价地图宽度应为正"
        assert meta.size_y > 0, "局部代价地图高度应为正"

    def test_local_costmap_is_rolling_window(self, nav2_process, ros_node):
        """验证局部代价地图使用滚动窗口(局部坐标 odom)。"""
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        from nav2.conftest import nav2_qos
        msgs = wait_for_topic(
            ros_node, "/local_costmap/costmap_raw", Costmap,
            timeout=30, min_messages=1, qos=nav2_qos()
        )
        frame = msgs[0].header.frame_id
        assert frame == "odom", (
            f"局部代价地图 frame_id 应为 'odom', 实际 '{frame}'"
        )


class TestMapTopic:
    """静态地图 topic 测试。"""

    def test_map_topic_publishes(self, nav2_process, ros_node):
        """验证 map_server 发布静态地图。

        原理：
            map_server 读取 pgm+yaml 地图文件，发布到 /map topic。
            这个地图是 AMCL 定位和全局规划的基准。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        from nav2.conftest import nav2_qos
        msgs = wait_for_topic(
            ros_node, "/map", OccupancyGrid,
            timeout=30, min_messages=1, qos=nav2_qos()
        )
        assert len(msgs) > 0, "未收到 /map 消息"

        map_msg = msgs[0]
        info = map_msg.info
        assert info.width > 0, f"地图宽度应为正, 实际 {info.width}"
        assert info.height > 0, f"地图高度应为正, 实际 {info.height}"
        assert info.resolution > 0, f"分辨率应 > 0, 实际 {info.resolution}"
        assert info.origin.position.x <= 0, (
            f"地图原点 x 通常≤0, 实际 {info.origin.position.x:.1f}"
        )


class TestCostmapUpdates:
    """代价地图更新测试。"""

    def test_costmap_data_not_stale(self, nav2_process, ros_node):
        """验证代价地图数据在持续更新(不是同一帧)。

        原理：
            代价地图随传感器数据持续更新，如果两帧 timestamp 相同，
            说明 costmap 没有正常运行更新循环。
        """
        from nav2.conftest import wait_for_nav2_ready
        wait_for_nav2_ready(ros_node)

        from nav2.conftest import nav2_qos
        messages = collect_messages(
            ros_node, "/global_costmap/costmap_raw", Costmap,
            duration=5.0, qos=nav2_qos()
        )
        assert len(messages) >= 2, "5秒内至少应收到2条costmap消息"

        first_stamp = messages[0].header.stamp
        last_stamp = messages[-1].header.stamp
        t1 = first_stamp.sec + first_stamp.nanosec * 1e-9
        t2 = last_stamp.sec + last_stamp.nanosec * 1e-9

        assert t2 > t1, (
            f"代价地图时间应递增: t1={t1:.3f}, t2={t2:.3f}"
        )
