"""集成测试：TF 坐标变换树验证。

TF 树是机器人系统中的关键数据结构——所有传感器的坐标都需要靠 TF
才能变换到全局坐标系。如果 TF 树断链，导航一定失败。

运行:
    pytest integration/test_tf_tree.py --gazebo -v

关键 frame: base_link, odom, laser, imu_link
"""

import pytest
from common.topic_monitor import get_tf_frames

pytestmark = pytest.mark.gazebo


REQUIRED_FRAMES = [
    "odom",           # 里程计原点
    "base_footprint", # 机器人投影到地面
    "base_link",      # 机器人本体参考点
]


class TestTFStructure:
    """TF 树结构完整性测试。"""

    def test_required_frames_exist(self, ros_node):
        """验证所有必需的 frame 都在 TF 树中。

        缺少任何一个 frame 都会导致导航失败。

        注意：TF frame 可能带或不带前缀 '/'（如 '/base_link' vs 'base_link'），
        比较时需要归一化。
        """
        frames = get_tf_frames(ros_node, timeout=30)
        # 归一化：去掉前缀 '/' 便于比较
        normalized = {f.lstrip('/') for f in frames}

        assert len(normalized) > 0, "TF 树为空，可能仿真未正确启动"

        missing = [f for f in REQUIRED_FRAMES if f not in normalized]
        assert len(missing) == 0, (
            f"缺少 TF frame: {missing}\n"
            f"存在的 frame: {sorted(normalized)}"
        )

    def test_laser_frame_exists(self, ros_node):
        """验证激光雷达 frame 存在。

        激光雷达数据需要从 sensor frame 变换到 base_link。
        TurtleBot3 的激光 frame 叫 'base_scan'。
        """
        frames = get_tf_frames(ros_node, timeout=30)
        normalized = {f.lstrip('/') for f in frames}

        # TurtleBot3 用 base_scan；通用的搜索包括 "scan" 和 "laser"
        sensor_frames = [
            f for f in normalized
            if "scan" in f.lower() or "laser" in f.lower()
        ]
        assert len(sensor_frames) > 0, (
            f"未发现激光/扫描 frame, 存在的 frame: {sorted(normalized)}"
        )

    def test_imu_frame_exists(self, ros_node):
        """验证 IMU frame (imu_link) 在 TF 树中。"""
        frames = get_tf_frames(ros_node, timeout=30)
        normalized = {f.lstrip('/') for f in frames}
        assert "imu_link" in normalized, f"imu_link 缺失, TF 树: {normalized}"
