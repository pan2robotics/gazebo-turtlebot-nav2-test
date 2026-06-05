"""项目级共享配置。

所有测试目录共享的 pytest 选项、marker 定义和 ROS fixtures。
"""

import pytest

try:
    import rclpy
    from rclpy.node import Node
    _HAS_ROS = True
except ImportError:  # CI 环境无 ROS2，仍可运行 unit 测试
    _HAS_ROS = False


def pytest_addoption(parser):
    parser.addoption(
        "--gazebo",
        action="store_true",
        default=False,
        help="运行需要 Gazebo 仿真的集成测试",
    )
    parser.addoption(
        "--nav2",
        action="store_true",
        default=False,
        help="运行 Nav2 导航栈端到端测试（需要 Gazebo 已启动）",
    )
    parser.addoption(
        "--slam",
        action="store_true",
        default=False,
        help="运行 SLAM 建图测试（需要 Gazebo 已启动）",
    )
    parser.addoption(
        "--nav2-map",
        action="store",
        default="custom",
        choices=["empty", "custom"],
        help="Nav2 使用的地图: empty=自建空地图, custom=SLAM自建地图",
    )
    parser.addoption(
        "--world",
        action="store",
        default="empty_world",
        help="Gazebo world 名称（不含 .world 扩展名）",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "gazebo: 需要运行中的 Gazebo 仿真",
    )
    config.addinivalue_line(
        "markers",
        "nav2: 需要运行中的 Nav2 导航栈（依赖 Gazebo）",
    )
    config.addinivalue_line(
        "markers",
        "slam: 需要运行中的 SLAM 工具箱（依赖 Gazebo）",
    )


def pytest_collection_modifyitems(config, items):
    """如果未指定 --gazebo，跳过所有标记为 gazebo 的测试。"""
    if not config.getoption("--gazebo"):
        skip_gazebo = pytest.mark.skip(reason="需要 --gazebo 标志（启动 Gazebo 仿真）")
        for item in items:
            if "gazebo" in item.keywords:
                item.add_marker(skip_gazebo)

    if not config.getoption("--nav2"):
        skip_nav2 = pytest.mark.skip(reason="需要 --nav2 标志（启动 Nav2 导航栈）")
        for item in items:
            if "nav2" in item.keywords:
                item.add_marker(skip_nav2)

    if not config.getoption("--slam"):
        skip_slam = pytest.mark.skip(reason="需要 --slam 标志（启动 SLAM 工具箱）")
        for item in items:
            if "slam" in item.keywords:
                item.add_marker(skip_slam)


# ============================================================
# ROS2 Fixtures（所有测试目录共享）
# ============================================================


@pytest.fixture(scope="session")
def ros_context():
    """初始化 ROS2 上下文（整个测试会话共享）。"""
    if not _HAS_ROS:
        pytest.skip("ROS2 不可用（CI 环境）")
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def ros_node(ros_context):
    """为每个测试创建一个独立的 ROS2 节点。"""
    node = Node("test_node")
    yield node
    node.destroy_node()
