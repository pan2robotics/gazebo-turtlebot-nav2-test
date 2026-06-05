"""集成测试专用 fixtures。

提供 Gazebo 仿真生命周期管理。
ROS 节点 fixture (ros_node, ros_context) 在根 conftest.py 中定义。
"""

import os
import pytest


@pytest.fixture(scope="session")
def gazebo_process(request):
    """启动 Gazebo 仿真进程（仅在 --gazebo 模式下）。

    用法:
        def test_my_feature(gazebo_process, ros_node):
            ...

    注意：
        这是一个 session 级别的 fixture，所有 gazebo 测试共享同一个仿真。
        这样避免反复启动/停止仿真的开销。
    """
    from common.gazebo_fixture import find_turtlebot3_world, GazeboInstance

    world_name = request.config.getoption("--world")
    world_path = find_turtlebot3_world(world_name)
    headless = os.environ.get("HEADLESS", "1") == "1"

    gz = GazeboInstance(world_path, headless=headless)
    gz.start(timeout=60)

    yield gz

    gz.stop()
