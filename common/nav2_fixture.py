"""Nav2 导航栈生命周期管理。

为 Nav2 测试提供 fixture 式的启动/停止管理。
在已有 Gazebo 仿真的基础上启动 Nav2 导航栈。
"""

import os
import subprocess
import signal
import time
from typing import Optional


class Nav2Instance:
    """管理 Nav2 导航栈进程。

    用法：
        nav2 = Nav2Instance(map_path, params_path)
        nav2.start()
        # ... 运行测试 ...
        nav2.stop()
    """

    def __init__(
        self,
        map_path: str,
        params_path: str,
        timeout: float = 60.0,
    ):
        """初始化 Nav2 实例。

        Args:
            map_path: map.yaml 的完整路径
            params_path: nav2_params.yaml 的完整路径
            timeout: 等待 Nav2 就绪的超时时间
        """
        self.map_path = map_path
        self.params_path = params_path
        self.timeout = timeout
        self._process: Optional[subprocess.Popen] = None

    def start(self) -> None:
        """启动 Nav2 导航栈。

        原理：
            使用 ros2 launch nav2_bringup bringup_launch.py 启动所有 Nav2 节点。
            autostart:=true 让 lifecycle manager 自动激活所有节点。
            use_sim_time:=true 使用 Gazebo 发布的 /clock。
        """
        if not os.path.exists(self.map_path):
            raise FileNotFoundError(f"Map 文件不存在: {self.map_path}")
        if not os.path.exists(self.params_path):
            raise FileNotFoundError(f"Params 文件不存在: {self.params_path}")

        env = os.environ.copy()
        env["TURTLEBOT3_MODEL"] = "burger"

        cmd = [
            "ros2", "launch", "nav2_bringup", "bringup_launch.py",
            f"map:={self.map_path}",
            f"params_file:={self.params_path}",
            "use_sim_time:=true",
            "autostart:=true",
        ]

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            preexec_fn=os.setsid,
        )

    def stop(self) -> None:
        """停止 Nav2 并清理所有子进程。"""
        if self._process is not None:
            try:
                os.killpg(os.getpgid(self._process.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(self._process.pid), signal.SIGKILL)
                self._process.wait(timeout=5)
            self._process = None


def find_nav2_params(model: str = "burger") -> str:
    """查找 TurtleBot3 Nav2 参数文件。

    Args:
        model: TurtleBot3 型号 (burger/waffle/waffle_pi)

    Returns:
        params yaml 文件的绝对路径
    """
    base = "/opt/ros/humble/share/turtlebot3_navigation2/param/humble"
    path = os.path.join(base, f"{model}.yaml")
    if not os.path.exists(path):
        # fallback to non-humble directory
        path = os.path.join(
            "/opt/ros/humble/share/turtlebot3_navigation2/param",
            f"{model}.yaml"
        )
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 Nav2 参数文件: {path}")
    return path


def find_turtlebot3_map() -> str:
    """查找 TurtleBot3 地图文件。

    Returns:
        map.yaml 的绝对路径
    """
    path = "/opt/ros/humble/share/turtlebot3_navigation2/map/map.yaml"
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到地图文件: {path}")
    return path


def find_project_map() -> str:
    """查找本项目自建的空地图文件。

    Returns:
        maps/empty_map.yaml 的绝对路径
    """
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "maps", "empty_map.yaml"
    )
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到项目地图文件: {path}")
    return path


def find_custom_map() -> str:
    """查找 SLAM 自建的 turtlebot3_world 地图。

    Returns:
        maps/turtlebot3_custom_map.yaml 的绝对路径
    """
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "maps", "turtlebot3_custom_map.yaml"
    )
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到自定义地图文件: {path}")
    return path
