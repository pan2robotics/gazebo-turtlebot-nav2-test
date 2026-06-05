"""Gazebo 仿真生命周期管理。

为测试提供 fixture 式的 Gazebo 启动/停止管理。
在 CI (headless) 和本地 (GUI) 环境下都能使用。
"""

import os
import subprocess
import signal
import time
from typing import Optional


class GazeboInstance:
    """管理一个 Gazebo 仿真进程。

    用法：
        gz = GazeboInstance(world_path)
        gz.start()
        # ... 运行测试 ...
        gz.stop()
    """

    def __init__(
        self,
        world_path: str,
        headless: bool = True,
        gzclient: bool = False,
    ):
        """初始化 Gazebo 实例。

        Args:
            world_path: .world 文件的完整路径
            headless: True = 无 GUI (CI 用), False = 有 GUI (本地调试)
            gzclient: 是否另外启动 gzclient
        """
        self.world_path = world_path
        self.headless = headless
        self.gzclient = gzclient
        self._process: Optional[subprocess.Popen] = None
        self._client_process: Optional[subprocess.Popen] = None

    def start(self, timeout: float = 30.0) -> None:
        """启动 Gazebo 仿真。

        原理：
            gzserver 是 Gazebo 的物理引擎进程，负责物理计算和传感器仿真。
            headless 模式下只启动 gzserver，不渲染图形。

        Args:
            timeout: 等待仿真启动的超时时间
        """
        if not os.path.exists(self.world_path):
            raise FileNotFoundError(f"World 文件不存在: {self.world_path}")

        # 设置模型路径
        env = os.environ.copy()
        model_paths = [
            "/opt/ros/humble/share/turtlebot3_gazebo/models",
            os.path.expanduser("~/.gazebo/models"),
        ]
        existing = env.get("GAZEBO_MODEL_PATH", "")
        if existing:
            model_paths.append(existing)
        env["GAZEBO_MODEL_PATH"] = ":".join(model_paths)

        cmd = ["gzserver", "--verbose", self.world_path]
        if not self.headless:
            cmd = ["gazebo", self.world_path]

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            preexec_fn=os.setsid,  # 方便后续 kill 整个进程组
        )

        # 等待仿真启动（简单轮询 gzserver 进程存活）
        for _ in range(int(timeout * 10)):
            if self._process.poll() is not None:
                stderr = self._process.stderr.read().decode() if self._process.stderr else ""
                raise RuntimeError(f"Gazebo 进程异常退出: {stderr[-500:]}")
            time.sleep(0.1)

    def stop(self) -> None:
        """停止 Gazebo 仿真并清理所有子进程。"""
        if self._process is not None:
            try:
                os.killpg(os.getpgid(self._process.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            self._process.wait(timeout=10)
            self._process = None

        if self._client_process is not None:
            self._client_process.terminate()
            self._client_process = None


def find_turtlebot3_world(world_name: str = "turtlebot3_world") -> str:
    """查找 TurtleBot3 world 文件的完整路径。

    Args:
        world_name: world 文件名（不含扩展名），可选:
            - turtlebot3_world
            - turtlebot3_house
            - turtlebot3_autorace_2020
            - empty_world

    Returns:
        world 文件的绝对路径
    """
    worlds_dir = "/opt/ros/humble/share/turtlebot3_gazebo/worlds"
    path = os.path.join(worlds_dir, f"{world_name}.world")

    if not os.path.exists(path):
        available = os.listdir(worlds_dir)
        raise FileNotFoundError(
            f"找不到 world '{world_name}'\n"
            f"可用: {[f.replace('.world','') for f in available if f.endswith('.world')]}"
        )
    return path
