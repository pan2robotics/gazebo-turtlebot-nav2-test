# Gazebo + TurtleBot3 + Nav2 测试环境
# 用法:
#   docker build -t turtlebot3-test .
#   docker run -it --rm turtlebot3-test
#
# 容器内:
#   cd /workspace
#   python3 -m pytest unit/ -v                                   # 单元测试
#   python3 -m pytest integration/ performance/ robustness/ --gazebo -v

FROM osrf/ros:humble-desktop

ENV TURTLEBOT3_MODEL=waffle
ENV DEBIAN_FRONTEND=noninteractive

# 安装系统依赖和 ROS2 包
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-gazebo-ros-pkgs \
    ros-humble-turtlebot3-gazebo \
    ros-humble-turtlebot3-navigation2 \
    ros-humble-nav2-bringup \
    ros-humble-slam-toolbox \
    ros-humble-turtlebot3-teleop \
    python3-pip \
    python3-numpy \
    mesa-utils \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install pytest

# headless Gazebo 软件渲染
ENV LIBGL_ALWAYS_SOFTWARE=1

# 工作目录挂载点
WORKDIR /workspace
VOLUME ["/workspace"]

# 自动 source ROS2
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc

CMD ["/bin/bash"]
