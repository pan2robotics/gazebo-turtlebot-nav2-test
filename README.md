# Gazebo TurtleBot3 自动化测试系统

完整的机器人仿真测试框架，覆盖单元测试、集成测试、性能测试、鲁棒性测试、Nav2 端到端导航测试和 SLAM 建图测试，共 100 个测试用例。

## 目录结构

```
gazebo_turtlebot_nav2_test/
├── README.md
├── conftest.py                        # 全局 pytest 配置 (--gazebo / --nav2 选项)
├── pyproject.toml                     # Pytest 配置 (markers, testpaths)
├── .github/workflows/                 # CI (GitHub Actions)
├── common/                            # 共享工具库
│   ├── metrics.py                    # ATE/RPE/频率/路径指标
│   ├── topic_monitor.py             # Topic 等待/采集/TF 检查
│   ├── gazebo_fixture.py            # Gazebo 生命周期管理
│   └── nav2_fixture.py              # Nav2 导航栈生命周期管理
├── unit/                              # 单元测试 (无需仿真)
│   ├── test_odometry_model.py       # 里程计运动学模型
│   └── test_metrics.py              # 通用指标计算
├── integration/                       # 集成测试 (需 Gazebo)
│   ├── conftest.py                  # Fixtures (ROS节点, Gazebo进程)
│   ├── test_topic_flow.py           # Topic 数据流
│   └── test_tf_tree.py              # TF 坐标树
├── performance/                       # 性能测试 (需 Gazebo)
│   └── test_topic_performance.py    # 频率/延迟性能基线
├── robustness/                        # 鲁棒性测试 (需 Gazebo)
│   └── test_cmd_vel_stress.py       # 压力/边界值测试
├── nav2/                              # Nav2 导航栈测试 (需 Gazebo + Nav2)
│   ├── conftest.py                  # Nav2 专用 fixtures
│   ├── test_nav2_costmap.py         # 代价地图验证
│   ├── test_nav2_planner.py         # 全局路径规划测试
│   ├── test_nav2_e2e_navigation.py  # 端到端导航测试
│   ├── test_nav2_recovery.py        # 恢复行为测试
│   └── test_nav2_localization.py    # AMCL 定位测试
└── slam/                               # SLAM 建图测试 (需 Gazebo + SLAM)
    ├── conftest.py
    ├── test_slam_mapping.py          # 建图流程验证
    ├── test_slam_quality.py          # 地图质量评估
    └── test_slam_stability.py        # 长时间建图稳定性
```

## 快速开始

### 1. 环境要求

- Ubuntu 22.04 + ROS2 Humble
- Gazebo (ros-humble-gazebo-ros-pkgs)
- TurtleBot3 (turtlebot3_gazebo, turtlebot3_navigation2)
- Nav2 (nav2_bringup)
- SLAM Toolbox (slam_toolbox)
- Python 3.10+, pytest, numpy

**安装示例（已装 ROS2 的前提下）：**

```bash
sudo apt install ros-humble-gazebo-ros-pkgs ros-humble-turtlebot3-gazebo
sudo apt install ros-humble-turtlebot3-navigation2 ros-humble-nav2-bringup
sudo apt install ros-humble-slam-toolbox
pip install pytest numpy
```

### 2. Docker（无需手动配环境）

```bash
docker build -t turtlebot3-test .
docker run -it --rm -v $(pwd):/workspace turtlebot3-test
# 进去后 python3 -m pytest unit/ -v
```

### 3. 运行测试

```bash
# 单元测试（不需要仿真，随时跑）
python3 -m pytest unit/ -v

# 集成+性能+鲁棒性（需要先启动 Gazebo）
python3 -m pytest integration/ performance/ robustness/ --gazebo -v

# Nav2 导航测试（需要先启动 Gazebo + Nav2 栈）
python3 -m pytest nav2/ --gazebo --nav2 -v

# SLAM 建图测试（需要先启动 Gazebo + SLAM 工具箱）
python3 -m pytest slam/ --gazebo --slam -v
```

## 测试分层说明

| 层级 | 目录 | 依赖 | 速度 | 回答的问题 |
|------|------|------|------|-----------|
| 单元 | `unit/` | Python only | ms | 算法和模型计算是否正确？ |
| 集成 | `integration/` | Gazebo + ROS2 | min | 仿真各个组件是否正常联通？ |
| 性能 | `performance/` | Gazebo + ROS2 | min | 系统性能是否达标？ |
| 鲁棒性 | `robustness/` | Gazebo + ROS2 | min | 异常输入下系统是否稳定？ |
| Nav2 | `nav2/` | Gazebo + Nav2 | min | 导航栈从规划到执行的完整流程是否正常？ |
| SLAM | `slam/` | Gazebo + SLAM | min | 建图质量和长时间稳定性是否满足要求？ |

## 核心指标

测试系统关注以下指标：

- **ATE** (Absolute Trajectory Error): 全局轨迹误差
- **RPE** (Relative Pose Error): 局部帧间漂移
- **Topic 频率/抖动**: 消息发布的实时性
- **丢帧率**: 消息丢失比例
- **控制延迟**: cmd_vel 到 odom 响应时间
- **路径平滑度**: 导航路径的曲率变化
- **导航成功率**: N 次导航中成功到达目标的比例
- **路径效率**: 实际路径长度 / 直线距离
- **AMCL 协方差**: 定位不确定性的收敛情况

## 技术栈

- **仿真**: Gazebo + TurtleBot3
- **导航**: Nav2 (Planner / Controller / Costmap / AMCL / Recovery)
- **建图**: SLAM Toolbox (Online Async)
- **测试**: pytest (markers / fixtures / parametrize)
- **CI**: GitHub Actions (unit tests 自动化)
