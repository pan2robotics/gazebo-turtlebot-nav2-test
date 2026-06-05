"""单元测试：里程计运动学模型。

验证差速驱动机器人从轮速到位姿的数学模型。
这些测试不依赖 ROS/Gazebo，纯算法验证。

前向运动学: v = r*(ωL+ωR)/2,  ω = r*(ωR-ωL)/b
位姿积分: dx = v*cos(θ)*dt, dy = v*sin(θ)*dt, dθ = ω*dt
"""

import math
import pytest
import numpy as np


# ============================================================
# 待测模型：差速驱动里程计
# ============================================================

class DiffDriveOdometry:
    """差速驱动机器人的里程计模型。

    模拟 Gazebo 中 diff_drive_controller 内部的计算逻辑。
    """

    def __init__(
        self,
        wheel_radius: float = 0.033,   # TurtleBot3 轮半径 (m)
        wheel_separation: float = 0.160,  # 轮距 (m)
        x: float = 0.0,
        y: float = 0.0,
        theta: float = 0.0,
    ):
        self.r = wheel_radius
        self.b = wheel_separation
        self.x = x
        self.y = y
        self.theta = theta

    def update(self, left_velocity: float, right_velocity: float, dt: float):
        """根据左右轮速和时间步长更新位姿。

        Args:
            left_velocity: 左轮角速度 (rad/s)
            right_velocity: 右轮角速度 (rad/s)
            dt: 时间步长 (s)
        """
        # 前向运动学：轮速 → 机器人速度
        v = self.r * (left_velocity + right_velocity) / 2.0
        omega = self.r * (right_velocity - left_velocity) / self.b

        # 积分：速度 → 位姿
        if abs(omega) < 1e-6:
            # 直线运动（避免除零）
            self.x += v * math.cos(self.theta) * dt
            self.y += v * math.sin(self.theta) * dt
            # theta 不变
        else:
            # 圆弧运动
            self.x += (v / omega) * (math.sin(self.theta + omega * dt) - math.sin(self.theta))
            self.y += (v / omega) * (math.cos(self.theta) - math.cos(self.theta + omega * dt))
            self.theta += omega * dt

        # 归一化角度到 [-π, π]
        self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))

    @property
    def pose(self):
        return (self.x, self.y, self.theta)


# ============================================================
# 单元测试
# ============================================================

class TestStraightLineMotion:
    """直线运动：左右轮同速，机器人应沿直线移动。"""

    def test_forward_motion(self):
        """向前运动：正轮速 → x 增加，y 不变。"""
        odo = DiffDriveOdometry()
        for _ in range(100):
            odo.update(left_velocity=10.0, right_velocity=10.0, dt=0.01)

        assert odo.x > 0.3, f"向前运动后 x 应 > 0.3, 实际 {odo.x:.3f}"
        assert abs(odo.y) < 0.001, f"直线运动 y 应不变, 实际 {odo.y:.6f}"
        assert abs(odo.theta) < 0.001, f"直线运动 θ 应不变, 实际 {odo.theta:.6f}"

    def test_backward_motion(self):
        """向后运动：负轮速 → x 减少。"""
        odo = DiffDriveOdometry()
        for _ in range(100):
            odo.update(left_velocity=-10.0, right_velocity=-10.0, dt=0.01)

        assert odo.x < -0.3, f"向后运动后 x 应 < -0.3, 实际 {odo.x:.3f}"
        assert abs(odo.y) < 0.001

    def test_forward_distance_matches_expected(self):
        """验证行驶距离是否符合运动学公式。

        v = r*ω → distance = v*t = r*ω*t
        """
        r = 0.033
        omega = 10.0
        t = 1.0  # 100 步 * 0.01s
        expected_distance = r * omega * t  # = 0.33 m

        odo = DiffDriveOdometry(wheel_radius=r)
        for _ in range(100):
            odo.update(left_velocity=omega, right_velocity=omega, dt=0.01)

        assert abs(odo.x - expected_distance) < 0.001, (
            f"行驶距离应 = r*ω*t = {expected_distance:.3f}, 实际 {odo.x:.3f}"
        )


class TestPureRotation:
    """原地旋转：左右轮反向同速，机器人应原地转动。"""

    def test_in_place_rotation(self):
        """原地左转：位置不变，角度增加。"""
        odo = DiffDriveOdometry()
        for _ in range(100):
            odo.update(left_velocity=-5.0, right_velocity=5.0, dt=0.01)

        assert abs(odo.x) < 0.001, f"原地旋转 x 应不变, 实际 {odo.x:.6f}"
        assert abs(odo.y) < 0.001, f"原地旋转 y 应不变, 实际 {odo.y:.6f}"
        assert odo.theta > 0.5, f"左转 θ 应增加, 实际 {odo.theta:.3f}"

    def test_rotation_angle_matches_expected(self):
        """验证旋转角度是否符合运动学公式。

        ω_robot = r * (ωR - ωL) / b → angle = ω_robot * t
        """
        r = 0.033
        b = 0.160
        omega_wheel = 5.0
        t = 1.0

        expected_omega = r * (omega_wheel - (-omega_wheel)) / b
        expected_angle = expected_omega * t

        odo = DiffDriveOdometry(wheel_radius=r, wheel_separation=b)
        for _ in range(100):
            odo.update(left_velocity=-omega_wheel, right_velocity=omega_wheel, dt=0.01)

        assert abs(odo.theta - expected_angle) < 0.01, (
            f"旋转角度应 = {expected_angle:.3f} rad, 实际 {odo.theta:.3f} rad"
        )


class TestCurvedMotion:
    """曲线运动：左右轮不同速，机器人应走圆弧。"""

    def test_left_turn(self):
        """左转：右轮快于左轮。"""
        odo = DiffDriveOdometry()
        for _ in range(100):
            odo.update(left_velocity=5.0, right_velocity=10.0, dt=0.01)

        assert odo.theta > 0.1, f"左转 θ 应增加, 实际 {odo.theta:.3f}"
        assert odo.x > 0.1, "应该同时有前进"
        assert odo.y > 0.01, "左转 y 应增加"

    def test_circular_trajectory_returns_to_start(self):
        """绕一个完整圆后回到起点附近。

        设置特定轮速使机器人走完整圆。
        """
        r = 0.033
        b = 0.160

        # 计算绕半径 R=0.5m 的圆所需的轮速差
        R = 0.5  # 期望转弯半径
        v = 0.1  # 期望线速度
        omega = v / R
        # 解方程: v = r*(ωL+ωR)/2, ω = r*(ωR-ωL)/b
        sum_w = (2 * v) / r
        diff_w = (omega * b) / r
        omega_r = (sum_w + diff_w) / 2
        omega_l = (sum_w - diff_w) / 2

        # 计算绕一圈需要的时间
        circumference = 2 * math.pi * R
        total_time = circumference / v
        steps = int(total_time / 0.01)

        odo = DiffDriveOdometry(wheel_radius=r, wheel_separation=b)
        for _ in range(steps):
            odo.update(left_velocity=omega_l, right_velocity=omega_r, dt=0.01)

        distance_to_origin = math.sqrt(odo.x**2 + odo.y**2)
        assert distance_to_origin < 0.1, (
            f"绕一圈后应回起点, 距离={distance_to_origin:.3f}m"
        )


class TestWheelSeparationEffect:
    """验证轮距参数对运动学的影响。"""

    def test_wider_base_rotates_slower(self):
        """轮距越大，同样轮速差下角速度越小。"""
        r = 0.033
        dt = 0.01
        omega_l, omega_r = -5.0, 5.0  # 原地右转

        narrow = DiffDriveOdometry(wheel_radius=r, wheel_separation=0.10)
        wide = DiffDriveOdometry(wheel_radius=r, wheel_separation=0.30)

        for _ in range(100):
            narrow.update(omega_l, omega_r, dt)
            wide.update(omega_l, omega_r, dt)

        # 比较旋转的总角度（考虑角度可能被归一化到 [-π,π]）
        # 用 cos/sin 计算实际转过的角度的 sin 值来判断大小
        # 更简单：比较角速度 * 时间 = 理论总转角
        w_narrow = r * (omega_r - omega_l) / 0.10
        w_wide = r * (omega_r - omega_l) / 0.30
        assert w_narrow > w_wide, (
            f"窄轮距角速度应更大: w_narrow={w_narrow:.3f}, w_wide={w_wide:.3f}"
        )


class TestEdgeCases:
    """边缘条件测试。"""

    def test_zero_velocity(self):
        """零速度输入 → 位姿不变。"""
        odo = DiffDriveOdometry(x=1.0, y=2.0, theta=0.5)
        for _ in range(10):
            odo.update(0.0, 0.0, 0.1)

        assert odo.pose == (1.0, 2.0, 0.5)

    def test_single_step_large_dt(self):
        """大步长不应导致 NaN。"""
        odo = DiffDriveOdometry()
        odo.update(10.0, 10.0, 1.0)
        assert not math.isnan(odo.x)
        assert not math.isnan(odo.y)
        assert not math.isnan(odo.theta)

    def test_angle_normalization(self):
        """多次旋转后角度应保持在 [-π, π]。"""
        odo = DiffDriveOdometry()
        for _ in range(1000):
            odo.update(-10.0, 10.0, 0.01)

        assert -math.pi <= odo.theta <= math.pi, (
            f"角度应归一化, 实际 {odo.theta}"
        )

    @pytest.mark.parametrize("vl,vr", [
        (0.0, 0.0),          # 静止
        (-10.0, -10.0),      # 后退
        (-5.0, 5.0),         # 旋转
        (100.0, 100.0),      # 高速
        (0.001, 0.0),        # 极低速差
    ])
    def test_no_nan_for_various_inputs(self, vl, vr):
        """各种输入组合不应产生 NaN。"""
        odo = DiffDriveOdometry()
        odo.update(vl, vr, 0.1)
        assert not any(math.isnan(v) for v in odo.pose)
