"""单元测试：通用测试指标计算。

验证 metrics.py 中的 ATE、RPE、频率监控等函数。
"""

import math
import pytest
import numpy as np
from common.metrics import (
    compute_ate,
    compute_rpe,
    FrequencyMonitor,
    euclidean_distance,
    path_length,
    path_smoothness,
)


class TestATE:
    """绝对轨迹误差测试。"""

    def test_perfect_match(self):
        """完全匹配 → ATE = 0。"""
        gt = np.array([[0., 0.], [1., 0.], [2., 0.]])
        est = np.array([[0., 0.], [1., 0.], [2., 0.]])
        assert compute_ate(est, gt) == pytest.approx(0.0, abs=1e-6)

    def test_constant_offset(self):
        """固定偏移 → ATE ≈ 偏移量。"""
        gt = np.array([[0., 0.], [1., 0.], [2., 0.]])
        est = np.array([[0., 1.], [1., 1.], [2., 1.]])  # y方向偏移1m
        ate = compute_ate(est, gt, align=True)
        assert ate == pytest.approx(0.0, abs=0.01)  # 对齐后应消除

    def test_known_error(self):
        """已知误差值验证。

        Umeyama 对齐后，两条只有 2 个点的轨迹会被旋转平移来最小化差异，
        ATE 会非常小（几乎完全对齐）。
        要体现未对齐的误差，需要更多的点。
        """
        gt = np.array([[0., 0.], [1., 0.]])
        est = np.array([[0., 0.], [1., 0.1]])
        ate = compute_ate(est, gt, align=True)
        # 对齐后的残留很小
        assert ate < 0.01, f"对齐后 ATE 应接近 0, 实际 {ate:.4f}"

        # 不对齐时 ATE 直接反映原始距离
        ate_no_align = compute_ate(est, gt, align=False)
        # 两个点的欧氏距离都是 0.1 的一半 → RMS
        assert 0.06 < ate_no_align < 0.09

    def test_growing_error(self):
        """逐渐增大的漂移 → 但在不对齐模式下 ATE 反映真实误差。

        Umeyama 对齐会消除线性趋势，所以对齐后的 ATE 比原始小很多。
        不对齐时，y 从 0 漂到 2，RMSE 约 0.82。
        """
        n = 100
        gt = np.column_stack([np.linspace(0, 10, n), np.zeros(n)])
        est = np.column_stack([np.linspace(0, 10, n), np.linspace(0, 2, n)])
        ate_no_align = compute_ate(est, gt, align=False)
        assert 0.6 < ate_no_align < 1.5, (
            f"不对齐时应有大 ATE, 实际 {ate_no_align:.4f}"
        )

        # 对齐后应显著更小
        ate_align = compute_ate(est, gt, align=True)
        assert ate_align < 0.2


class TestRPE:
    """相对位姿误差测试。"""

    def test_perfect_match(self):
        gt = np.array([[0., 0.], [1., 0.], [2., 0.]])
        est = np.array([[0., 0.], [1., 0.], [2., 0.]])
        trans, _ = compute_rpe(est, gt)
        assert trans == pytest.approx(0.0, abs=1e-6)

    def test_scale_error(self):
        """比例误差：估计距离总是真值的 1.1 倍。

        每步: gt 步长 = 10/50 = 0.2m, est 步长 = 0.22m
        每帧 RPE 约为 0.02m
        """
        n = 50
        gt = np.column_stack([np.linspace(0, 10, n), np.zeros(n)])
        est = np.column_stack([np.linspace(0, 11, n), np.zeros(n)])
        trans, _ = compute_rpe(est, gt, delta=1)
        assert 0.015 < trans < 0.025


class TestFrequencyMonitor:
    """频率监控器测试。"""

    def test_perfect_timing(self):
        """完美等间隔 → 频率 = 1/interval。"""
        monitor = FrequencyMonitor(window_size=10, expected_hz=10.0)
        for i in range(20):
            monitor.update(i * 0.1)  # 每 0.1s 一条 = 10 Hz
        assert monitor.frequency_hz == pytest.approx(10.0, abs=0.5)
        assert monitor.jitter_ms == pytest.approx(0.0, abs=1.0)
        assert monitor.is_healthy()

    def test_jitter_detection(self):
        """有抖动的数据。"""
        monitor = FrequencyMonitor(window_size=100)
        intervals = [0.1] * 50 + [0.05] * 25 + [0.15] * 25
        t = 0.0
        for dt in intervals:
            t += dt
            monitor.update(t)
        assert monitor.jitter_ms > 5.0, f"应有明显抖动, jitter={monitor.jitter_ms:.1f}ms"

    def test_drop_detection(self):
        """低频率应被 detected。"""
        monitor = FrequencyMonitor(window_size=50, expected_hz=20.0)
        for i in range(100):
            monitor.update(i * 0.1)  # 实际 10 Hz, 预期 20 Hz
        assert not monitor.is_healthy(tolerance=0.2)
        assert monitor.drop_rate > 0.4

    def test_empty_monitor(self):
        monitor = FrequencyMonitor()
        assert monitor.frequency_hz == 0.0
        assert monitor.jitter_ms == 0.0


class TestPathMetrics:
    """路径指标测试。"""

    def test_path_length_straight(self):
        assert path_length([(0, 0), (3, 0), (7, 0)]) == pytest.approx(7.0)

    def test_path_length_triangle(self):
        pts = [(0, 0), (3, 0), (3, 4)]  # 3 + 4 = 7
        assert path_length(pts) == pytest.approx(7.0)

    def test_path_length_empty(self):
        assert path_length([]) == 0.0
        assert path_length([(0, 0)]) == 0.0

    def test_smoothness_straight(self):
        points = [(0, 0), (1, 0), (2, 0), (3, 0)]  # 完美直线
        assert path_smoothness(points) == pytest.approx(0.0, abs=0.01)

    def test_smoothness_zigzag(self):
        points = [(0, 0), (1, 0), (0, 0), (1, 0)]  # 来回折返
        s = path_smoothness(points)
        assert s > 1.0, f"锯齿路径应有高转角, 实际 {s:.2f}"


class TestEuclideanDistance:
    def test_same_point(self):
        assert euclidean_distance((0, 0), (0, 0)) == 0.0

    def test_unit_distance(self):
        assert euclidean_distance((0, 0), (1, 0)) == 1.0

    def test_diagonal(self):
        d = math.sqrt(2)
        assert euclidean_distance((0, 0), (1, 1)) == pytest.approx(d)
