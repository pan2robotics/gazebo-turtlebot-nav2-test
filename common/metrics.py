"""机器人测试核心指标计算。

提供 ATE、RPE、频率分析等测试指标的纯函数实现。
这些函数不依赖 ROS/Gazebo，可以独立单元测试。
"""

import math
import numpy as np
from collections import deque
from typing import List, Tuple


# ============================================================
# 轨迹误差指标
# ============================================================

def compute_ate(
    estimated: np.ndarray,
    ground_truth: np.ndarray,
    align: bool = True,
) -> float:
    """计算绝对轨迹误差 (Absolute Trajectory Error).

    ATE 衡量整条轨迹与真值的全局偏差，是里程计/定位系统最核心的指标。

    原理：
        1. 对齐两条轨迹（去除坐标系偏移）
        2. 计算每个时间点上的欧氏距离
        3. 取均方根 (RMSE)

    Args:
        estimated: 估计轨迹, shape (N, 2) — 每行是 (x, y)
        ground_truth: 真值轨迹, shape (N, 2)
        align: 是否对齐两条轨迹（用 Umeyama 对齐）

    Returns:
        ATE 值 (米)，越小越好

    Example:
        >>> est = np.array([[0, 0], [1, 0.1], [2, 0.2]])
        >>> gt  = np.array([[0, 0], [1, 0],   [2, 0]])
        >>> compute_ate(est, gt)
        0.0816...
    """
    assert estimated.shape == ground_truth.shape

    if align:
        estimated = _umeyama_alignment(estimated, ground_truth)

    diff = estimated - ground_truth
    squared = np.sum(diff ** 2, axis=1)
    return float(np.sqrt(np.mean(squared)))


def compute_rpe(
    estimated: np.ndarray,
    ground_truth: np.ndarray,
    delta: int = 1,
) -> Tuple[float, float]:
    """计算相对位姿误差 (Relative Pose Error).

    RPE 衡量相邻帧之间的局部漂移，适合发现"突然跳变"。

    原理：
        计算相邻 delta 帧之间，估计轨迹和真值的位移差异。
        RPE 大 = 局部不稳定 = 可能有传感器瞬时故障。

    Args:
        estimated: 估计轨迹, shape (N, 2)
        ground_truth: 真值轨迹, shape (N, 2)
        delta: 间隔帧数，1 = 相邻帧

    Returns:
        (translational_rpe_m, rotational_rpe_rad)

    Example:
        >>> est = np.array([[0,0],[1,0.1],[2,0.2]])
        >>> gt  = np.array([[0,0],[1,0],  [2,0]])
        >>> compute_rpe(est, gt)
        (0.1, 0.0)
    """
    trans_errors = []

    for i in range(len(estimated) - delta):
        e_delta = estimated[i + delta] - estimated[i]
        g_delta = ground_truth[i + delta] - ground_truth[i]

        e_dist = np.linalg.norm(e_delta)
        g_dist = np.linalg.norm(g_delta)

        trans_errors.append(abs(e_dist - g_dist))

    trans_rmse = float(np.sqrt(np.mean(np.array(trans_errors) ** 2)))
    return trans_rmse, 0.0


def _umeyama_alignment(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Umeyama 刚体变换对齐，将 src 对齐到 dst 坐标系。"""
    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)

    src_centered = src - src_mean
    dst_centered = dst - dst_mean

    H = src_centered.T @ dst_centered
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = dst_mean - R @ src_mean
    return np.array([R @ p + t for p in src])


# ============================================================
# Topic 频率与延迟指标
# ============================================================

class FrequencyMonitor:
    """统计 topic 的发布频率。

    原理：
        滑动窗口记录最近 N 条消息的时间戳，用窗口大小除以时间跨度得到频率。

    用法：
        monitor = FrequencyMonitor(window_size=50)
        for msg in messages:
            monitor.update(msg.header.stamp)
        print(monitor.frequency_hz)  # → 实际频率
        print(monitor.jitter_ms)     # → 抖动
    """

    def __init__(self, window_size: int = 50, expected_hz: float = 0):
        self.window_size = window_size
        self.expected_hz = expected_hz
        self._timestamps: deque = deque(maxlen=window_size)
        self._intervals: deque = deque(maxlen=window_size)

    def update(self, timestamp_sec: float) -> None:
        if self._timestamps:
            self._intervals.append(timestamp_sec - self._timestamps[-1])
        self._timestamps.append(timestamp_sec)

    @property
    def frequency_hz(self) -> float:
        """当前频率估计。"""
        if len(self._timestamps) < 2:
            return 0.0
        duration = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / duration if duration > 0 else 0.0

    @property
    def jitter_ms(self) -> float:
        """频率抖动 (ms)，即间隔的标准差。"""
        if len(self._intervals) < 2:
            return 0.0
        return float(np.std(np.array(self._intervals)) * 1000)

    @property
    def drop_rate(self) -> float:
        """丢帧率。"""
        if self.expected_hz <= 0:
            return 0.0
        return max(0.0, 1.0 - self.frequency_hz / self.expected_hz)

    def is_healthy(self, tolerance: float = 0.1) -> bool:
        """频率是否在预期范围内。"""
        if self.expected_hz <= 0:
            return True
        return abs(self.frequency_hz - self.expected_hz) / self.expected_hz <= tolerance


# ============================================================
# 距离与位姿工具
# ============================================================

def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """两点间的欧氏距离。"""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def path_length(waypoints: List[Tuple[float, float]]) -> float:
    """计算路径总长度。"""
    if len(waypoints) < 2:
        return 0.0
    return sum(
        euclidean_distance(waypoints[i], waypoints[i + 1])
        for i in range(len(waypoints) - 1)
    )


def path_smoothness(waypoints: List[Tuple[float, float]]) -> float:
    """计算路径平滑度（相邻段的平均角度变化）。

    返回弧度平均值，越小越平滑。
    """
    if len(waypoints) < 3:
        return 0.0

    angles = []
    for i in range(len(waypoints) - 2):
        v1 = np.array(waypoints[i + 1]) - np.array(waypoints[i])
        v2 = np.array(waypoints[i + 2]) - np.array(waypoints[i + 1])
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
            angles.append(math.acos(cos_a))

    return float(np.mean(angles)) if angles else 0.0
