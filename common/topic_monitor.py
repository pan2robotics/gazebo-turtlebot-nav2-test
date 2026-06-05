"""ROS2 Topic 监控工具。

提供 topic 等待、数据采集等实用功能。用于集成测试中与仿真交互。
"""

import time
import threading
from typing import Any, Callable, Dict, List, Optional, Type

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy


def wait_for_topic(
    node: Node,
    topic_name: str,
    msg_type: Type,
    timeout: float = 30.0,
    min_messages: int = 1,
    qos: Optional[QoSProfile] = None,
) -> List[Any]:
    """等待指定 topic 上出现至少 min_messages 条消息。

    这是集成测试中最常用的工具——不能 sleep 硬等仿真启动，
    而要用这个方法轮询等待数据就绪。

    原理：
        订阅目标 topic，将收到的消息存进列表，直到收集够数量或超时。

    Args:
        node: ROS2 节点
        topic_name: topic 名称，如 '/odom'
        msg_type: ROS2 消息类型，如 Odometry
        timeout: 超时时间 (秒)
        min_messages: 最少需要的消息数

    Returns:
        收集到的消息列表

    Raises:
        TimeoutError: 超时未收到足够消息

    Example:
        msgs = wait_for_topic(node, '/odom', Odometry, min_messages=5)
        assert len(msgs) >= 5
    """
    messages: List[Any] = []
    event = threading.Event()

    def _callback(msg):
        messages.append(msg)
        if len(messages) >= min_messages:
            event.set()

    if qos is None:
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)

    subscriber = node.create_subscription(
        msg_type,
        topic_name,
        _callback,
        qos,
    )

    start = time.time()
    while not event.is_set():
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.time() - start > timeout:
            node.destroy_subscription(subscriber)
            raise TimeoutError(
                f"等待 topic '{topic_name}' 超时: "
                f"收到 {len(messages)}/{min_messages} 条消息 (timeout={timeout}s)"
            )

    node.destroy_subscription(subscriber)
    return messages


def collect_messages(
    node: Node,
    topic_name: str,
    msg_type: Type,
    duration: float = 5.0,
    qos: Optional[QoSProfile] = None,
) -> List[Any]:
    """在一段时间内持续采集 topic 消息。

    适合做频率统计和稳定性分析。

    Args:
        node: ROS2 节点
        topic_name: topic 名称
        msg_type: 消息类型
        duration: 采集时长 (秒)

    Returns:
        采集期间收到的所有消息
    """
    messages: List[Any] = []

    def _callback(msg):
        messages.append(msg)

    if qos is None:
        qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)

    subscriber = node.create_subscription(
        msg_type,
        topic_name,
        _callback,
        qos,
    )

    start = time.time()
    while time.time() - start < duration:
        rclpy.spin_once(node, timeout_sec=0.1)

    node.destroy_subscription(subscriber)
    return messages


def topic_exists(node: Node, topic_name: str, timeout: float = 10.0) -> bool:
    """检查 topic 是否存在（有发布者）。

    原理：
        ROS2 的 get_topic_names_and_types() 返回当前活跃的 topic 列表。
        注意：topic 需要至少有一个活跃的 publisher 才会出现在这个列表中。

    Args:
        node: ROS2 节点
        topic_name: 要检查的 topic 名称
        timeout: 最长等待时间 (秒)

    Returns:
        True 如果 topic 存在
    """
    start = time.time()
    while time.time() - start < timeout:
        topic_names = [t[0] for t in node.get_topic_names_and_types()]
        if topic_name in topic_names:
            return True
        rclpy.spin_once(node, timeout_sec=0.2)
    return False


def get_tf_frames(node: Node, timeout: float = 10.0) -> List[str]:
    """获取当前 TF 树中所有 frame 的名称。

    用于验证 TF 树完整性：
        assert 'base_link' in get_tf_frames(node)
        assert 'laser' in get_tf_frames(node)

    原理：
        读取 /tf 和 /tf_static topic，收集所有唯一的 frame_id。
    """
    from tf2_msgs.msg import TFMessage

    frames: set = set()
    event = threading.Event()
    start_time = time.time()

    def _callback(msg: TFMessage):
        for transform in msg.transforms:
            frames.add(transform.header.frame_id)
            frames.add(transform.child_frame_id)
        if time.time() - start_time > 3.0:
            event.set()

    sub_tf = node.create_subscription(
        TFMessage, '/tf', _callback, 10
    )
    sub_tf_static = node.create_subscription(
        TFMessage,
        '/tf_static',
        _callback,
        QoSProfile(
            depth=100,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        ),
    )

    while not event.is_set() and time.time() - start_time < timeout:
        rclpy.spin_once(node, timeout_sec=0.2)

    node.destroy_subscription(sub_tf)
    node.destroy_subscription(sub_tf_static)
    return sorted(frames)
