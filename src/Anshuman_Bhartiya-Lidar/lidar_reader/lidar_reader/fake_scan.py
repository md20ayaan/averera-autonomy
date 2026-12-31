"""Publish a pretend LiDAR in a rectangular room, to test without hardware.

Walls: 2.0 m in front, 1.0 m left, 1.5 m right, 3.0 m behind.
"""
import math
import random

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

FRONT, LEFT, RIGHT, BACK = 2.0, 1.0, 1.5, 3.0


def wall_distance(angle):
    c, s = math.cos(angle), math.sin(angle)
    hits = []
    if abs(c) > 1e-9:
        hits.append((FRONT if c > 0 else BACK) / abs(c))
    if abs(s) > 1e-9:
        hits.append((LEFT if s > 0 else RIGHT) / abs(s))
    return min(hits)


class FakeScan(Node):
    def __init__(self):
        super().__init__('fake_scan')
        self.pub = self.create_publisher(LaserScan, 'scan', 10)
        self.create_timer(1.0 / 7.0, self.publish)

    def publish(self):
        n = 360
        m = LaserScan()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'laser'
        m.angle_min, m.angle_max = -math.pi, math.pi
        m.angle_increment = 2 * math.pi / (n - 1)
        m.range_min, m.range_max = 0.05, 12.0
        m.ranges = [
            math.inf if random.random() < 0.05
            else wall_distance(m.angle_min + i * m.angle_increment) + random.gauss(0, 0.01)
            for i in range(n)]
        self.pub.publish(m)


def main():
    rclpy.init()
    node = FakeScan()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
