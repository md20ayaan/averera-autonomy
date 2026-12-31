"""Clean /scan and publish the result on /scan_filtered."""
import array

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from lidar_reader.filter_math import (
    count_valid, limit_range, remove_body, remove_speckles)


class ScanFilter(Node):
    def __init__(self):
        super().__init__('scan_filter')

        def param(name, default):
            return self.declare_parameter(name, default).value

        self.min_range = param('min_range', 0.15)
        self.max_range = param('max_range', 12.0)
        self.offset = param('front_offset_deg', 0.0)
        # Metres from the LiDAR to each edge of the car. All 0 = off.
        self.box = tuple(param(f'body_{side}', 0.0)
                         for side in ('front', 'back', 'left', 'right'))
        self.window = param('speckle_window', 2)
        self.tolerance = param('speckle_tolerance', 0.05)

        self.scans = 0
        self.removed = [0, 0, 0]
        self.pub = self.create_publisher(LaserScan, 'scan_filtered', 10)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.create_timer(5.0, self.report)
        self.get_logger().info('Filtering "scan" -> "scan_filtered"')

    def on_scan(self, msg):
        a = list(msg.ranges)
        b = limit_range(a, self.min_range, self.max_range)
        c = remove_body(b, msg.angle_min, msg.angle_increment, self.box, self.offset)
        d = remove_speckles(c, self.window, self.tolerance)

        counts = [count_valid(x) for x in (a, b, c, d)]
        for k in range(3):
            self.removed[k] += counts[k] - counts[k + 1]
        self.scans += 1

        # Header (time and frame) and angles stay as they were.
        msg.ranges = array.array('f', d)
        self.pub.publish(msg)

    def report(self):
        if not self.scans:
            self.get_logger().warn('No scans received. Is the driver running?')
            return
        limit, body, speckle = (r / self.scans for r in self.removed)
        self.get_logger().info(
            f'Removed per scan: range {limit:.1f}, body {body:.1f}, speckle {speckle:.1f}')
        self.scans, self.removed = 0, [0, 0, 0]


def main():
    rclpy.init()
    node = ScanFilter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
