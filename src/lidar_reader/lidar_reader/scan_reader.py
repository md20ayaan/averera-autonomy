"""Subscribe to a LaserScan, print it as a readable table, optionally save CSV."""
import csv
import math
import os

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from lidar_reader.scan_math import beams, format_table, summarize, to_xy


class ScanReader(Node):
    def __init__(self):
        super().__init__('scan_reader')
        self.declare_parameter('topic', 'scan')
        self.declare_parameter('front_offset_deg', 0.0)
        self.declare_parameter('print_period', 1.0)
        self.declare_parameter('csv_path', '')
        self.declare_parameter('csv_scans', 10)

        self.offset = float(self.get_parameter('front_offset_deg').value)
        self.csv_path = os.path.expanduser(self.get_parameter('csv_path').value)
        self.csv_scans = self.get_parameter('csv_scans').value

        self.last = None
        self.count = 0
        self.count_at_print = 0
        self.time_at_print = self.get_clock().now()
        self.info_shown = False
        self.csv_file = None
        if self.csv_path:
            folder = os.path.dirname(self.csv_path)
            if folder:
                os.makedirs(folder, exist_ok=True)
            self.csv_file = open(self.csv_path, 'w', newline='')
            self.writer = csv.writer(self.csv_file)
            self.writer.writerow(['scan', 'beam', 'angle_deg', 'range_m', 'x_m', 'y_m', 'valid'])

        topic = self.get_parameter('topic').value
        self.create_subscription(LaserScan, topic, self.on_scan, qos_profile_sensor_data)
        self.create_timer(self.get_parameter('print_period').value, self.on_timer)
        self.get_logger().info(f'Waiting for scans on "{topic}"...')

    def to_beams(self, m):
        return beams(m.ranges, m.angle_min, m.angle_increment,
                     m.range_min, m.range_max, self.offset)

    def on_scan(self, msg):
        self.last = msg
        if not self.info_shown:
            self.info_shown = True
            print('\n--- SENSOR INFO (note these down) ---\n'
                  f'frame_id        : {msg.header.frame_id}\n'
                  f'beams per scan  : {len(msg.ranges)}\n'
                  f'angle_min / max : {math.degrees(msg.angle_min):.1f} / '
                  f'{math.degrees(msg.angle_max):.1f} deg\n'
                  f'angle_increment : {math.degrees(msg.angle_increment):.3f} deg\n'
                  f'range_min / max : {msg.range_min:.2f} / {msg.range_max:.2f} m', flush=True)
        if self.csv_file:
            for i, angle, r, valid in self.to_beams(msg):
                x, y = to_xy(r, angle) if valid else (math.nan, math.nan)
                self.writer.writerow([self.count, i, f'{angle:.2f}', f'{r:.3f}',
                                      f'{x:.3f}', f'{y:.3f}', int(valid)])
        self.count += 1
        if self.csv_file and self.count >= self.csv_scans:
            self.close_csv()

    def on_timer(self):
        now = self.get_clock().now()
        dt = (now - self.time_at_print).nanoseconds / 1e9
        new = self.count - self.count_at_print
        self.time_at_print, self.count_at_print = now, self.count
        if new == 0:
            self.get_logger().warn('No new scans. Is the driver running?')
            return
        rate = new / dt if dt > 0 else 0.0
        print(f'\nscan #{self.count}   {rate:.1f} Hz\n'
              + format_table(summarize(self.to_beams(self.last))), flush=True)

    def close_csv(self):
        if self.csv_file:
            self.csv_file.close()
            self.csv_file = None
            self.get_logger().info(f'Saved {self.count} scans to {self.csv_path}')


def main():
    rclpy.init()
    node = ScanReader()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.close_csv()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
