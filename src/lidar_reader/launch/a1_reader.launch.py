"""Start the RPLIDAR A1 driver and the readable output together."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('serial_port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('front_offset_deg', default_value='0.0'),
        DeclareLaunchArgument('csv_path', default_value=''),
        Node(
            package='sllidar_ros2', executable='sllidar_node', name='sllidar_node',
            output='screen',
            parameters=[{
                'channel_type': 'serial',
                'serial_port': LaunchConfiguration('serial_port'),
                'serial_baudrate': 115200,
                'frame_id': 'laser',
                'inverted': False,
                'angle_compensate': True,
                'scan_mode': 'Sensitivity',
            }]),
        Node(
            package='lidar_reader', executable='scan_reader', output='screen',
            parameters=[{
                'front_offset_deg': ParameterValue(
                    LaunchConfiguration('front_offset_deg'), value_type=float),
                'csv_path': ParameterValue(
                    LaunchConfiguration('csv_path'), value_type=str),
            }]),
    ])
