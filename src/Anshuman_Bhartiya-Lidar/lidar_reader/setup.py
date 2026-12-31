from glob import glob
from setuptools import setup

package_name = 'lidar_reader'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Anshuman Bhartiya',
    maintainer_email='anshumanbhartiya19@gmail.com',
    description='Readable output for a 2D LiDAR',
    license='MIT',
    entry_points={'console_scripts': [
        'scan_reader = lidar_reader.scan_reader:main',
        'fake_scan = lidar_reader.fake_scan:main',
        'plot_scan = lidar_reader.plot_scan:main',
        'scan_filter = lidar_reader.scan_filter:main',
        'make_map = lidar_reader.make_map:main',
    ]},
)
