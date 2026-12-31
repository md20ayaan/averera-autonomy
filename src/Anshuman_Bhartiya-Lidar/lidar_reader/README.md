# RPLIDAR A1M8 with ROS 2 Humble: readable scans

A LiDAR publishes hundreds of raw numbers per scan. This package turns them into
directions and distances, saves them to CSV, and plots them from above.

```
DIRECTION      NEAREST   AT ANGLE    MEDIAN   VALID
FRONT           1.99 m      1 deg    2.04 m     95%
LEFT            0.98 m     93 deg    1.02 m     91%
BACK            2.66 m    158 deg    3.04 m     98%
RIGHT           1.49 m    -94 deg    1.53 m     96%
```
*(Four of the eight rows, from the simulated room.)*

**Data flow:** RPLIDAR A1 -> `sllidar_node` -> `/scan` (`sensor_msgs/LaserScan`) -> `scan_reader` -> table and CSV -> `plot_scan` -> PNG

## 1. Install

Ubuntu 22.04 with ROS 2 Humble.

```bash
mkdir -p ~/lidar_ws/src && cd ~/lidar_ws/src
git clone https://github.com/Slamtec/sllidar_ros2.git
# put this repository in ~/lidar_ws/src as well
cd ~/lidar_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash
```

Run both `source` lines in every new terminal.

## 2. Test without the LiDAR

```bash
ros2 run lidar_reader fake_scan      # terminal 1
ros2 run lidar_reader scan_reader    # terminal 2
```

The pretend room has walls 2.0 m in front, 1.0 m left, 1.5 m right and 3.0 m behind.
Stop `fake_scan` before using the real sensor.

## 3. Connect the real LiDAR

```bash
lsusb | grep -i 10c4        # expect: 10c4:ea60 ... CP210x
ls -l /dev/ttyUSB*          # expect: /dev/ttyUSB0
```

Allow access to the port and give it a fixed name, `/dev/rplidar`:

```bash
sudo cp ~/lidar_ws/src/sllidar_ros2/scripts/rplidar.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Unplug the LiDAR and plug it back in.

## 4. Run

```bash
ros2 launch lidar_reader a1_reader.launch.py serial_port:=/dev/rplidar
```

To see it in RViz, run `rviz2`, set **Fixed Frame** to `laser`, then **Add > By topic > /scan**.

## 5. Find the front

Put a box about 0.5 m from the side you call "front" and read the table.
If it appears under FRONT, you are done. Otherwise, pass its **AT ANGLE** value as the offset:

```bash
ros2 launch lidar_reader a1_reader.launch.py serial_port:=/dev/rplidar front_offset_deg:=180.0
```

Then move the box to the left side. It should appear under LEFT.

## 6. Save and plot

```bash
cd ~/lidar_ws/src/lidar_reader
ros2 launch lidar_reader a1_reader.launch.py serial_port:=/dev/rplidar csv_path:=$PWD/results/room.csv
# press Ctrl+C after "Saved 10 scans"
ros2 run lidar_reader plot_scan results/room.csv results/room.png
```

Simulated room:

![Simulated room](results/simulated_room.png)

## Understanding the data

| Field | Meaning |
|---|---|
| `angle_min`, `angle_max` | Angles of the first and last beam (radians) |
| `angle_increment` | Angle between neighbouring beams |
| `range_min`, `range_max` | Readings outside these limits are ignored |
| `ranges[]` | One distance per beam (metres); `inf` means no return |

```
angle_i = angle_min + i * angle_increment
x = r * cos(angle_i)      forward
y = r * sin(angle_i)      left
```

0 deg is the front, +90 is left, -90 is right.

## Troubleshooting

| Problem | Check |
|---|---|
| `lsusb` shows nothing, but the LiDAR has power | Most often a charge-only micro-USB cable. Try a cable that can transfer files from a phone, then another USB port. Next, reseat the cable between the LiDAR and the adapter board. |
| `lsusb` shows `10c4:ea60`, but there is no `/dev/ttyUSB0` | Run `sudo dmesg \| tail -20` right after plugging in. If it mentions `brltty`, and you do not use a braille display, run `sudo apt remove brltty` and replug. |
| Permission denied | Redo the udev step and replug. |
| "No new scans" | Is the driver running, and is the motor spinning? Try `ros2 topic hz /scan`. |

## Measured results (real sensor)

| Item | Value |
|---|---|
| Beams per scan | *to fill* |
| Scan rate (Hz) | *to fill* |
| angle_increment (deg) | *to fill* |
| range_min / range_max (m) | *to fill* |
| front_offset_deg | *to fill* |

| Tape measure (m) | LiDAR FRONT median (m) | Error (cm) |
|---|---|---|
| 0.50 | | |
| 1.00 | | |
| 2.00 | | |

## Scan filter

`scan_filter` reads `/scan` and publishes a cleaned `/scan_filtered`:

1. **Range limit:** drops readings closer than `min_range` or beyond `max_range`.
2. **Car body:** drops points inside the car's own outline. Off until you set it.
3. **Speckles:** drops lone points with no neighbour at a similar distance.

```bash
ros2 run lidar_reader scan_filter
ros2 run lidar_reader scan_reader --ros-args -p topic:=scan_filtered
```

| Parameter | Default | Meaning |
|---|---|---|
| `min_range`, `max_range` | 0.15, 12.0 | Trusted range (m) |
| `body_front`, `body_back`, `body_left`, `body_right` | 0.0 | LiDAR to each car edge (m) |
| `front_offset_deg` | 0.0 | Same value as for `scan_reader` |
| `speckle_window` | 2 | Neighbours checked on each side |
| `speckle_tolerance` | 0.05 | Similar = within 5 cm or 5% of the distance |

Removed readings become `NaN`. `inf` still means "nothing detected".

## Room map from a moving LiDAR

Start the driver, then record 200 scans (about 30 s) while slowly moving the LiDAR:

```bash
ros2 launch lidar_reader a1_reader.launch.py
ros2 run lidar_reader scan_reader --ros-args -p csv_path:=$HOME/lidar_data/walk.csv -p csv_scans:=200
ros2 run lidar_reader make_map ~/lidar_data/walk.csv ~/lidar_data/map.png
```

There is no odometry here. Each scan is lined up with the map so far (point-to-line ICP).
Keep the LiDAR level and move slowly. Points closer than 0.6 m are ignored, so the
person holding it does not end up in the map (change with `--min-range`).
Needs `python3-scipy`.

## Tests

```bash
python3 -m pytest test
```

## Credits

Driver: [Slamtec/sllidar_ros2](https://github.com/Slamtec/sllidar_ros2)

## Real room scan (RPLIDAR A1M8)

1080 beams per scan, 0.334 deg increment, about 6.5 Hz. Front offset not calibrated yet.

![Real room](results/room.png)

## Real room map (hand-held)

200 scans, 0 skipped, 216 deg of turning, 1.9 m of movement. Scan matching only, no odometry.

![Room map](results/room_map.png)

## Room occupancy grid (hand-held)

300 scans, 0 skipped, 301 deg of turning, 1.6 m of movement, 3 cm cells.
Scan matching only, no odometry. Not yet checked against a tape measure.

![Room grid](results/room_grid.png)
