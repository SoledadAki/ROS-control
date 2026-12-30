<div align="center">

# ROS-control (C21 Mecanum Robot ROS 2 Humble Stack)

### Full-Stack Autonomous Mobile Robot Control, Dynamic RGB-D/LiDAR SLAM (RTAB-Map + XFeat), Frontier Exploration, Nav2, and Safety Arbitration

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E.svg)](https://docs.ros.org/en/humble/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Jetson%20Orin%20NX%2016GB-76B900.svg)](jetson/c21_ws/docker/Dockerfile.humble)
[![CI](https://github.com/SoledadAki/ROS-control/actions/workflows/ci.yml/badge.svg)](https://github.com/SoledadAki/ROS-control/actions/workflows/ci.yml)
[![Paper Code](https://img.shields.io/badge/Companion%20SLAM-SGX--SLAM-0F766E.svg)](https://github.com/SoledadAki/SGX-SLAM)

**English** | [简体中文](README_zh.md)

</div>

## Overview

**ROS-control** is the production **ROS 2 Humble** workspace for the **C21 omnidirectional mecanum-wheel mobile robot** deployed on an **NVIDIA Jetson Orin NX 16GB**. It provides a complete, modular robotics stack covering:

- **Low-level STM32 serial chassis control** with wheel odometry, gyroscope ZUPT bias estimation, and straight-line heading hold (`c21_base`)
- **Single-exit velocity safety arbitration** with priority muxing (`estop > app > behavior > nav`), LiDAR blind-sector speed limiting, RGB-D low-obstacle memory, and cliff/drop-off guarding (`c21_safety`)
- **2D & 3D dynamic-aware SLAM**: online asynchronous `slam_toolbox` and `RTAB-Map` fusing point-to-plane ICP, **XFeat (CVPR 2024)** ONNX learned features, and YOLOv8n dynamic person masking (`c21_slam`)
- **Autonomous frontier exploration** with cross-sensor low-obstacle memory (`ObstacleMemory`), stall detection, escape sampling, and breadcrumb trail backtracking (`c21_slam`)
- **Omnidirectional Nav2 navigation** using Regulated Pure Pursuit (`RPP`) and a blind-reverse-free custom behavior tree (`c21_bringup`)
- **Reactive LiDAR & Vision-LiDAR person following** (`c21_behaviors`) plus an optional HTTP/WebSocket telemetry & map-editing gateway (`c21_gateway`)

> **Deployment Architecture**: On the Jetson Orin NX (Ubuntu 20.04 / L4T R35.5), ROS 2 Humble runs inside a `--net=host` Docker container (`c21_robot`, `ROS_DOMAIN_ID=30`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`), while GPU-accelerated YOLOv8n inference runs as a lightweight host `systemd` user service over loopback TCP (`127.0.0.1:5577`). On native Ubuntu 22.04 machines, the workspace builds directly with standard `rosdep` and `colcon`.

---

## Table of Contents

- [1. System Architecture & TF Tree](#1-system-architecture--tf-tree)
- [2. Package Overview](#2-package-overview)
- [3. Hardware, Calibrated Extrinsics & Serial Protocol](#3-hardware-calibrated-extrinsics--serial-protocol)
- [4. Core Subsystems & Engineering Design](#4-core-subsystems--engineering-design)
- [5. ROS 2 Interfaces (Topics & Launch Files)](#5-ros-2-interfaces-topics--launch-files)
- [6. Build, Deployment & Usage](#6-build-deployment--usage)
- [7. Real-Robot Verification & Benchmarks](#7-real-robot-verification--benchmarks)
- [8. Known Limitations & Related Work](#8-known-limitations--related-work)

---

## 1. System Architecture & TF Tree

### Node & Dataflow Graph

```mermaid
flowchart LR
  subgraph Hardware["Hardware & Sensors"]
    STM["OpenRF4 (STM32F407)<br/>/dev/ttyTHS0 115200"]
    LIDAR["RPLIDAR C1<br/>460800 by-id"]
    CAM["Orbbec Gemini 336L<br/>640x480 @ 15 Hz"]
    YOLO["Host YOLO Server<br/>127.0.0.1:5577 (CUDA)"]
  end

  subgraph Perception["Drivers & Perception"]
    BASE["c21_base<br/>odom / imu / battery<br/>heading_hold & ZUPT"]
    SL["sllidar_node<br/>/scan"]
    PREP["c21_slam / rgbd_prep<br/>320x240 align & person mask"]
    OBS["c21_safety / depth_obstacles<br/>3.5-32 cm low obs & cliff_guard"]
  end

  subgraph MappingNav["SLAM, Exploration & Behaviors"]
    ST["slam_toolbox<br/>(2D SLAM)"]
    RTAB["RTAB-Map + XFeat ONNX<br/>(icp_odom + RGB-D/LiDAR)"]
    NAV["Nav2 + c21_explorer<br/>/cmd_vel_nav"]
    BEH["c21_behaviors<br/>/cmd_vel_behavior"]
    GW["c21_gateway (optional)<br/>/cmd_vel_app"]
  end

  ARB["c21_safety / arbiter<br/>estop > app > behavior > nav<br/>blind-sector & obstacle guard"]

  STM <--> BASE
  LIDAR --> SL
  CAM --> PREP
  CAM --> OBS
  YOLO -.-> PREP
  YOLO -.-> BEH
  SL --> ST & RTAB & BEH & ARB
  PREP --> RTAB
  OBS --> NAV & ARB
  ST & RTAB --> NAV
  NAV & BEH & GW --> ARB
  ARB -- "/cmd_vel_safe" --> BASE
```

### TF Coordinate Tree (`c21_description/urdf/c21.urdf.xacro`)

```mermaid
graph TD
  map["map"] -->|slam_toolbox| odom["odom"]
  map -->|RTAB-Map| icp["icp_odom"]
  icp -->|icp_odometry| odom
  odom -->|c21_base| bf["base_footprint"]
  bf --> bl["base_link"]
  bl --> imu["imu_link"]
  bl --> lid["lidar_link (yaw = pi)"]
  bl --> arm["arm_0_link (revolute +/-0.785 rad)"]
  arm --> cam["camera_link"]
  bl --> w["wheel_{lf,rf,lb,rb}_link"]
```

> In `RTAB-Map` mode, `icp_odometry` publishes `icp_odom -> odom` without replacing the wheel odometry link `odom -> base_footprint`, keeping `c21_base`, safety arbitration, and reactive behaviors completely decoupled from the SLAM backend.

---

## 2. Package Overview

All 7 ROS 2 packages reside under [`jetson/c21_ws/src/`](jetson/c21_ws/src/):

| Package | Build Type | Executables / Assets | Responsibilities | Unit Tests |
| --- | :---: | --- | --- | :---: |
| [`c21_base`](jetson/c21_ws/src/c21_base) | `ament_python` | `base_node` | OpenRF4 STM32 serial driver, wheel/gyro odometry, ZUPT, heading hold | 4 |
| [`c21_safety`](jetson/c21_ws/src/c21_safety) | `ament_python` | `arbiter`, `depth_obstacles` | Velocity priority arbiter, swept footprint & blind-sector limits, RGB-D low obstacles & cliff guard | 15 |
| [`c21_slam`](jetson/c21_ws/src/c21_slam) | `ament_python` | `rgbd_prep`, `xfeat_features`, `explorer` | Software RGB-D registration, YOLO person masking, XFeat ONNX node, frontier exploration | 26 |
| [`c21_behaviors`](jetson/c21_ws/src/c21_behaviors) | `ament_python` | `lidar_behavior`, `vision_follow` | LiDAR `guard`/`avoid`/`follow`, vision-LiDAR person tracking with HSV re-ID | 30 |
| [`c21_gateway`](jetson/c21_ws/src/c21_gateway) | `ament_python` | `gateway` | Optional HTTP/WebSocket control & telemetry, MJPEG video, 2D map editor, 3D cloud stream | 9 |
| [`c21_description`](jetson/c21_ws/src/c21_description) | `ament_cmake` | `c21.urdf.xacro`, `display.launch.py` | Robot URDF/Xacro model, calibrated sensor extrinsics, RViz2 preview launch | — |
| [`c21_bringup`](jetson/c21_ws/src/c21_bringup) | `ament_cmake` | 7 launch files, 7 YAML/BT configs | Unified launch files (`robot`, `mapping`, `rtabmap_mapping`, `rtabmap_explore`, `navigation`, behaviors) | — |

---

## 3. Hardware, Calibrated Extrinsics & Serial Protocol

### Hardware Specifications

| Component | Specification | Notes |
| --- | --- | --- |
| Compute | NVIDIA Jetson Orin NX 16GB | Host Ubuntu 20.04 / L4T R35.5; ROS 2 Humble in Docker (or native Ubuntu 22.04) |
| Chassis | C21 Mecanum (`~27 × 25 cm`) | OpenRF4 (STM32F407), collision/Nav2 footprint `0.30 × 0.30 m` |
| 2D LiDAR | Slamtec RPLIDAR C1 (CP2102N) | 460800 baud via persistent `by-id` path; scan plane `~9 cm` above floor |
| RGB-D Camera | Orbbec Gemini 336L | USB 3.2; MJPG color + depth at `640×480 @ 15 fps` |
| Battery | 3S LiPo (`8.4–12.6 V`) | Firmware reports percentage mapped onto `8.4–12.6 V` |
| Pan Gimbal | Servo (`arm_0_joint`) | Software joint limit `±0.785 rad` |

### Calibrated Sensor Extrinsics (Relative to `base_link`, m / rad)

| Link | `xyz` | `rpy` | Notes |
| --- | --- | --- | --- |
| `imu_link` | `-0.0531, 0.0196, 0.1060` | `0, 0, 0` | Vendor nominal |
| `lidar_link` | `0.0853, -0.0001, 0.1089` | `0, 0, 3.14159265` | Rear sector occluded by chassis housing |
| `arm_0_link` | `0.0112, 0, 0.1493` | `0, 0, 0` | Revolute around `-Z` |
| `camera_link` (w.r.t. `arm_0_link`) | `0.0441, 0.0002, 0.0867` | `0.0777, 0.1059, 0` | 2026-11-18 open-floor RANSAC fit (`2 mm` residual; ~6.1° pitch, ~4.5° roll) |

### OpenRF4 Serial Protocol (`/dev/ttyTHS0`, `115200 8N1`, [`c21_base/protocol.py`](jetson/c21_ws/src/c21_base/c21_base/protocol.py))

- **Downlink**: `AA 55 <total_len> <id> <payload...> <sum8>` (`sum8` = low 8-bit sum of preceding bytes)
  - `0x50` Velocity: 3× big-endian `int16` (`vx, vy, wz` × 1000)
  - `0x51` IMU calibration: `0x00`
  - `0x66` Buzzer: `times×1000, on_ms, off_ms` (big-endian `int16`)
  - `0x90` Servo/Gimbal (`ID_IK`): 6× joint angles (`int16`, rad × 1000) + `move_ms` (`uint16`)
- **Uplink** (fixed 36 bytes): `AA 55 <32B payload> <sum8> 7D`
  - First 30 bytes: 15× big-endian `int16` — 3-axis accel (`/1671.84`), 3-axis gyro (`×0.00026644`), measured `vx/vy/wz` (`/1000`), 6× servo feedback (`/1000`)
  - Last 2 bytes: `battery_raw` (%), `ultrasonic_raw`

---

## 4. Core Subsystems & Engineering Design

- **Chassis Driver & Odometry (`c21_base`)**: 20 Hz continuous command streaming with `0.3 s` timeout and `1.0 s` zero-hold; `2.0 s` startup gyro calibration + continuous Zero-Velocity Update (ZUPT) when stationary (`>0.5 s`, `<0.05 rad/s`); straight-line gyro heading hold (`kp=2.0`, max `0.3 rad/s`) reducing 0.5 m drift from `7.5°` to `0.6°`.
- **Safety Arbitration, Depth Obstacles & Cliff Guard (`c21_safety`)**:
  - Priority mux `estop > cmd_vel_app (0.3s) > cmd_vel_behavior (0.5s) > cmd_vel_nav (0.5s)` → `/cmd_vel_safe` with limits (`0.3 m/s`, `1.0 rad/s`, `0.8 m/s²`, `decel_factor=3.0`).
  - Slab swept-rectangle collision clearance (`0.30 × 0.26 m` + margins, `min_hits=2`) and explicit LiDAR blind-sector speed caps (`[-82, -44, -12, 44, 48, 84]` deg → `0.08 / 0.15 m/s`).
  - RGB-D low-obstacle filter (`0.035–0.32 m` height, `0.15–1.6 m` range, `0.03 m` voxel cells, 2-frame confirmation, `10 s / 1.2 m` `odom`-frame persistence with see-through clearing) plus `cliff_guard` (`z < -0.06 m` projected onto `z = 0`).
- **2D SLAM (`slam_toolbox`)**: Online async Ceres solver (`resolution=0.05`, `min_laser_range=0.20`, `occupancy_threshold=0.25`, `min_pass_through=3`) tuned to clear moving pedestrians quickly while suppressing corridor false loop closures.
- **Dynamic RGB-D + LiDAR SLAM (`RTAB-Map` + `c21_slam`)**:
  - `rgbd_prep`: Software `320×240` depth-to-color projection (preserving uncropped raw depth for `depth_obstacles`), plus optional YOLOv8n depth-band person masking (20th-percentile + `0.5 m`) and `0.45 m` LiDAR scan removal around detected pedestrians.
  - `xfeat_features`: Bundled `models/xfeat_320x224.onnx` (2.59 MB) running via OpenCV DNN (2 CPU threads) with 65-channel softmax, 5×5 NMS, `top_k=500`, and bicubic 64-D descriptors (switchable via `features:=xfeat|orb`).
  - 3-DoF point-to-plane `icp_odometry` (`VoxelSize=0.05`) + `rtabmap` (`Reg/Strategy=2`, `Grid/Sensor=2`).
- **Autonomous Frontier Exploration (`c21_slam/explorer.py` + `frontier.py`)**:
  - Clusters free cells adjacent to unknown space (`min_frontier_cells=8`, `clearance=0.3 m`) while isolating `global_costmap` to `[static_layer, inflation_layer]` (`nav2_explore.yaml`) to prevent blind-sector deadlocks.
  - `ObstacleMemory` tracks low obstacles visible to depth but missed by LiDAR; stall detector (`10 s`) blacklists stuck goals (`0.5 m`), attempts 12-direction `escape_spots`, and falls back to low-speed breadcrumb `Trail` backtracking (`4 m` history) before returning home and saving the map.
- **Omnidirectional Navigation (`Nav2`)**: `AMCL` (`OmniMotionModel`), A* `NavfnPlanner`, `RegulatedPurePursuitController` (`0.22 m/s`, `allow_reversing=false`), and custom `c21_nav_to_pose.xml` BT (1 Hz replan, costmap clear + wait retry, no blind `Spin`/`BackUp`).
- **Reactive & Vision-LiDAR Behaviors (`c21_behaviors`)**: LiDAR `guard` (auto-healing background model), `avoid`, `follow`, and `vision_follow` combining host CUDA YOLOv8n, depth ranging, HSV appearance re-ID, and LiDAR cluster fallback.

---

## 5. ROS 2 Interfaces (Topics & Launch Files)

### Key Topics

| Topic | Message Type | Description |
| --- | --- | --- |
| `/cmd_vel_app`, `/cmd_vel_behavior`, `/cmd_vel_nav` | `geometry_msgs/msg/Twist` | 3-tier velocity command inputs (high → low priority) |
| `/cmd_vel_safe` | `geometry_msgs/msg/Twist` | Single arbitrated velocity output subscribed by `c21_base` |
| `/c21/estop`, `/c21/behavior_hold` | `std_msgs/msg/Bool` | Latched emergency stop / lease-based pause |
| `/c21/gimbal`, `/c21/beep` | `std_msgs/msg/Float32`, `UInt8` | Pan servo target (rad) / buzzer beep count |
| `/odom`, `/imu/data_raw`, `/battery` | `Odometry`, `Imu`, `BatteryState` | Chassis odometry, IMU, and 3S battery state |
| `/scan` | `sensor_msgs/msg/LaserScan` | Raw RPLIDAR C1 scan |
| `/c21/depth_obstacles`, `/c21/depth_floor` | `sensor_msgs/msg/PointCloud2` | Low obstacles / cliff edges & floor clearing points in `base_footprint` |
| `/c21/slam/{rgb,depth,camera_info,scan}` | `Image`, `CameraInfo`, `LaserScan` | Registered, pedestrian-masked RTAB-Map inputs |
| `/c21/slam/rgbd_image_xf` | `rtabmap_msgs/msg/RGBDImage` | RGB-D frame carrying XFeat keypoints & 64-D descriptors |
| `/c21/explore_cmd`, `/c21/explore_state` | `std_msgs/msg/String` | Exploration commands (`start\|pause\|resume\|home\|stop`) & JSON state |
| `/c21/behavior_state`, `/c21/safety_state` | `std_msgs/msg/String` | Behavior and safety arbiter JSON telemetry |

---

## 6. Build, Deployment & Usage

### Option A: Native Ubuntu 22.04 + ROS 2 Humble (`rosdep` & `colcon`)

```bash
git clone https://github.com/SoledadAki/ROS-control.git
cd ROS-control

# Optional: import third-party LiDAR driver source if not installed via apt
vcs import jetson/c21_ws/src < c21.repos

# Install ROS 2 Humble dependencies & build all 7 packages
source /opt/ros/humble/setup.bash
rosdep install --from-paths jetson/c21_ws/src --ignore-src -r -y
cd jetson/c21_ws
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash

# Preview URDF/TF in RViz2
ros2 launch c21_description display.launch.py
```

### Option B: Docker Runtime on Jetson Orin NX (or Generic ROS 2 Humble Host)

Build the standalone Docker image from official `ros:humble-ros-base-jammy` (or use `Dockerfile` on Jetson with a local base image):

```bash
docker build -f jetson/c21_ws/docker/Dockerfile.humble -t c21/runtime:p1 jetson/c21_ws
```

Manage build, runtime container (`c21_robot`), logs, and unit tests via [`jetson/c21_ws/scripts/c21.sh`](jetson/c21_ws/scripts/c21.sh):

```bash
cd jetson/c21_ws
scripts/c21.sh build          # colcon build --symlink-install inside container
scripts/c21.sh up             # launch robot.launch.py (base, safety, TF, LiDAR, camera, gateway)
scripts/c21.sh logs           # follow container logs
scripts/c21.sh test           # run all 84 pytest unit tests across all 5 Python packages
```

### Launching Operational Modes (Pure ROS 2 CLI)

```bash
# Base robot stack (optional overrides: lidar, camera, lidar_yaw, lidar_port)
ros2 launch c21_bringup robot.launch.py lidar:=true camera:=true lidar_yaw:=3.14159265

# 2D Mapping (slam_toolbox) & save map
ros2 launch c21_bringup mapping.launch.py
ros2 run nav2_map_server map_saver_cli -f ~/c21_maps/my_map

# 3D/2D Fine Mapping (RTAB-Map + XFeat/ORB; optional wheel_odom:=false, database_path:=...)
ros2 launch c21_bringup rtabmap_mapping.launch.py features:=xfeat
ros2 service call /rtabmap/rtabmap/backup std_srvs/srv/Empty {}

# Autonomous Frontier Exploration (radius/minutes = 0 means unlimited)
ros2 launch c21_bringup rtabmap_explore.launch.py radius:=0 minutes:=0 features:=xfeat
ros2 topic pub -1 /c21/explore_cmd std_msgs/msg/String "{data: 'home'}"

# Nav2 Omnidirectional Navigation
ros2 launch c21_bringup navigation.launch.py map:=my_map maps_dir:=/root/c21_maps

# Reactive LiDAR Behavior (guard | avoid | follow) & Vision-LiDAR Person Following
ros2 launch c21_bringup lidar_behavior.launch.py behavior:=guard
ros2 launch c21_bringup vision_follow.launch.py
```

### Optional Jetson Host Services (`systemd`)

```bash
# Host CUDA YOLOv8n server (required by vision_follow & RTAB-Map dynamic person masking)
cp jetson/c21_ws/host/c21-yolo.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now c21-yolo

# Optional Wi-Fi watchdog (checks every 30 s, 120 s cooldown)
sudo install -m755 jetson/c21_ws/host/c21-wifi-watchdog.sh /usr/local/bin/
sudo cp jetson/c21_ws/host/c21-wifi-watchdog.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now c21-wifi-watchdog.timer
```

---

## 7. Real-Robot Verification & Benchmarks

Measured on the C21 Jetson Orin NX 16GB hardware platform:

| Metric | Measured Result | Conditions / Notes |
| --- | --- | --- |
| Forward `0.50 m` accuracy | `0.501 m` | Ground low-speed test (`odom_scale_x = 1.0`) |
| Strafe left / right `0.50 m` | `0.49 m` / `0.47 m` | Ground low-speed test (`odom_scale_y = 1.0`) |
| In-place rotation `45°` | `44.4°` | `yaw_source = gyro` |
| `0.50 m` straight-line yaw drift | `7.5° -> 0.6°` | Before vs. after enabling `heading_hold` (`kp=2.0`, max `0.3 rad/s`) |
| Camera floor extrinsic residual | `2 mm` | Open-floor RANSAC plane calibration |
| `c21_depth_obstacles` | `~7.5 Hz` (~31% 1 core) | Jetson Orin NX CPU |
| `icp_odometry` / `rtabmap` | `~10 Hz` / `1 Hz (~25 ms/frame)` | Bench test |
| `xfeat_features` (ONNX CPU, 2T) | `~85 ms/frame` (~2 Hz) | OpenCV DNN inside container (no GPU passthrough) |
| Host `yolo_server` (`yolov8n.pt`) | `~30 ms` inference | Jetson host CUDA |
| Unit Tests (`pytest`) | **84 tests** | `c21_base` (4), `c21_safety` (15), `c21_behaviors` (30), `c21_gateway` (9), `c21_slam` (26) |

---

## 8. Known Limitations & Related Work

### Known Limitations

- The 2D LiDAR is mounted toward the rear and partially occluded by the chassis shell; Nav2 disables reversing and in-place recovery (`Spin`/`BackUp`), while `c21_safety` enforces blind-sector speed limits.
- The Jetson runtime container runs without GPU passthrough, so YOLOv8n runs via the host TCP service and XFeat runs on CPU (~2 Hz). For **31.4 FPS native CUDA + TensorRT FP16 dense dynamic SLAM** on the same 25 W Jetson Orin NX, see our companion research repository **[SGX-SLAM](https://github.com/SoledadAki/SGX-SLAM)**.
- Uplink IMU accelerometer scale bias (`~9.0` on bench) and motor startup spikes are not yet compensated inside `c21_base`.
- `c21_gateway` is strictly optional for LAN debugging/telemetry and is not required for any core ROS 2 functionality.

### Citation & License

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
