<div align="center">

# ROS-control（C21 麦克纳姆轮机器人 ROS 2 Humble 全栈）

### 集底盘控制、安全仲裁、`slam_toolbox`、`RTAB-Map (XFeat)`、前沿自主探索与 Nav2 全向导航于一体的实车 ROS 2 系统

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E.svg)](https://docs.ros.org/en/humble/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Jetson%20Orin%20NX%2016GB-76B900.svg)](jetson/c21_ws/docker/Dockerfile.humble)
[![CI](https://github.com/SoledadAki/ROS-control/actions/workflows/ci.yml/badge.svg)](https://github.com/SoledadAki/ROS-control/actions/workflows/ci.yml)
[![Paper Code](https://img.shields.io/badge/配套论文代码-SGX--SLAM-0F766E.svg)](https://github.com/SoledadAki/SGX-SLAM)

[English](README.md) | **简体中文**

</div>

## 项目简介

**ROS-control** 是运行在 **Jetson Orin NX 16GB** 上的 C21 麦克纳姆轮移动机器人 **ROS 2 Humble** 控制与建图导航工作区，覆盖底层串口驱动、速度仲裁与深度防撞/防跌落、`slam_toolbox` 2D 建图、`RTAB-Map`（点到面 ICP + XFeat / ORB）RGB-D/LiDAR 融合建图、前沿自主探索、Nav2 全向导航，以及雷达警卫与视觉-雷达融合跟随。

宿主机保留 Ubuntu 20.04 / L4T 35.5 原有的 ROS 1 Noetic 与 CUDA 环境；ROS 2 Humble 运行在 `--net=host` 的 Docker 容器（`c21_robot`）内，`ROS_DOMAIN_ID=30`，`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`。需要 GPU 的 YOLOv8n 推理作为宿主机 `systemd` 用户服务运行，通过本地回环 TCP（`127.0.0.1:5577`）提供给容器。同时支持在原生 Ubuntu 22.04 + ROS 2 Humble 环境下直接使用 `rosdep` 与 `colcon` 编译。

---

## 一、系统架构与 TF 树

```mermaid
flowchart LR
  subgraph Hardware["硬件与传感器"]
    STM["OpenRF4 (STM32F407)<br/>/dev/ttyTHS0 115200"]
    LIDAR["RPLIDAR C1<br/>460800 by-id"]
    CAM["Orbbec Gemini 336L<br/>640x480 @ 15 Hz"]
    YOLO["宿主机 YOLO 服务<br/>127.0.0.1:5577 (CUDA)"]
  end

  subgraph Perception["驱动与感知"]
    BASE["c21_base<br/>odom / imu / battery<br/>heading_hold & ZUPT"]
    SL["sllidar_node<br/>/scan"]
    PREP["c21_slam / rgbd_prep<br/>320x240 对齐 & YOLO 去行人"]
    OBS["c21_safety / depth_obstacles<br/>3.5-32 cm 矮障 & cliff_guard"]
  end

  subgraph MappingNav["SLAM、探索与行为"]
    ST["slam_toolbox<br/>(2D 建图)"]
    RTAB["RTAB-Map + XFeat ONNX<br/>(icp_odom + RGB-D/LiDAR)"]
    NAV["Nav2 + c21_explorer<br/>/cmd_vel_nav"]
    BEH["c21_behaviors<br/>/cmd_vel_behavior"]
    GW["c21_gateway (可选)<br/>/cmd_vel_app"]
  end

  ARB["c21_safety / arbiter<br/>estop > app > behavior > nav<br/>盲区限速与深度防撞/悬崖刹停"]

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

TF 树（定义在 [`jetson/c21_ws/src/c21_description/urdf/c21.urdf.xacro`](jetson/c21_ws/src/c21_description/urdf/c21.urdf.xacro)）：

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

`RTAB-Map` 模式下 `icp_odometry` 发布 `icp_odom → odom`，不替换轮式里程计原有 `odom → base_footprint` 链路，因此 `c21_base` 和安全/行为节点无需改动。

---

## 二、ROS 2 功能包总览

全部 7 个 ROS 2 功能包位于 [`jetson/c21_ws/src/`](jetson/c21_ws/src/)：

| 功能包 | 构建类型 | 可执行节点 / 资产 | 核心职责 | 单元测试 |
| --- | :---: | --- | --- | :---: |
| [`c21_base`](jetson/c21_ws/src/c21_base) | `ament_python` | `base_node` | OpenRF4 STM32 串口驱动、轮式/陀螺里程计、ZUPT、直行航向保持 | 4 |
| [`c21_safety`](jetson/c21_ws/src/c21_safety) | `ament_python` | `arbiter`, `depth_obstacles` | 单一出口速度仲裁、雷达盲区限速、深度矮障记忆与悬崖防跌落 | 15 |
| [`c21_slam`](jetson/c21_ws/src/c21_slam) | `ament_python` | `rgbd_prep`, `xfeat_features`, `explorer` | 软件 RGB-D 对齐与 YOLO 去行人、XFeat ONNX 节点、前沿自主探索 | 26 |
| [`c21_behaviors`](jetson/c21_ws/src/c21_behaviors) | `ament_python` | `lidar_behavior`, `vision_follow` | 雷达避障/跟随/警卫，以及视觉-雷达融合人体跟随（HSV 重识别） | 30 |
| [`c21_gateway`](jetson/c21_ws/src/c21_gateway) | `ament_python` | `gateway` | 可选 HTTP/WebSocket 控制与遥测网关、MJPEG 视频流、地图编辑与点云流 | 9 |
| [`c21_description`](jetson/c21_ws/src/c21_description) | `ament_cmake` | `c21.urdf.xacro`, `display.launch.py` | 机器人 URDF/Xacro 模型、实测标定外参与 RViz2 模型预览 | — |
| [`c21_bringup`](jetson/c21_ws/src/c21_bringup) | `ament_cmake` | 7 个 launch、7 份 YAML/BT 参数 | 全模式启动文件（基础栈、2D/3D 建图、自主探索、Nav2 导航、行为） | — |

---

## 三、硬件参数、外参与串口协议

| 部件 | 规格 / 安装参数 | 说明 |
| --- | --- | --- |
| 主控 | Jetson Orin NX 16G | Ubuntu 20.04 / L4T 35.5，ROS 2 Humble 运行于 Docker（或原生 Ubuntu 22.04） |
| 底盘 | C21 麦轮，实测约 27 × 25 cm | OpenRF4 (STM32F407)，碰撞/导航足迹取 `0.30 × 0.30 m` |
| 雷达 | Slamtec RPLIDAR C1 (CP2102N) | 460800，`by-id` 路径固定，扫描平面离地约 9 cm |
| 相机 | Orbbec Gemini 336L | USB 3.2，彩色 MJPG + 深度均 640×480 @ 15 fps |
| 供电 | 3S 电池（8.4–12.6 V） | 固件电池字节为该区间百分比，驱动按此换算电压与电量 |
| 云台 | 舵机云台（`arm_0_joint`） | 软件限位 `±0.785 rad` |

传感器外参（相对 `base_link`，单位 m / rad）：

| Link | `xyz` | `rpy` | 备注 |
| --- | --- | --- | --- |
| `imu_link` | `-0.0531, 0.0196, 0.1060` | `0, 0, 0` | 厂家名义外参 |
| `lidar_link` | `0.0853, -0.0001, 0.1089` | `0, 0, 3.14159265` | 后向扇区被壳体遮挡 |
| `arm_0_link` | `0.0112, 0, 0.1493` | `0, 0, 0` | 绕 `-Z` 旋转 |
| `camera_link`（相对 `arm_0_link`） | `0.0441, 0.0002, 0.0867` | `0.0777, 0.1059, 0` | 2026-11-18 空地 RANSAC 地面拟合，残差 2 mm（俯仰约 6.1°、横滚约 4.5°） |

> 相机外参重拟合前，旧值存在 3.3° 俯仰偏差，会导致前方 0.6–1.2 m 的平地被抬高 3.6–7.7 cm 而误报为深度障碍。

OpenRF4 串口协议（`/dev/ttyTHS0`，115200 8N1，实现于 [`c21_base/protocol.py`](jetson/c21_ws/src/c21_base/c21_base/protocol.py)）：

- **下行帧**：`AA 55 <total_len> <id> <payload...> <sum8>`（`sum8` 为前面所有字节累加低 8 位）
  - `0x50` 速度帧：`vx, vy, wz` 三个大端 `int16`（单位 m/s、rad/s，×1000）
  - `0x51` IMU 校准：`0x00`
  - `0x66` 蜂鸣器：`times×1000, on_ms, off_ms`（大端 `int16`）
  - `0x90` 舵机/云台（`ID_IK`）：6 路角度（大端 `int16`，rad ×1000）+ `move_ms`（大端 `uint16`）
- **上行帧**（固定 36 字节）：`AA 55 <32B payload> <sum8> 7D`
  - 前 30 字节为 15 个大端 `int16`：三轴加速度（`/1671.84`）、三轴角速度（`×0.00026644`）、实测 `vx/vy/wz`（`/1000`）、6 路舵机反馈（`/1000`）
  - 后 2 字节：`battery_raw`（百分比）、`ultrasonic_raw`

---

## 四、算法实现与关键参数

### 1. 底盘驱动与里程计（`c21_base`）
- 下位机固件无指令看门狗，节点以 `send_rate: 20 Hz` 持续下发速度帧；超过 `cmd_timeout: 0.3 s` 未更新即输出零速，保持 `zero_hold: 1.0 s` 后停止发帧释放串口。
- 启动后静止采样 `2.0 s` 估计陀螺零偏，运行中在车轮静止超过 `0.5 s` 且角速度接近零偏时（`< 0.05 rad/s`）持续进行静止零速修正（ZUPT）。
- 直线行驶（`wz == 0`）时启用陀螺航向保持（`heading_hold: true`，`kp: 2.0`，最大修正 `0.3 rad/s`），将 0.5 m 直行偏航漂移从 `7.5°` 抑制至 `0.6°`。

### 2. 速度仲裁、雷达盲区与深度防撞/防跌落（`c21_safety`）
- **单一出口仲裁（`arbiter.py`）**：按 `estop > cmd_vel_app (0.3s) > cmd_vel_behavior (0.5s) > cmd_vel_nav (0.5s)` 输出 `/cmd_vel_safe`；默认限速 `0.3 m/s`、`1.0 rad/s`，加速度 `0.8 m/s²`、`3.0 rad/s²`，减速倍率 `decel_factor: 3.0`。
- **扫掠碰撞与盲区限速**：使用 slab 方法计算矩形足迹（`robot_half_length: 0.15`，`robot_half_width: 0.13`，`side_margin: 0.01`，`stop_margin: 0.05`）无碰撞距离；遮挡扇区 `blind_sectors_deg: [-82, -44, -12, 44, 48, 84]` 全盲/半盲方向分别限速 `0.08 / 0.15 m/s`。
- **深度矮障与悬崖防跌落（`depth_obstacles.py`）**：反投影高度 `0.035–0.32 m`、距离 `0.15–1.6 m` 的深度点按 `0.03 m` 栅格聚合（连续 2 帧确认，`odom` 帧记忆 `10 s` / `1.2 m` 且支持射线穿透自动清除）；`cliff_guard` 将低于地面 `< -0.06 m` 的射线与地平面交点标为障碍刹停。

### 3. 2D 建图（`slam_toolbox`）与 3D 融合建图（`RTAB-Map` + XFeat）
- **`slam_toolbox`**：在线异步 Ceres 求解，`resolution: 0.05`，`min_laser_range: 0.20`，`occupancy_threshold: 0.25`、`min_pass_through: 3` 加速擦除动态路人。
- **`RTAB-Map` + `c21_slam`**：`rgbd_prep.py` 在软件侧做 `320×240` 深度-彩色投影（保留原始未裁剪深度供安全层），宿主机 `c21-yolo` 在线时自动掩码行人深度带（20 分位 + `0.5 m`）并剔除 `/c21/slam/scan` 中人体周围 `0.45 m` 回波；`xfeat_features.py` 默认运行 `models/xfeat_320x224.onnx`（2 线程 CPU，可 `features:=orb` 切回 ORB）；`icp_odometry`（点到面 ICP）与 `rtabmap`（`Reg/Strategy: 2`、`Grid/Sensor: 2`）联合建图。

### 4. 前沿自主探索、Nav2 全向导航与行为层
- **前沿探索（`c21_slam/explorer.py` + `frontier.py`）**：在实时 `/map` 上提取前沿簇（`min_frontier_cells: 8`、`clearance: 0.3 m`）；`nav2_explore.yaml` 将 `global_costmap` 隔离为 `[static_layer, inflation_layer]` 防止盲区死锁；`ObstacleMemory` 记忆雷达扫空但深度可见的矮障；`stall_s: 10 s` 拉黑目标并通过 `escape_spots` 与面包屑 `Trail` 脱困，完成后自动返航并保存地图。
- **全向导航（`Nav2`）**：`AMCL`（`OmniMotionModel`）+ A* `NavfnPlanner` + `RegulatedPurePursuitController`（`0.22 m/s`，禁倒车）+ 自定义 `c21_nav_to_pose.xml` 行为树（1 Hz 重规划，移除 `Spin`/`BackUp`）。
- **雷达行为与视觉跟随（`c21_behaviors`）**：雷达 `guard`/`avoid`/`follow` 及融合宿主机 CUDA YOLOv8n、深度测距、HSV 重识别与雷达团块接力的 `vision_follow`。

---

## 五、构建、运行与测试

### 方式 A：原生 Ubuntu 22.04 + ROS 2 Humble（`rosdep` + `colcon`）

```bash
git clone https://github.com/SoledadAki/ROS-control.git
cd ROS-control

# 可选：导入第三方雷达驱动源码（若未通过 apt 安装）
vcs import jetson/c21_ws/src < c21.repos

source /opt/ros/humble/setup.bash
rosdep install --from-paths jetson/c21_ws/src --ignore-src -r -y
cd jetson/c21_ws
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash

# 在 RViz2 中预览 C21 URDF 模型与 TF 树
ros2 launch c21_description display.launch.py
```

### 方式 B：Jetson Orin NX Docker 部署与 CLI 运行

```bash
# 使用官方 ros:humble-ros-base 构建通用运行镜像（任意 arm64/amd64 主机可用）
docker build -f jetson/c21_ws/docker/Dockerfile.humble -t c21/runtime:p1 jetson/c21_ws

cd jetson/c21_ws
scripts/c21.sh build          # 在镜像内执行 colcon build --symlink-install
scripts/c21.sh up             # 启动底盘、安全层、TF、雷达、相机、网关（容器名 c21_robot）
scripts/c21.sh logs           # 查看日志
scripts/c21.sh test           # 运行全部 5 个功能包共 84 个 pytest 单元测试
```

各功能模式启动（纯 ROS 2 CLI，无需前端）：

```bash
# 基础栈（支持 lidar_port:=... 与 lidar_yaw:=... 覆盖）
ros2 launch c21_bringup robot.launch.py lidar:=true camera:=true lidar_yaw:=3.14159265

# 2D 建图（slam_toolbox）与保存地图
ros2 launch c21_bringup mapping.launch.py
ros2 run nav2_map_server map_saver_cli -f ~/c21_maps/my_map

# 精细建图（RTAB-Map，可选 features:=xfeat|orb, wheel_odom:=true|false, database_path:=...）
ros2 launch c21_bringup rtabmap_mapping.launch.py features:=xfeat
ros2 service call /rtabmap/rtabmap/backup std_srvs/srv/Empty {}

# 自主前沿探索（radius/minutes=0 表示不限）
ros2 launch c21_bringup rtabmap_explore.launch.py radius:=0 minutes:=0 features:=xfeat
ros2 topic pub -1 /c21/explore_cmd std_msgs/msg/String "{data: 'home'}"

# Nav2 全向导航 / 雷达行为 / 视觉跟随
ros2 launch c21_bringup navigation.launch.py map:=my_map maps_dir:=/root/c21_maps
ros2 launch c21_bringup lidar_behavior.launch.py behavior:=guard
ros2 launch c21_bringup vision_follow.launch.py
```

### 宿主机可选 `systemd` 服务

```bash
# YOLO 人体检测（vision_follow 与 RTAB-Map 动态人掩码依赖）
cp jetson/c21_ws/host/c21-yolo.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now c21-yolo

# WiFi 看门狗（可选，root）
sudo install -m755 jetson/c21_ws/host/c21-wifi-watchdog.sh /usr/local/bin/
sudo cp jetson/c21_ws/host/c21-wifi-watchdog.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now c21-wifi-watchdog.timer
```

---

## 六、实车与台架基准数据

| 项目 | 记录值 | 条件 / 备注 |
| --- | --- | --- |
| 前进 `0.50 m` / 左右横移 `0.50 m` | `0.501 m` / `0.49 m, 0.47 m` | 地面低速实测，`odom_scale_x/y = 1.0` |
| 原地转向 `45°` | `44.4°` | `yaw_source = gyro` |
| `0.50 m` 直行航向漂移 | `7.5° → 0.6°` | 启用 `heading_hold` 前后 |
| 相机地面外参残差 | `2 mm` | 空地 RANSAC 拟合 |
| `c21_depth_obstacles` / `icp_odometry` / `rtabmap` | `~7.5 Hz` / `~10 Hz` / `1 Hz (~25 ms)` | Jetson Orin NX 实测 |
| `xfeat_features` (ONNX CPU) / `yolo_server` (CUDA) | `~85 ms` (~2 Hz) / `~30 ms` | 容器 CPU / 宿主机 CUDA |
| 单元测试 | **84 个 pytest 用例** | `c21_base` 4, `c21_safety` 15, `c21_behaviors` 30, `c21_gateway` 9, `c21_slam` 26 |

---

## 七、已知限制与关联研究

- 雷达安装在车身偏后且被壳体遮挡固定扇区，Nav2 已禁用倒车与原地脱困，仲裁器对盲区方向强制限速。
- 容器未透传 GPU，因此 YOLOv8n 经宿主机服务调用、XFeat 以 CPU OpenCV DNN 运行。若关注同款 25 W Jetson Orin NX 上基于原生 CUDA 与 TensorRT FP16 的 **31.4 FPS 完整稠密动态 SLAM**，可参考配套研究仓库 **[SGX-SLAM](https://github.com/SoledadAki/SGX-SLAM)**。
- 上行 IMU 加速度幅值标定（台架约 9.0）与固件起步尖峰尚未在驱动侧补偿；`c21_gateway` 仅作可选局域网调试网关。

本项目基于 [MIT License](LICENSE) 开源发布。
