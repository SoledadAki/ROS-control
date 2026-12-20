# ROS-control

C21 麦克纳姆轮移动机器人的 ROS 2 Humble 控制与建图导航工作区，运行在 Jetson Orin NX 16G 上。覆盖底层串口驱动、速度仲裁与深度防撞/防跌落、`slam_toolbox` 2D 建图、`RTAB-Map`（点到面 ICP + XFeat / ORB）RGB-D/LiDAR 融合建图、前沿自主探索、Nav2 全向导航，以及雷达警卫与视觉-雷达融合跟随。

宿主机保留 Ubuntu 20.04 / L4T 35.5 原有的 ROS 1 Noetic 与 CUDA 环境；ROS 2 Humble 运行在 `--net=host` 的 Docker 容器（`c21_robot`）内，`ROS_DOMAIN_ID=30`，`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`。需要 GPU 的 YOLOv8n 推理作为宿主机 systemd 用户服务运行，通过本地回环 TCP 提供给容器。

## 系统架构与 TF 树

```text
  OpenRF4 (STM32F407)        RPLIDAR C1              Orbbec Gemini 336L (RGB-D)
   /dev/ttyTHS0 115200      460800 by-id                  USB 3.2 640x480@15
           │                      │                           │            │
           ▼                      ▼                           ▼            ▼
       c21_base              sllidar_node                rgbd_prep    depth_obstacles
   odom / imu / battery          /scan                   (320x240,    (3.5-32 cm 矮障,
   heading_hold / ZUPT            │                    YOLO 去行人)    cliff_guard)
           │                      ├──────────┬────────────────┤            │
           │                      │          ▼                ▼            │
           │                      │    slam_toolbox      RTAB-Map          │
           │                      │    / icp_odom      (+ XFeat ONNX)      │
           │                      │          │                │            │
           │                      ▼          ▼                ▼            │
           │                  c21_behaviors        Nav2 / explorer         │
           │                 (cmd_vel_behavior)     (cmd_vel_nav)          │
           │                      │                      │                 │
           │  (可选) c21_gateway ─┼─ cmd_vel_app ────────┤                 │
           │                      ▼                      ▼                 ▼
           │                   c21_safety / arbiter (estop > app > behavior > nav)
           │                    限速限加速度 · 雷达盲区限速 · 深度障碍/悬崖刹停
           │                                       │
           └────────────── /cmd_vel_safe ──────────┘
```

TF 树（定义在 `jetson/c21_ws/src/c21_description/urdf/c21.urdf.xacro`）：

```text
map
 ├─(slam_toolbox)──▶ odom
 └─(RTAB-Map)──────▶ icp_odom ──(icp_odometry)──▶ odom
                                                    └─(c21_base)──▶ base_footprint
                                                                      └─ base_link
                                                                          ├─ imu_link
                                                                          ├─ lidar_link (yaw = π)
                                                                          ├─ arm_0_link (revolute ±0.785 rad)
                                                                          │    └─ camera_link
                                                                          └─ wheel_{lf,rf,lb,rb}_link
```

`RTAB-Map` 模式下 `icp_odometry` 发布 `icp_odom → odom`，不替换轮式里程计原有 `odom → base_footprint` 链路，因此 `c21_base` 和安全/行为节点无需改动。

## 硬件参数、外参与串口协议

| 部件 | 规格 / 安装参数 | 说明 |
| --- | --- | --- |
| 主控 | Jetson Orin NX 16G | Ubuntu 20.04 / L4T 35.5，ROS 2 Humble 运行于 Docker |
| 底盘 | C21 麦轮，实测约 27 × 25 cm | OpenRF4 (STM32F407)，碰撞/导航足迹取 `0.30 × 0.30 m` |
| 雷达 | Slamtec RPLIDAR C1 (CP2102N) | 460800，`by-id` 路径固定，扫描平面离地约 9 cm |
| 相机 | Orbbec Gemini 336L | USB 3.2，彩色 MJPG + 深度均 640×480 @ 15 fps |
| 供电 | 3S 电池（8.4–12.6 V） | 固件电池字节为该区间百分比，驱动按此换算电压与电量 |
| 云台 | 舵机云台（`arm_0_joint`） | 软件限位 `±0.78 rad` |

传感器外参（相对 `base_link`，单位 m / rad）：

| Link | `xyz` | `rpy` | 备注 |
| --- | --- | --- | --- |
| `imu_link` | `-0.0531, 0.0196, 0.1060` | `0, 0, 0` | 厂家名义外参 |
| `lidar_link` | `0.0853, -0.0001, 0.1089` | `0, 0, 3.14159265` | 后向扇区被壳体遮挡 |
| `arm_0_link` | `0.0112, 0, 0.1493` | `0, 0, 0` | 绕 `-Z` 旋转 |
| `camera_link`（相对 `arm_0_link`） | `0.0441, 0.0002, 0.0867` | `0.0777, 0.1059, 0` | 2026-11-18 空地 RANSAC 地面拟合，残差 2 mm（俯仰约 6.1°、横滚约 4.5°） |

> 相机外参重拟合前，旧值存在 3.3° 俯仰偏差，会导致前方 0.6–1.2 m 的平地被抬高 3.6–7.7 cm 而误报为深度障碍。

OpenRF4 串口协议（`/dev/ttyTHS0`，115200 8N1，实现于 `c21_base/protocol.py`）：

- **下行帧**：`AA 55 <total_len> <id> <payload...> <sum8>`（`sum8` 为前面所有字节累加低 8 位）
  - `0x50` 速度帧：`vx, vy, wz` 三个大端 `int16`（单位 m/s、rad/s，×1000）
  - `0x51` IMU 校准：`0x00`
  - `0x66` 蜂鸣器：`times×1000, on_ms, off_ms`（大端 `int16`）
  - `0x90` 舵机/云台（`ID_IK`）：6 路角度（大端 `int16`，rad ×1000）+ `move_ms`（大端 `uint16`）
- **上行帧**（固定 36 字节）：`AA 55 <32B payload> <sum8> 7D`
  - 前 30 字节为 15 个大端 `int16`：三轴加速度（`/1671.84`）、三轴角速度（`×0.00026644`）、实测 `vx/vy/wz`（`/1000`）、6 路舵机反馈（`/1000`）
  - 后 2 字节：`battery_raw`（百分比）、`ultrasonic_raw`

## 算法实现与关键参数

### 1. 底盘驱动与里程计（`c21_base`）

- 下位机固件无指令看门狗，节点以 `send_rate: 20 Hz` 持续下发速度帧；超过 `cmd_timeout: 0.3 s` 未更新即输出零速，保持 `zero_hold: 1.0 s` 后停止发帧释放串口。
- 启动后静止采样 `2.0 s` 估计陀螺零偏，运行中在车轮静止超过 `0.5 s` 且角速度接近零偏时（`< 0.05 rad/s`）持续进行静止零速修正（ZUPT）。
- 直线行驶（`wz == 0`）时启用陀螺航向保持（`heading_hold: true`，`kp: 2.0`，最大修正 `0.3 rad/s`），抑制麦轮直行偏航漂移。
- 驱动层硬限幅 `max_linear: 0.5 m/s`、`max_angular: 1.5 rad/s`，`yaw_source: gyro`，`odom_scale_x/y: 1.0`。

### 2. 速度仲裁、雷达盲区与深度防撞/防跌落（`c21_safety`）

- **单一出口仲裁（`arbiter.py`）**：按 `estop > cmd_vel_app (0.3s) > cmd_vel_behavior (0.5s) > cmd_vel_nav (0.5s)` 仲裁后输出 `/cmd_vel_safe`；默认限速 `0.3 m/s`、`1.0 rad/s`，加速度 `0.8 m/s²`、`3.0 rad/s²`，减速倍率 `decel_factor: 3.0`。
- **扫掠碰撞与盲区限速**：使用 slab 方法计算矩形足迹（`robot_half_length: 0.15`，`robot_half_width: 0.13`，`side_margin: 0.01`，`stop_margin: 0.05`）沿当前平移方向的无碰撞距离，至少 `min_hits: 2` 个点命中才计入阻挡。车体壳体在雷达坐标系下的遮挡扇区设为 `blind_sectors_deg: [-82, -44, -12, 44, 48, 84]`，同时将 `< 0.14 m` 回波判为自遮挡；向全盲/半盲方向运动时分别限速 `0.08 / 0.15 m/s`。
- **深度矮障与记忆（`depth_obstacles.py`）**：雷达扫描面离地 9 cm，会漏掉低矮物体和高于扫描面但低于车顶（26 cm）的悬空物体。节点将深度图按 `stride: 2` 反投影到 `base_footprint`，保留高度 `0.035–0.32 m`、距离 `0.15–1.6 m` 的点，按 `0.03 m` 栅格聚合（每格 ≥4 像素，连续 `2` 帧确认），并在 `odom` 帧下记忆 `10 s` / `1.2 m`（防止矮障进入近场视野盲区后消失）；当新帧射线穿过记忆格且测得更远距离（`see_through_margin: 0.08 m`）时自动清除。
- **悬崖防跌落（`cliff_guard`）**：默认开启，将明显低于地面（`< -0.06 m`）的深度点射线与地平面 `z=0` 的交点（限 `cliff_range: 1.2 m` 内）抬高标记为低矮障碍点，让仲裁器和代价地图在台阶或高台边缘刹停。

### 3. 2D 建图（`slam_toolbox`）

配置见 `c21_bringup/config/slam_mapping.yaml`（在线异步模式，Ceres `SPARSE_NORMAL_CHOLESKY` + `SCHUR_JACOBI`）：

- `resolution: 0.05`，`min_laser_range: 0.20`（滤掉云台支架等自身回波），`max_laser_range: 12.0`。
- `occupancy_threshold: 0.25`、`min_pass_through: 3`，让走过的路人在后续扫描中被更快擦除。
- `distance_variance_penalty: 0.3`、`angle_variance_penalty: 0.5`（开阔走廊中更信任轮式里程计），并提高闭环阈值（`loop_match_minimum_response_coarse/fine: 0.45 / 0.55`）减少相似拐角的误闭环。

### 4. RGB-D + LiDAR 融合建图（`RTAB-Map` + `c21_slam`）

配置见 `c21_bringup/config/rtabmap_mapping.yaml` 与 `launch/rtabmap_mapping.launch.py`：

- **输入预处理与动态人掩码（`rgbd_prep.py`）**：因硬件深度-彩色对齐会裁掉近处地面（影响 `depth_obstacles`），该节点在软件侧以 320×240（`stride: 2`，截断 `4.0 m`）把深度投影到彩色坐标系并保持时间戳精确同步供 `rgbd_sync` 使用。若宿主机 `c21-yolo` 在线，则利用 YOLO 人体框提取近景深度带（20 分位 + `0.5 m`）将行人置零，同时剔除 `/c21/slam/scan` 中人体周围 `0.45 m` 半径及 `< 0.15 m` 的自身回波，避免动态行人被写入地图。
- **局部特征（`xfeat_features.py` + `xfeat.py`）**：默认启用 **XFeat（CVPR 2024）**。主干导出为 `c21_slam/models/xfeat_320x224.onnx`（2.59 MB），由 OpenCV DNN 在 CPU 上推理（2 线程），后处理（65 通道 softmax 热力图、5×5 NMS、`top_k: 500`、双三次采样 64 维浮点描述子）在 NumPy 中复现。为避免同一数据库混入两种描述子，若模型加载失败则整次会话回退到 ORB；单帧无特征点时写入哑特征防止 RTAB-Map 回退 ORB。可用 `features:=orb` 手动切回 ORB。
- **里程计与后端**：`icp_odometry` 使用 3DoF point-to-plane ICP（`VoxelSize: 0.05`，`K: 10`，`wheel_odom:=true` 时以 `odom` 为初值），发布 `icp_odom → odom`；`rtabmap` 采用 `Reg/Strategy: 2`（视觉初值 + ICP 精配准）、`RGBD/ProximityBySpace: true`、`Grid/Sensor: 2`（雷达 + 深度光线追踪生成 2D 栅格，`MaxGroundHeight: 0.05`、`MaxObstacleHeight: 0.35`）。深度压缩格式设为 `.png`（便于 Python 端直接读取）。

### 5. 前沿自主探索（`c21_slam/explorer.py` + `frontier.py`）

由 `rtabmap_explore.launch.py` 启动（复用 `rtabmap_mapping`，不启 `map_server`/`amcl`，直接规划在实时 `/map` 上）：

- **前沿搜索**：在占据栅格（`FREE_MAX: 25`，`OCC_MIN: 65`）上提取与未知区相邻的自由栅格并聚类（`min_frontier_cells: 8`），为每簇挑选满足 `clearance: 0.3 m` 的可达观测点。
- **全局代价地图隔离（`nav2_explore.yaml`）**：实测发现 `global_costmap` 叠加 `obstacle_layer` 后，因后向盲区无法清障及深度残留标记，会把已走过的空地误标死锁死；探图模式覆盖为 `[static_layer, inflation_layer]`，实时避障交由局部代价地图和仲裁器。
- **跨传感器矮障记忆（`ObstacleMemory`）**：对比 `local_costmap` 与全局 `/map`（忽略贴近墙体 2 格内的配准误差），记住“雷达扫空但相机能看见”的致命障碍格（如床底鞋架），连续 3 次在视野内确认畅通后遗忘；跳过规划路径（检查半径 `0.17 m`）穿过这些格子的前沿。
- **卡死检测与脱困**：连续 `stall_s: 10 s` 未产生有效位移/转向即取消并拉黑目标（`blacklist_radius: 0.5 m`）；若所有前沿与起点均不可达，先通过 `escape_spots` 在 12 个方向、`0.25 / 0.4 / 0.6 m` 处找能重新规划的空位（优先朝前），失败则沿面包屑轨迹 `Trail`（间距 `0.1 m`，保留 `4 m`）低速全向回退最多 3 次。
- **终止条件与速度覆盖**：支持 `radius`、`minutes`（默认均为 `0` 不限）以及低电量阈值（`battery_min: 25%`），完成后自动返航起点并触发 `save_req`；探图下 `FollowPath.desired_linear_vel` 覆盖为 `0.26 m/s`（仍受仲裁器 `0.3 m/s` 限幅）。

### 6. 全向导航（`Nav2`）

配置见 `c21_bringup/config/nav2.yaml` 与 `c21_nav_to_pose.xml`：

- `AMCL`：`OmniMotionModel`，`300–1500` 粒子，`laser_min_range: 0.20`。
- 全局规划：`NavfnPlanner`（`use_astar: true`，`tolerance: 0.3`）。
- 局部控制：实测 DWB 在终点附近易侧滑横摆，改用 `RegulatedPurePursuitController`（`0.22 m/s`，`allow_reversing: false`，`xy_goal_tolerance: 0.15`、`yaw_goal_tolerance: 0.15` 避免 AMCL 抖动引起原地来回转）。
- 自定义行为树（`c21_nav_to_pose.xml`）：1 Hz 重规划，受阻时清代价地图并等待 `3 s` 后重试（最多 10 次），移除 `Spin` / `BackUp` 避免盲倒。
- 代价地图 `obstacle_layer` 融合 `scan`（marking + clearing）、`c21/depth_obstacles`（marking）和 `c21/depth_floor`（clearing）。

### 7. 反应式行为与视觉跟随（`c21_behaviors`）

- **雷达行为（`lidar_behavior.py`）**：支持 `guard` / `avoid` / `follow`，目标按射线顺序聚类为包络 ≤ `0.6 m` 的团块。`guard` 原地学习环境 `2 s` 后对新靠近目标（`guard_delta: 0.25 m`，`guard_range: 1.5 m`）转向并鸣笛，静止时持续自愈更新背景（`guard_heal_s: 1.5 s`）。
- **视觉-雷达融合跟随（`vision_follow.py` + `person_track.py`）**：容器无 GPU 直通，由宿主机 `host/yolo_server.py` 监听 `127.0.0.1:5577` 运行 `~/yolov8n.pt`（按需加载，空闲 `120 s` 释放）。启动时锁定正前方 `2.5 m`、`±20°` 内连续 3 帧出现的人体，结合深度测距、HSV 衣着直方图重识别，以及丢失/过近时的雷达团块跟踪（`vision_lidar_gate: 0.3 m`），保持约 `1.0 m` 间距并在前方遇障时侧向绕行（`vision_avoid_clear: 0.45 m`）。

## 核心 ROS 2 话题

| 话题 | 类型 | 方向 / 说明 |
| --- | --- | --- |
| `/cmd_vel_app` / `/cmd_vel_behavior` / `/cmd_vel_nav` | `geometry_msgs/Twist` | 三级速度输入（高 → 低） |
| `/cmd_vel_safe` | `geometry_msgs/Twist` | 仲裁器唯一出口，`c21_base` 订阅 |
| `/c21/estop` | `std_msgs/Bool` | 急停锁存 |
| `/c21/behavior_hold` | `std_msgs/Bool` | 链路断开时暂停行为/探图并保留状态（`1 s` 租约续期） |
| `/c21/gimbal` / `/c21/beep` | `std_msgs/Float32` / `UInt8` | 云台目标角（rad）/ 蜂鸣次数 |
| `/odom` / `/imu/data_raw` / `/battery` | `Odometry` / `Imu` / `BatteryState` | 底盘反馈 |
| `/scan` | `sensor_msgs/LaserScan` | RPLIDAR C1 原始扫描 |
| `/c21/depth_obstacles` / `/c21/depth_floor` | `sensor_msgs/PointCloud2` | `base_footprint` 下深度障碍（含悬崖边缘）与地面清除点 |
| `/c21/slam/rgb` `/depth` `/camera_info` `/scan` | `Image` / `CameraInfo` / `LaserScan` | RTAB-Map 预处理与去行人后的输入 |
| `/c21/slam/rgbd_image_xf` | `rtabmap_msgs/RGBDImage` | 附带 XFeat 关键点与描述子的 RGB-D 帧 |
| `/c21/explore_cmd` / `/c21/explore_state` | `std_msgs/String` | 探索控制（`start|pause|resume|home|stop`）与 JSON 状态 |
| `/c21/behavior_state` / `/c21/safety_state` | `std_msgs/String` | 行为与仲裁器 JSON 状态 |

## 实测与基准数据

以下数据来自本机实车与台架记录（2026-11）：

| 项目 | 记录值 | 条件 / 备注 |
| --- | --- | --- |
| 前进 0.50 m | 0.501 m | 地面低速实测，`odom_scale_x = 1.0` |
| 左 / 右横移 0.50 m | 0.49 m / 0.47 m | 地面低速实测，`odom_scale_y = 1.0` |
| 原地转向 45° | 44.4° | `yaw_source = gyro` |
| 0.50 m 直行航向漂移 | 7.5° → 0.6° | 启用 `heading_hold`（`kp=2.0`, max `0.3 rad/s`）前后 |
| 相机地面外参残差 | 2 mm | 2026-11-18 空地 RANSAC 拟合 |
| `c21_depth_obstacles` | ~7.5 Hz / 单核约 31% | Jetson Orin NX CPU |
| `icp_odometry` | ~10 Hz | 台架测试（关闭轮式初值） |
| `rtabmap` | 1 Hz / ~25 ms/帧 | 台架测试 |
| `xfeat_features` (ONNX) | ~85 ms/帧（~2 Hz） | OpenCV DNN CPU，2 线程 |
| `yolo_server` (`yolov8n.pt`) | ~30 ms 推理 | Jetson 宿主机 CUDA |
| 单元测试 | 84 个 pytest 用例 | `c21_base` 4, `c21_safety` 15, `c21_behaviors` 30, `c21_gateway` 9, `c21_slam` 26 |

## 仓库目录

```text
jetson/c21_ws/
  docker/Dockerfile          ROS 2 Humble 运行镜像定义（基于本地 c21/ros2-humble:nav）
  scripts/c21.sh             容器构建、常驻启停、日志、shell、测试入口
  host/
    yolo_server.py           宿主机 CUDA 人体检测 TCP 服务（127.0.0.1:5577）
    c21-yolo.service         systemd 用户服务
    c21-wifi-watchdog.*      可选的 WiFi 断网重连定时任务（30 s 检测 / 120 s 冷却）
  src/
    c21_base                 OpenRF4 串口协议与底盘驱动节点
    c21_safety               速度仲裁器、深度障碍过滤与悬崖防跌落
    c21_behaviors            雷达避障/跟随/警卫与视觉-雷达融合跟随
    c21_slam                 rgbd_prep、XFeat ONNX 节点与导出工具、frontier 自主探索
    c21_bringup              launch 文件与 YAML/BT 参数
    c21_description          URDF/Xacro 与传感器外参
    c21_gateway              可选的 HTTP/WebSocket 控制与遥测网关（地图编辑与 /cloud 点云流）
```

## 构建、运行与测试

### 1. 构建与启动基础栈

```bash
cd jetson/c21_ws
scripts/c21.sh build          # 在镜像内执行 colcon build --symlink-install
scripts/c21.sh up             # 启动底盘、安全层、TF、雷达、相机、网关（容器名 c21_robot）
scripts/c21.sh logs           # 查看日志
```

也可在容器内手动按参数启动：

```bash
ros2 launch c21_bringup robot.launch.py lidar:=true camera:=true lidar_yaw:=3.14159265
```

### 2. 各功能模式（纯 ROS 2 CLI，无需前端）

```bash
# 2D 建图（slam_toolbox）与保存地图
ros2 launch c21_bringup mapping.launch.py
ros2 run nav2_map_server map_saver_cli -f ~/c21_maps/my_map

# 精细建图（RTAB-Map，可选 features:=xfeat|orb，wheel_odom:=true|false）
ros2 launch c21_bringup rtabmap_mapping.launch.py features:=xfeat
ros2 service call /rtabmap/rtabmap/backup std_srvs/srv/Empty {}

# 自主前沿探索（radius/minutes 传 0 表示不限制）
ros2 launch c21_bringup rtabmap_explore.launch.py radius:=0 minutes:=0 features:=xfeat
ros2 topic pub -1 /c21/explore_cmd std_msgs/msg/String "{data: 'home'}"

# Nav2 全向导航
ros2 launch c21_bringup navigation.launch.py map:=my_map maps_dir:=/root/c21_maps

# 雷达行为（guard / avoid / follow）
ros2 launch c21_bringup lidar_behavior.launch.py behavior:=guard

# 视觉-雷达融合跟随（需先在宿主机启用 c21-yolo.service）
ros2 launch c21_bringup vision_follow.launch.py
```

重新导出 XFeat ONNX 模型（需在带 PyTorch 的宿主机执行）：

```bash
/usr/bin/python3 jetson/c21_ws/src/c21_slam/tools/export_xfeat.py \
  <xfeat_repo_path> jetson/c21_ws/src/c21_slam/models/xfeat_320x224.onnx 320 224
```

### 3. 宿主机可选服务

```bash
# YOLO 人体检测（vision_follow 与 RTAB-Map 动态人掩码依赖）
cp jetson/c21_ws/host/c21-yolo.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now c21-yolo

# WiFi 看门狗（可选，root）
sudo install -m755 jetson/c21_ws/host/c21-wifi-watchdog.sh /usr/local/bin/
sudo cp jetson/c21_ws/host/c21-wifi-watchdog.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now c21-wifi-watchdog.timer
```

### 4. 单元测试

`scripts/c21.sh test` 默认仅运行 `c21_base` 与 `c21_safety`；跑全部 84 个用例可在容器内执行：

```bash
scripts/c21.sh shell
python3 -m pytest -q src/c21_base/test src/c21_safety/test src/c21_behaviors/test src/c21_gateway/test src/c21_slam/test
```

## 已知限制

- 雷达安装在车身偏后且被壳体遮挡固定扇区，车尾无激光覆盖；Nav2 已禁用倒车与原地脱困，仲裁器对盲区方向强制限速。
- 运行容器未透传 GPU，因此 YOLOv8n 需经宿主机 `c21-yolo` 服务调用，XFeat 以 CPU OpenCV DNN 运行（约 2 Hz）。
- `docker/Dockerfile` 依赖本地基础镜像 `c21/ros2-humble:nav`，仓库未包含该镜像构建脚本；其他环境需自行基于 ROS 2 Humble 安装 `navigation2`、`slam_toolbox` 与相应依赖。
- 上行 IMU 加速度幅值标定（台架约 9.0）与固件起步尖峰尚未在驱动侧补偿。
- `c21_gateway` 仅用于局域网调试可视化与远程指令接入，核心 ROS 2 功能与复刻均不依赖它。
