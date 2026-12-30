"""Fine mapping mode: RTAB-Map on depth camera + lidar + wheel odom. The user drives with the APP.

rgbd_prep (c21_slam) -> rgbd_sync -> rtabmap; icp_odometry refines the wheel odom with the scan
(TF icp_odom -> odom, so the wheel odom chain stays as it is). rtabmap publishes /map and
map -> icp_odom like slam_toolbox does map -> odom, so the gateway and APP work unchanged.
Database: ~/c21_maps/rtabmap_live.db, started fresh each time; map_save copies it to <name>.db.
features:=xfeat (default) puts XFeat keypoints/descriptors into the images (c21_slam xfeat_features)
and rtabmap uses those; features:=orb lets rtabmap extract its own.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

DB = '/root/c21_maps/rtabmap_live.db'


def generate_launch_description():
    params = os.path.join(get_package_share_directory('c21_bringup'), 'config', 'rtabmap_mapping.yaml')
    model = os.path.join(get_package_share_directory('c21_slam'), 'models', 'xfeat_320x224.onnx')
    xfeat = PythonExpression(["'", LaunchConfiguration('features'), "' == 'xfeat'"])
    images = PythonExpression(["'/c21/slam/rgbd_image_xf' if '", LaunchConfiguration('features'),
                               "' == 'xfeat' else '/c21/slam/rgbd_image'"])
    return LaunchDescription([
        # wheel_odom:=false runs ICP odometry without the wheel odom guess (chassis board off, bench tests)
        DeclareLaunchArgument('wheel_odom', default_value='true'),
        DeclareLaunchArgument('features', default_value='xfeat'),
        DeclareLaunchArgument('database_path', default_value=DB),
        Node(package='c21_slam', executable='rgbd_prep', name='c21_rgbd_prep', output='screen'),
        Node(package='rtabmap_sync', executable='rgbd_sync', name='rgbd_sync', output='screen',
             parameters=[{'approx_sync': False, 'sync_queue_size': 10}],
             remappings=[('rgb/image', '/c21/slam/rgb'), ('depth/image', '/c21/slam/depth'),
                         ('rgb/camera_info', '/c21/slam/camera_info'), ('rgbd_image', '/c21/slam/rgbd_image')]),
        Node(package='c21_slam', executable='xfeat_features', name='c21_xfeat', output='screen',
             parameters=[{'model': model}], condition=IfCondition(xfeat)),
        Node(package='rtabmap_odom', executable='icp_odometry', name='icp_odometry', namespace='rtabmap', output='screen',
             parameters=[params, {'frame_id': 'base_footprint', 'odom_frame_id': 'icp_odom',
                                  'guess_frame_id': PythonExpression(
                                      ["'odom' if '", LaunchConfiguration('wheel_odom'), "' == 'true' else ''"]), 'publish_tf': True}],
             remappings=[('scan', '/c21/slam/scan'), ('odom', '/icp_odom')]),
        Node(package='rtabmap_slam', executable='rtabmap', name='rtabmap', namespace='rtabmap', output='screen',
             parameters=[params, {'frame_id': 'base_footprint', 'map_frame_id': 'map',
                                  'subscribe_depth': False, 'subscribe_rgb': False,
                                  'subscribe_rgbd': True, 'subscribe_scan': True,
                                  'approx_sync': True, 'sync_queue_size': 20, 'topic_queue_size': 10,
                                  'database_path': LaunchConfiguration('database_path')}],
             remappings=[('rgbd_image', images), ('scan', '/c21/slam/scan'),
                         ('odom', '/icp_odom'), ('map', '/map')],
             arguments=['-d']),
    ])
