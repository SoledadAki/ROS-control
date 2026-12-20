"""Autonomous exploration: RTAB-Map fine mapping + Nav2 on its live map + the frontier explorer.

    ros2 launch c21_bringup rtabmap_explore.launch.py radius:=8 minutes:=10   (0 = no limit)

rtabmap_mapping.launch.py as it is (rtabmap publishes /map and map -> icp_odom); Nav2 without
map_server / AMCL plans on that /map. The explorer (c21_slam) drives to frontiers within `radius`
m of the start for `minutes`, then back to the start, and asks the gateway to save the map.
Velocity goes to cmd_vel_nav, the lowest-priority arbiter source (capped there at max_linear);
slower close to obstacles.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

NODES = ['controller_server', 'planner_server', 'behavior_server', 'bt_navigator']


def generate_launch_description():
    share = get_package_share_directory('c21_bringup')
    cfg = os.path.join(share, 'config')
    params = os.path.join(cfg, 'nav2.yaml')
    bt = {'default_nav_to_pose_bt_xml': os.path.join(cfg, 'c21_nav_to_pose.xml')}
    slow = {'FollowPath.desired_linear_vel': 0.26,
            'FollowPath.use_cost_regulated_linear_velocity_scaling': True,
            'FollowPath.cost_scaling_dist': 0.3,       # a dorm is all within 0.5 m of something
            'FollowPath.cost_scaling_gain': 1.0,
            'FollowPath.regulated_linear_scaling_min_radius': 0.6,
            'FollowPath.rotate_to_heading_angular_vel': 0.9}
    to_nav = [('cmd_vel', 'cmd_vel_nav')]
    return LaunchDescription([
        DeclareLaunchArgument('radius', default_value='0'),
        DeclareLaunchArgument('minutes', default_value='0'),
        DeclareLaunchArgument('features', default_value='xfeat'),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'rtabmap_mapping.launch.py')),
            launch_arguments={'features': LaunchConfiguration('features')}.items()),

        Node(package='nav2_controller', executable='controller_server', name='controller_server',
             parameters=[params, slow], remappings=to_nav, output='screen'),
        Node(package='nav2_planner', executable='planner_server', name='planner_server',
             parameters=[params, os.path.join(cfg, 'nav2_explore.yaml')], output='screen'),
        Node(package='nav2_behaviors', executable='behavior_server', name='behavior_server',
             parameters=[params], remappings=to_nav, output='screen'),
        Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator',
             parameters=[params, bt], output='screen'),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_nav',
             parameters=[{'autostart': True, 'node_names': NODES, 'bond_timeout': 4.0}], output='screen'),

        Node(package='c21_slam', executable='explorer', name='c21_explorer', output='screen',
             parameters=[{'radius': ParameterValue(LaunchConfiguration('radius'), value_type=float),
                          'minutes': ParameterValue(LaunchConfiguration('minutes'), value_type=float)}]),
    ])
