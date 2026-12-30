"""Visualize the C21 URDF/Xacro model and TF tree in RViz2."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    urdf = os.path.join(get_package_share_directory('c21_description'), 'urdf', 'c21.urdf.xacro')
    robot_description = ParameterValue(
        Command(['xacro ', urdf, ' lidar_yaw:=', LaunchConfiguration('lidar_yaw')]),
        value_type=str,
    )

    return LaunchDescription([
        DeclareLaunchArgument('lidar_yaw', default_value='3.14159265'),
        DeclareLaunchArgument('rviz', default_value='true'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
            output='screen',
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            condition=IfCondition(LaunchConfiguration('rviz')),
            output='screen',
        ),
    ])
