from glob import glob

from setuptools import setup

package_name = 'c21_slam'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/models', glob('models/*.onnx')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'rgbd_prep = c21_slam.rgbd_prep:main',
            'xfeat_features = c21_slam.xfeat_features:main',
            'explorer = c21_slam.explorer:main',
        ],
    },
)
