from setuptools import setup

package_name = 'omx_basic_control'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name, package_name + '.part1', package_name + '.part2'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            # Part 1
            'forward_kin = omx_basic_control.part1.forward:main',
            'inverse_kin = omx_basic_control.part1.inverse:main',
            'omx_basic_control = omx_basic_control.part1.omx_basic_control:main',
            # Part 2
            'velocity_kinematics = omx_basic_control.part2.velocity_kinematics_node:main',
            'incremental_position = omx_basic_control.part2.incremental_position:main',
            'straight_line = omx_basic_control.part2.straight_line_movement:main',
        ],
    },
)
