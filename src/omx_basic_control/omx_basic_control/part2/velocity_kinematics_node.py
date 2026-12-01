"""Velocity Kinematics Node; Jacobian-based forward/inverse velocity services."""

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from omx_interfaces.srv import JointToEEVelocity, EEToJointVelocity
from omx_basic_control.part1.forward import (
    build_DH_matrix, get_DH_frames, ros_to_dh_angles, joint_angles_from_state)

# our mapping from ROS to DH convention is [q1, pi - q2, pi - q3, -q4]
# hence by chain rule J_ros = J_dh @ ROS_TO_DH, where ROS_TO_DH = diag([1, -1, -1, -1])
ROS_TO_DH_DERIVATIVE = np.diag([1.0, -1.0, -1.0, -1.0])
JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4']


def compute_jacobian(joint_angles):
    """Compute the analytical Jacobian matrix for the OpenManipulator-X."""
    DH_matrix = build_DH_matrix(ros_to_dh_angles(joint_angles))
    frames = get_DH_frames(DH_matrix)

    T_0_4 = frames[-1]
    p_ee = T_0_4[:3, 3]

    J_dh = np.zeros((6, 4))

    for i in range(4):
        T_0_i = frames[i]
        z_i = T_0_i[:3, 2]  # z-axis of the i-th frame
        p_i = T_0_i[:3, 3]  # position of the i-th frame

        # Linear velocity part
        J_v = np.cross(z_i, (p_ee - p_i))
        J_dh[:3, i] = J_v

        # Angular velocity part
        J_dh[3:, i] = z_i
    J_ros = J_dh @ ROS_TO_DH_DERIVATIVE
    return J_ros

class VelocityKinematicsNode(Node):
    def __init__(self):
        super().__init__('velocity_kinematics_node')
    
        self.srv_forward = self.create_service(
            JointToEEVelocity, 'forward_velocity_kinematics', self.forward_velocity_callback
        )
        self.srv_inverse = self.create_service(
            EEToJointVelocity, 'inverse_velocity_kinematics', self.inverse_velocity_callback
        )
        self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 10)
        self.q = None

    def joint_state_callback(self, msg):
        self.q = joint_angles_from_state(msg)

    def forward_velocity_callback(self, request, response):
        if self.q is None:
            response.success = False
            response.message = 'No /joint_states received yet'
            return response
            
        qdot = np.asarray(request.joint_velocities, dtype=float)

        if qdot.shape != (4,):
            response.success = False
            response.message = 'Four joints velocities expected'
            return response
        J = compute_jacobian(self.q)
        twist = J @ qdot

        response.success = True
        response.linear_velocity.x = float(twist[0])
        response.linear_velocity.y = float(twist[1])
        response.linear_velocity.z = float(twist[2])
        response.angular_velocity.x = float(twist[3])
        response.angular_velocity.y = float(twist[4])
        response.angular_velocity.z = float(twist[5])
        self.get_logger().info(f"Forward Velocity Calculated: {twist}")
        return response

    def inverse_velocity_callback(self, request, response):
        if self.q is None:
            response.success = False
            response.message = 'No /joint_states received yet'
            return response
        v_ee = np.array([request.linear_velocity.x, request.linear_velocity.y, request.linear_velocity.z])     

        J = compute_jacobian(self.q)[:3, :]  # Only take the linear velocity part of the Jacobian

        J_pinv = np.linalg.pinv(J)
        q_dot = J_pinv @ v_ee

        response.success = True
        response.joint_velocities = q_dot.tolist()
        self.get_logger().info(f"Inverse Velocity (Joint Rates) Calculated: {q_dot}")
        return response


def main(args=None):
    rclpy.init(args=args)
    node = VelocityKinematicsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
