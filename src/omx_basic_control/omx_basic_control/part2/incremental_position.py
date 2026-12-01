import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from omx_basic_control.part1.forward import joint_angles_from_state

# Velocity controller: integrates the joint velocity reference delta_q (rad/s) from
# /joint_velocity_ref, q_ref = q_ref_old + delta_q * dt, and sends q_ref as joint goals.
JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4']
# Stop when no velocity reference has arrived for this long
REF_TIMEOUT = 0.2  # seconds


class IncrementalPositionNode(Node):
    def __init__(self):
        super().__init__('incremental_position_node')
        self.dt = .01
        self.q_ref = None
        self.q_measured = None
        self.qdot = None
        self.last_ref_time = None

        self.subscription = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10)
        self.velocity_ref_subscription = self.create_subscription(
            Float64MultiArray,
            '/joint_velocity_ref',
            self.set_ref_q,
            10
        )
        self.timer = self.create_timer(self.dt, self.step)
        self.pub = self.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)

    def set_ref_q(self, msg):
        self.qdot = np.array(msg.data)
        self.last_ref_time = self.get_clock().now()

    def incremental_position(self, q):
        return q + self.qdot*self.dt

    def joint_state_callback(self, msg: JointState):
        self.q_measured = np.array(joint_angles_from_state(msg))

    def step(self):
        if self.q_measured is None or self.last_ref_time is None:
            return
        age = (self.get_clock().now() - self.last_ref_time).nanoseconds * 1e-9
        if age > REF_TIMEOUT:
            self.q_ref = None
            return
        if self.q_ref is None:
            # Each motion starts from the measured pose
            self.q_ref = self.q_measured.copy()

        self.q_ref = self.incremental_position(self.q_ref)

        msg = JointTrajectory()
        msg.joint_names = JOINT_NAMES
        pt = JointTrajectoryPoint()
        pt.positions = self.q_ref.tolist()
        pt.time_from_start = Duration(sec=0, nanosec=int(self.dt * 1e9))
        msg.points = [pt]
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = IncrementalPositionNode()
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
