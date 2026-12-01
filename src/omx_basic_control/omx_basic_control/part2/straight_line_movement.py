import csv

import matplotlib
matplotlib.use('Agg')            # save to a file without opening a window
import matplotlib.pyplot as plt
import rclpy
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float64MultiArray
from omx_interfaces.srv import EEToJointVelocity


class StraightLine(Node):
    def __init__(self):
        super().__init__('straight_line')
        self.y_speed = 0.02
        self.duration = 10.0
        self.start_time = None
        self.done = False
        self.log = []   # (t [s], x, y, z [m])
        self.client = self.create_client(EEToJointVelocity,
                           'inverse_velocity_kinematics')
        self.pub = self.create_publisher(Float64MultiArray,
                              '/joint_velocity_ref',
                              10)
        self.create_subscription(PoseStamped, '/fk_pose', self.pose_callback, 100)
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for inverse_velocity_kinematics service...')
        self.timer = self.create_timer(0.01, self.timer_callback)

    def elapsed(self):
        return (self.get_clock().now() - self.start_time).nanoseconds * 1e-9

    def finish(self):
        self.done = True
        self.timer.cancel()
        self.pub.publish(Float64MultiArray(data=[0.0, 0.0, 0.0, 0.0]))
        self.get_logger().info(f'Done: moved for {self.elapsed():.2f} s. Press Ctrl+C to save the plot')

    def timer_callback(self):
        if self.start_time is not None and self.elapsed() >= self.duration:
            self.finish()
            return
        request = EEToJointVelocity.Request()
        request.linear_velocity.y = self.y_speed
        future = self.client.call_async(request)
        future.add_done_callback(self.qdot_callback)

    def qdot_callback(self, future):
        if self.done:
            return
        response = future.result()
        if not response.success:
            self.get_logger().warn(response.message, throttle_duration_sec=1.0)
            return
        if self.start_time is None:
            self.start_time = self.get_clock().now()
            self.get_logger().info(f'Moving in +y at {self.y_speed} m/s for {self.duration} s')

        msg = Float64MultiArray()
        msg.data = response.joint_velocities
        self.pub.publish(msg)

    def pose_callback(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if not self.log:
            self.t0 = stamp
        p = msg.pose.position
        self.log.append((stamp - self.t0, p.x, p.y, p.z))

    def save_log(self, name='ee_log'):
        if not self.log:
            return
        data = np.array(self.log)
        with open(f'{name}.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['t_s', 'x_m', 'y_m', 'z_m'])
            writer.writerows(data)

        t, p = data[:, 0], data[:, 1:] * 1000          # mm for the plot
        fig, ax = plt.subplots()
        for i, label in enumerate('xyz'):
            ax.plot(t, p[:, i], label=label)
        ax.set_xlabel('time [s]')
        ax.set_ylabel('end-effector position [mm]')
        ax.set_title(f'v_ee = [0, {self.y_speed}, 0] m/s')
        ax.legend()
        ax.grid(True)
        fig.savefig(f'{name}.png', dpi=150)
        self.get_logger().info(f'Saved {name}.csv and {name}.png ({len(data)} samples)')


def main(args=None):
    rclpy.init(args=args)
    node = StraightLine()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save_log()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
