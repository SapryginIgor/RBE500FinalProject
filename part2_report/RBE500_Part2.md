# RBE 500 – Group Assignment Part 2: Velocity Kinematics and Straight-Line Motion

**Members: Daniel Ali, Igor Saprygin, and Jason Ward**

## System overview

![Part 2 nodes and the topics and service between them](images/system_overview.png)

*Part 2 nodes and the topics and service between them*

Every 10 ms, `straight_line` asks `velocity_kinematics` for the joint velocities that produce v, and `incremental_position` integrates them into joint goals for the robot. Three nodes read `/joint_states`; the Part 1 FK node's `/fk_pose` is recorded for the plots.

## 1. Velocity-level kinematics

The node `velocity_kinematics` offers two services that convert between joint and end-effector velocities with the robot Jacobian, evaluated at the joint angles last received on `/joint_states`.

### Jacobian from the Part 1 DH model

The Jacobian is built from the same DH table as our Part 1 forward kinematics, so the two can never disagree. The FK node works in DH joint variables, which relate to the ROS joint angles q (as reported by `/joint_states`) by q\* = [q1, π − q2, π − q3, −q4]. Link 2 is offset (128 mm up, 24 mm forward), so it is modelled as one link of length a2 = 130.2 mm with a constant angle offset β = asin(128 / 130.2) = 79.4°.

| Joint i | a_i [mm] | α_i | d_i [mm] | θ_i |
| --- | --- | --- | --- | --- |
| 1 | 0 | 90° | 96.326 | q1\* |
| 2 | 130.2 | 0 | 0 | 180° + β + q2\* |
| 3 | 124 | 0 | 0 | 180° − β + q3\* |
| 4 | 133.4 | 0 | 0 | q4\* |

Multiplying the DH transforms gives the frames T0, T1, …, T4 (T0 = identity, the base frame; T4 = the end effector). For revolute joint i, with z\_(i−1) and o\_(i−1) the z-axis and origin of the frame before it and o4 the end-effector position, the geometric Jacobian column is:

$$
J_i = \begin{bmatrix} z_{i-1} \times (o_4 - o_{i-1}) \\ z_{i-1} \end{bmatrix}, \quad i = 1, \dots, 4
$$

The top three rows give the linear velocity, the bottom three the angular velocity. Because the services take and return ROS joint rates, the chain rule through the mapping q → q\* adds one constant factor:

$$
J_{\mathrm{ROS}}(q) = J_{\mathrm{DH}}(q^*) \, \mathrm{diag}(1, -1, -1, -1)
$$

### The two services

Both use custom interfaces from our `omx_interfaces` package. Velocities are expressed in the robot base frame (x forward, y left, z up); joint velocities follow the ROS joint convention.

| Service | Type | Request | Response | Computation |
| --- | --- | --- | --- | --- |
| `/forward_velocity_kinematics` | `JointToEEVelocity` | `joint_velocities` (4 values, rad/s) | `linear_velocity` (m/s), `angular_velocity` (rad/s), `success`, `message` | [v; ω] = J(q) q̇ with the full 6×4 Jacobian |
| `/inverse_velocity_kinematics` | `EEToJointVelocity` | `linear_velocity` (m/s) | `joint_velocities` (4 values, rad/s), `success`, `message` | q̇ = J_v(q)⁺ v with the 3×4 linear part |

The inverse service uses only the linear part J_v. The arm has four joints but only three velocity components are constrained, so one degree of freedom is redundant. The Moore–Penrose pseudoinverse resolves it by returning the joint velocities with the smallest norm:

$$
\dot{q} = J_v^{+} v = J_v^{T} \left( J_v J_v^{T} \right)^{-1} v
$$

Both services return `success = false` with a message before the first joint state arrives, and the forward service also rejects a request that does not hold exactly four joint velocities.

### Test calls

With the arm at the home pose q = [0, −1.0, 0.7, 0.3] rad, requesting 10 mm/s in +y returns q̇ = [0.0636, 0, 0, 0] rad/s: at that pose +y is purely sideways, so only the base turns, at v / r = 0.01 / 0.157 rad/s. Feeding that q̇ into the forward service returns v = [0, 0.010, 0] m/s.

```
ros2 service call /inverse_velocity_kinematics omx_interfaces/srv/EEToJointVelocity "{linear_velocity: {x: 0.0, y: 0.01, z: 0.0}}"
ros2 service call /forward_velocity_kinematics omx_interfaces/srv/JointToEEVelocity "{joint_velocities: [0.0636, 0.0, 0.0, 0.0]}"
```

![Terminal: inverse velocity service call and response](images/inverse_velocity_call.png)
![Terminal: forward velocity service call and response](images/forward_velocity_call.png)


## 2. Incremental position references

The node `incremental_position` turns the position-controlled arm into a velocity-controlled one: it receives a joint velocity reference delta_q and integrates it into joint position goals every sampling interval.

### Reference update

The node subscribes to `/joint_velocity_ref` (`std_msgs/Float64MultiArray`, four values in rad/s) and keeps the latest value as delta_q. A timer runs every sampling_time = dt = 10 ms and applies the update from the assignment:

$$
q_{\mathrm{ref}} = q_{\mathrm{ref,old}} + \Delta q \cdot \Delta t
$$

At the start of each motion, q_ref is set to the measured joint angles from `/joint_states`, so the motion begins exactly where the arm is. If no delta_q has arrived for 0.2 s, the node stops publishing goals and clears q_ref; the arm then holds its last goal. This stops the arm if the sender finishes or crashes, and lets the next motion start cleanly from wherever the arm was moved in between.

### Sending joint goals

Each step publishes a `trajectory_msgs/JointTrajectory` on `/arm_controller/joint_trajectory`: joint names joint1 to joint4 and a single point with positions = q_ref and time_from_start = dt. Each new message replaces the previous goal, so the arm follows q_ref as it advances every 10 ms.

Because the input is a plain topic, the node can be tested on its own. Publishing a constant joint velocity turns the base at 0.05 rad/s, and the arm stops within 0.2 s of stopping the publisher:

```
ros2 topic pub -r 20 /joint_velocity_ref std_msgs/msg/Float64MultiArray "{data: [0.05, 0.0, 0.0, 0.0]}"
```

## 3. Straight-line motion

The node `straight_line` commands a constant Cartesian velocity v = [0, 0.02, 0] m/s for 10 s, which should move the end effector 200 mm along +y. It converts v to joint velocities with the inverse velocity service and feeds them to the incremental node as delta_q.

### How the nodes work together

The joint velocities that produce a constant v change as the arm moves, because the Jacobian depends on the pose. So the conversion is repeated every 10 ms:

1. `straight_line` sends v to `/inverse_velocity_kinematics`.
2. `velocity_kinematics` evaluates the Jacobian at the latest measured pose and returns q̇ = J_v+ v.
3. `straight_line` publishes q̇ on `/joint_velocity_ref`.
4. `incremental_position` uses it as delta_q, advances q_ref by delta_q * dt, and sends q_ref to the arm controller.
5. The arm moves, `/joint_states` reports the new pose, and the next request is answered with the Jacobian at that pose.

Each step therefore moves the tip by v * dt from where the arm currently is, and the steps add up to a straight line. Meanwhile, the Part 1 FK node turns every joint state into an end-effector pose on `/fk_pose`, which `straight_line` records.

### Timing and stopping

The service is called asynchronously (`call_async` with a callback), so the node never blocks while waiting for an answer; each reply is published as soon as it arrives. Timing starts at the first successful reply, when the arm actually begins to move. After 10 s, `straight_line` publishes a zero joint velocity, which stops the arm at once, and ignores any replies still in flight. On Ctrl+C it saves the recorded positions as `ee_log.csv` and plots them against time in `ee_log.png`.

## Results

Starting from the home pose, the end effector moved 200.6 mm along +y at 20.0 mm/s, while x and z stayed within a few millimetres of their start values. Figure 1 shows the position recorded from the FK node against time: y rises linearly for 10 s and then holds, and x and z stay flat.

| Quantity | Commanded | Measured |
| --- | --- | --- |
| Distance along y | 200 mm | 200.6 mm |
| Speed along y | 20.0 mm/s | 20.0 mm/s (slope of a linear fit) |
| Largest change in x | 0 mm | 1.2 mm |
| Largest change in z | 0 mm | 3.6 mm |

![End-effector x, y, z against time for the +y run at 0.02 m/s](images/figure1_final_run.png)

*Figure 1: End-effector position from the forward-kinematics node during the +y motion, v = [0, 0.02, 0] m/s for 10 s.*

![End-effector x, y, z against time for the earlier version with 100 ms trajectory goals](images/figure2_earlier_version.png)

*Figure 2: An earlier version that sent 100 ms trajectory goals (10 mm/s for 10 s). The arm lagged behind q_ref and the end effector dipped up to 18 mm in z; see Design decisions.*

The video of the straight-line motion is submitted separately. **[Add the video file name here.]**

## Design decisions

### Where the Jacobian is evaluated

The Jacobian is evaluated at the measured joint angles, while the incremental node integrates the resulting q̇ into q_ref. This is only consistent while the measured pose stays close to q_ref: a q̇ computed for one pose but added to another moves the tip in a slightly wrong direction, and nothing pulls it back, so the error accumulates.

In our setup each reference is sent as a 10 ms trajectory goal and the Dynamixel position controllers track it closely, so the two poses agree and the end effector stays on the line (Figure 1). An earlier version sent each goal with a 100 ms horizon to smooth the motion. The arm then lagged visibly behind q_ref, and in a 100 mm run at 10 mm/s the end effector dipped up to 18 mm in z (Figure 2). Returning to 10 ms goals removed the drift.

A more robust alternative is to evaluate the Jacobian at q_ref itself, by having the incremental node publish its reference to the velocity-kinematics node; the path then no longer depends on tracking lag. We kept the simpler design because tracking is tight at our speeds, and because the velocity services can then be called on their own, as in the section 1 tests, without a reference being published.

### Safety measures

- The incremental node stops sending goals 0.2 s after the last velocity reference, so the arm cannot keep moving after its sender stops or crashes.
- Every motion starts q_ref from the measured pose, so a stale reference cannot pull the arm back toward an old position after it was moved by hand, by another controller or by a restart.
- `straight_line` ends with an explicit zero velocity and ignores late service replies, so the motion stops on time.
- Speed and distance are kept well inside the workspace (20 mm/s, 200 mm from the home pose). Near full extension the Jacobian becomes ill-conditioned and the pseudoinverse demands large joint velocities.

## Running the code

The code is in two packages: `omx_basic_control` (nodes; Part 2 in `omx_basic_control/part2/`) and `omx_interfaces` (service definitions). Build once, then start the nodes in this order, each in its own terminal with the workspace sourced:

1. `colcon build --symlink-install --packages-select omx_interfaces omx_basic_control`
2. `ros2 launch open_manipulator_bringup open_manipulator_x.launch.py` – the robot and its controllers
3. `ros2 run omx_basic_control velocity_kinematics`
4. `ros2 run omx_basic_control incremental_position`
5. `ros2 run omx_basic_control forward_kin` – the Part 1 FK node, publishing `/fk_pose`
6. `ros2 run omx_basic_control straight_line` – runs the motion; press Ctrl+C after "Done" to save `ee_log.csv` and `ee_log.png`
