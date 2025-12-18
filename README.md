# rlDeploy2Orin (recomoDemo1)

Deploy the **cinebotRL** policy for the **recomoDemo1** robot to **Jetson Orin (ROS2 Humble)**.

Key constraints:
- **No PyBullet on Orin**: we compute `ee_tool` position using a lightweight **URDF forward-kinematics** module.
- **RL controls base + arm only**: gimbal control stays with the existing **gikWBC9DOF** stack (`recomo_gimbal_controller_node`).
- ROS2 topic conventions follow **gikWBC9DOF** (`config/ros2_io_recomo.yaml`).

## What’s in here

- `models/policy_recomo.onnx` + `models/policy_recomo_stats.npz`: exported ONNX policy (obs_dim=51, act_dim=5).
- `config/ros2_io_recomo.yaml`: topic + calibration mapping (mirrors `gikWBC9DOF/config/ros2_io_recomo.yaml`).
- `rl_deploy2orin/urdf_fk.py`: fast URDF FK (no meshes, no physics).
- `rl_deploy2orin/recomo_obs.py`: builds the 51-dim observation used in training.
- `rl_deploy2orin/onnx_policy.py`: onnxruntime wrapper.
- `ros2_nodes/recomo_rl_policy_node.py`: ROS2 node (base+arm policy inference; **gimbal ignored**).

## Model I/O (recomo)

- Observation (51 floats):
  - `q_with_cos_sin_yaw` (9): `[base_x, base_y, cos(yaw), sin(yaw), arm_yaw, arm_pitch, gimbal_yaw, gimbal_pitch, gimbal_roll]`
  - `qdot` (8): joint velocities (base is **world-frame** x/y + yaw_rate)
  - `chassis_hist` (9): last 3 samples of `[vx_world, vy_world, wz]`
  - `base_pos` (3): `base_link` position in world
  - `ee_pos` (3): `ee_tool` position in world (FK)
  - `target` (3): current reference point
  - `lookahead` (15): 5 lookahead points
  - `remain_ratio` (1)
- Action (5 floats): `[vx_cmd, vy_cmd, wz_cmd, arm_yaw_delta, arm_pitch_delta]` in `[-1, 1]`

Policy → command mapping (matches training env `MobileMMTrajEnv`):
- Base:
  - `vx = 0.5 * vx_cmd` (m/s)
  - `vy = 0.5 * vy_cmd` (m/s)
  - `wz = 0.1 * wz_cmd` (rad/s)
- Arm:
  - `dq = 0.02 * [arm_yaw_delta, arm_pitch_delta]` (rad per 10Hz tick)

## Orin prerequisites

- ROS2 Humble installed (`rclpy` available).
- Python deps (suggested):
  - `numpy`
  - `onnxruntime` (CPU by default; on Orin you can swap in an NVIDIA-built onnxruntime with TensorRT EP if available)
  - `pyyaml`

## TensorRT (optional)

Build the TensorRT engine **on Orin** (device-specific):

```bash
trtexec --onnx=models/policy_recomo.onnx --saveEngine=models/policy_recomo_fp16.engine \
  --explicitBatch \
  --minShapes=observation:1x51 --optShapes=observation:4x51 --maxShapes=observation:16x51 \
  --fp16 --workspace=2048
```

## Running (ROS2)

This repo provides `ros2_nodes/recomo_rl_policy_node.py` for the base+arm policy.

URDF path is required for FK:
- Pass `--urdf /path/to/recomoDemo1.urdf`, or
- Export `GIK_WBC9DOF_ROOT=/path/to/gikWBC9DOF` (expects `models/recomoDemo1/recomoDemo1.urdf` under it).

Target / lookahead (match training):
- Default `--target_mode auto`:
  - Uses `/recomo/reference/index` if present, else uses a speed-profile over the path length (training-style).
- Lookahead points use a distance gap (`--lookahead_gap_m`, default `0.1m`) like the training env.

Recommended runtime stack on Orin:
- `recomo_reference_trajectory` (from gikWBC9DOF) publishes `/recomo/reference/*`
- `recomo_rl_policy_node` (this repo) publishes base+arm commands
- `recomo_gimbal_controller_node` (from gikWBC9DOF) publishes gimbal commands

We’ll wire up the exact launch flow once the Orin workspace layout is confirmed.
