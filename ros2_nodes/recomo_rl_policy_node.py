#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

# Make repo-local imports work when running as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rl_deploy2orin.onnx_policy import OnnxPolicy
from rl_deploy2orin.recomo_obs import RecomoObsBuilder, body_vel_to_world, yaw_from_quat_xyzw
from rl_deploy2orin.trajectory import SpeedProfileTarget, cumulative_lengths_xyz, lookahead_points
from rl_deploy2orin.urdf_fk import URDFKinematics, default_recomo_urdf_path


def _calib_pos_hw_to_urdf(q_hw: float, sign: float, zero_offset_rad: float) -> float:
    return float(sign) * float(q_hw) + float(zero_offset_rad)


def _calib_pos_urdf_to_hw(q_urdf: float, sign: float, zero_offset_rad: float) -> float:
    # q_urdf = sign*q_hw + offset  => q_hw = sign*(q_urdf - offset) (since sign in {+1,-1})
    return float(sign) * (float(q_urdf) - float(zero_offset_rad))


def _calib_vel_hw_to_urdf(qd_hw: float, sign: float) -> float:
    return float(sign) * float(qd_hw)


@dataclass(frozen=True)
class TopicConfig:
    odom_pose: str
    chassis_cmd_vel: str
    chassis_feedback_imu: str
    arm_joint_states: str
    arm_joint_command: str
    reference_ee_pose: str
    reference_index: str
    reference_path: str


@dataclass(frozen=True)
class ArmCalibConfig:
    ros_joint_names: tuple[str, str]
    urdf_joint_names: tuple[str, str]
    sign: tuple[float, float]
    zero_offset_rad: tuple[float, float]


@dataclass(frozen=True)
class FramesConfig:
    world_frame: str
    base_frame: str
    ee_frame: str


@dataclass(frozen=True)
class RecomoRos2Config:
    frames: FramesConfig
    topics: TopicConfig
    arm: ArmCalibConfig


def load_ros2_config(path: str) -> RecomoRos2Config:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML: expected dict, got {type(cfg)}")

    frames = cfg.get("frames", {}) or {}
    topics = cfg.get("topics", {}) or {}
    arm = cfg.get("arm", {}) or {}

    frames_cfg = FramesConfig(
        world_frame=str(frames.get("world_frame", "odom")),
        base_frame=str(frames.get("base_frame", "base_link")),
        ee_frame=str(frames.get("ee_frame", "ee_tool")),
    )
    topics_cfg = TopicConfig(
        odom_pose=str(topics.get("odom_pose", "/odom_wheel")),
        chassis_cmd_vel=str(topics.get("chassis_cmd_vel", "/mobile_base/commands/velocity")),
        chassis_feedback_imu=str(topics.get("chassis_feedback_imu", "/cr/chassis_imu")),
        arm_joint_states=str(topics.get("arm_joint_states", "/right_arm/joint_states")),
        arm_joint_command=str(topics.get("arm_joint_command", "/right_arm/joint_command")),
        reference_ee_pose=str(topics.get("reference_ee_pose", "/recomo/reference/ee_pose")),
        reference_index=str(topics.get("reference_index", "/recomo/reference/index")),
        reference_path=str(topics.get("reference_path", "/recomo/reference/path")),
    )

    ros_joint_names = tuple(arm.get("ros_joint_names", ["right_arm_joint5", "right_arm_joint6"]))
    urdf_joint_names = tuple(arm.get("urdf_joint_names", ["joint5_arm_pitch", "joint6_arm_yaw"]))
    sign = tuple(float(x) for x in arm.get("sign", [1, 1]))
    zero_offset_rad = tuple(float(x) for x in arm.get("zero_offset_rad", [0.0, 0.0]))
    if len(ros_joint_names) != 2 or len(urdf_joint_names) != 2:
        raise ValueError(f"Expected 2 arm joints, got ros={ros_joint_names}, urdf={urdf_joint_names}")

    arm_cfg = ArmCalibConfig(
        ros_joint_names=(str(ros_joint_names[0]), str(ros_joint_names[1])),
        urdf_joint_names=(str(urdf_joint_names[0]), str(urdf_joint_names[1])),
        sign=(float(sign[0]), float(sign[1])),
        zero_offset_rad=(float(zero_offset_rad[0]), float(zero_offset_rad[1])),
    )

    return RecomoRos2Config(frames=frames_cfg, topics=topics_cfg, arm=arm_cfg)


class _WarnThrottle:
    def __init__(self, min_period_s: float = 2.0) -> None:
        self.min_period_s = float(min_period_s)
        self._last_by_key: dict[str, float] = {}

    def should_log(self, key: str) -> bool:
        now = time.time()
        last = self._last_by_key.get(key, 0.0)
        if now - last >= self.min_period_s:
            self._last_by_key[key] = now
            return True
        return False


def main() -> None:
    p = argparse.ArgumentParser(description="recomoDemo1 RL policy node (base+arm only; gimbal ignored)")
    p.add_argument("--config", type=str, default=str(REPO_ROOT / "config" / "ros2_io_recomo.yaml"))
    p.add_argument("--model", type=str, default=str(REPO_ROOT / "models" / "policy_recomo.onnx"))
    p.add_argument("--stats", type=str, default=str(REPO_ROOT / "models" / "policy_recomo_stats.npz"))
    p.add_argument("--urdf", type=str, default="")
    p.add_argument("--provider", type=str, default="auto", help="auto|tensorrt|cuda|cpu")
    p.add_argument("--rate_hz", type=float, default=10.0)
    p.add_argument(
        "--target_mode",
        type=str,
        default="auto",
        help="auto|reference_index|speed_profile (auto uses reference_index if available, else speed_profile)",
    )
    p.add_argument("--lookahead_gap_m", type=float, default=0.1, help="Lookahead gap distance (meters)")
    p.add_argument("--traj_step_dt", type=float, default=0.0, help="Trajectory step dt (s). 0 => 1/rate_hz")
    p.add_argument("--traj_cruise_speed", type=float, default=0.2, help="Speed profile cruise speed (m/s)")
    p.add_argument("--traj_ramp_up_time", type=float, default=2.0, help="Speed profile ramp-up time (s)")
    p.add_argument("--traj_ramp_down_time", type=float, default=2.0, help="Speed profile ramp-down time (s)")
    p.add_argument("--enabled", action="store_true", help="Start publishing commands immediately (unsafe).")
    p.add_argument("--dry_run", action="store_true", help="Do not publish commands; log only.")
    args = p.parse_args()

    cfg = load_ros2_config(args.config)

    urdf_path = (args.urdf or "").strip() or default_recomo_urdf_path()
    if not urdf_path:
        raise SystemExit(
            "URDF path not provided and default not found. Set --urdf or export GIK_WBC9DOF_ROOT."
        )

    fk = URDFKinematics.from_file(urdf_path)
    policy = OnnxPolicy(model_path=args.model, stats_path=args.stats, provider=args.provider)
    obs_builder = RecomoObsBuilder()

    try:
        import rclpy
        from rclpy.node import Node
        from geometry_msgs.msg import Twist, TwistStamped
        from nav_msgs.msg import Odometry, Path
        from sensor_msgs.msg import Imu, JointState
        from std_msgs.msg import UInt32
        from geometry_msgs.msg import PoseStamped
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "ROS2 python deps missing (rclpy, messages). Run this on a ROS2 Humble machine or venv with system-site-packages."
        ) from exc

    class RecomoRlPolicyNode(Node):
        def __init__(self) -> None:
            super().__init__("recomo_rl_policy_node")

            self.cfg = cfg
            self.fk = fk
            self.policy = policy
            self.obs_builder = obs_builder
            self.enabled = bool(args.enabled)
            self.dry_run = bool(args.dry_run)

            self._warn = _WarnThrottle(2.0)

            self._odom: Optional[Odometry] = None
            self._imu: Optional[Imu] = None
            self._arm_js: Optional[JointState] = None
            self._ref_pose: Optional[PoseStamped] = None
            self._ref_idx: Optional[int] = None
            self._path_xyz: Optional[np.ndarray] = None  # (N,3)
            self._path_cum_len: Optional[np.ndarray] = None  # (N,)

            step_dt = float(args.traj_step_dt) if float(args.traj_step_dt) > 0.0 else 1.0 / max(
                1e-3, float(args.rate_hz)
            )
            self._target_profile = SpeedProfileTarget(
                step_dt=step_dt,
                cruise_speed=float(args.traj_cruise_speed),
                ramp_up_time=float(args.traj_ramp_up_time),
                ramp_down_time=float(args.traj_ramp_down_time),
            )

            self.pub_cmd_vel = self.create_publisher(Twist, self.cfg.topics.chassis_cmd_vel, 10)
            self.pub_arm_cmd = self.create_publisher(TwistStamped, self.cfg.topics.arm_joint_command, 10)

            self.create_subscription(Odometry, self.cfg.topics.odom_pose, self._on_odom, 50)
            self.create_subscription(Imu, self.cfg.topics.chassis_feedback_imu, self._on_imu, 50)
            self.create_subscription(JointState, self.cfg.topics.arm_joint_states, self._on_arm_js, 50)
            self.create_subscription(PoseStamped, self.cfg.topics.reference_ee_pose, self._on_ref_pose, 10)
            self.create_subscription(UInt32, self.cfg.topics.reference_index, self._on_ref_idx, 10)
            self.create_subscription(Path, self.cfg.topics.reference_path, self._on_ref_path, 1)

            period_s = 1.0 / max(1e-3, float(args.rate_hz))
            self.timer = self.create_timer(period_s, self._on_timer)

            self.get_logger().info(f"Loaded ONNX providers: {self.policy.providers}")
            self.get_logger().info(f"URDF: {self.fk.urdf_path}")
            self.get_logger().info(
                f"Topics: odom={self.cfg.topics.odom_pose}, imu={self.cfg.topics.chassis_feedback_imu}, "
                f"arm_js={self.cfg.topics.arm_joint_states}, ref_path={self.cfg.topics.reference_path}"
            )
            self.get_logger().warn("RL policy node is DISABLED (no commands will be sent)" if not self.enabled else
                                   "RL policy node is ENABLED (will command hardware!)")

        def _on_odom(self, msg: Odometry) -> None:
            self._odom = msg

        def _on_imu(self, msg: Imu) -> None:
            self._imu = msg

        def _on_arm_js(self, msg: JointState) -> None:
            self._arm_js = msg

        def _on_ref_pose(self, msg: PoseStamped) -> None:
            self._ref_pose = msg

        def _on_ref_idx(self, msg: UInt32) -> None:
            self._ref_idx = int(msg.data)

        def _on_ref_path(self, msg: Path) -> None:
            poses = msg.poses
            xyz = np.zeros((len(poses), 3), dtype=np.float32)
            for i, ps in enumerate(poses):
                xyz[i, 0] = float(ps.pose.position.x)
                xyz[i, 1] = float(ps.pose.position.y)
                xyz[i, 2] = float(ps.pose.position.z)
            self._path_xyz = xyz
            self._path_cum_len = cumulative_lengths_xyz(xyz)
            self._target_profile.reset()

        def _publish_zero(self) -> None:
            if self.dry_run:
                return
            tw = Twist()
            tw.linear.x = 0.0
            tw.linear.y = 0.0
            tw.angular.z = 0.0
            self.pub_cmd_vel.publish(tw)

        def _extract_arm_urdf_state(self) -> tuple[float, float, float, float, float, float]:
            # returns: (joint6_yaw, joint5_pitch, joint6_yaw_vel, joint5_pitch_vel, joint5_hw, joint6_hw)
            js = self._arm_js
            if js is None:
                raise RuntimeError("arm_joint_states missing")

            name_to_idx = {n: i for i, n in enumerate(js.name)}
            rn0, rn1 = self.cfg.arm.ros_joint_names
            if rn0 not in name_to_idx or rn1 not in name_to_idx:
                raise RuntimeError(f"arm_joint_states missing joints: expected {self.cfg.arm.ros_joint_names}")

            i0 = int(name_to_idx[rn0])  # right_arm_joint5 (pitch)
            i1 = int(name_to_idx[rn1])  # right_arm_joint6 (yaw)

            q_hw_0 = float(js.position[i0]) if i0 < len(js.position) else 0.0
            q_hw_1 = float(js.position[i1]) if i1 < len(js.position) else 0.0
            qd_hw_0 = float(js.velocity[i0]) if i0 < len(js.velocity) else 0.0
            qd_hw_1 = float(js.velocity[i1]) if i1 < len(js.velocity) else 0.0

            s0, s1 = self.cfg.arm.sign
            o0, o1 = self.cfg.arm.zero_offset_rad
            # mapping: joint5_pitch (idx0), joint6_yaw (idx1)
            q_urdf_pitch = _calib_pos_hw_to_urdf(q_hw_0, s0, o0)
            q_urdf_yaw = _calib_pos_hw_to_urdf(q_hw_1, s1, o1)
            qd_urdf_pitch = _calib_vel_hw_to_urdf(qd_hw_0, s0)
            qd_urdf_yaw = _calib_vel_hw_to_urdf(qd_hw_1, s1)

            return q_urdf_yaw, q_urdf_pitch, qd_urdf_yaw, qd_urdf_pitch, q_hw_0, q_hw_1

        def _compute_target_and_lookahead(self, *, enabled: bool) -> tuple[np.ndarray, np.ndarray, float]:
            # target: (3,), lookahead_flat: (15,), remain_ratio: float
            path = self._path_xyz
            idx = self._ref_idx
            cum = self._path_cum_len

            mode = (args.target_mode or "auto").strip().lower()
            if mode not in {"auto", "reference_index", "speed_profile"}:
                raise ValueError(f"Unknown --target_mode={args.target_mode!r}")

            use_ref_idx = bool(mode == "reference_index" or (mode == "auto" and idx is not None))

            if path is not None and path.size > 0:
                n = int(path.shape[0])
                if use_ref_idx:
                    i = int(np.clip(int(idx or 0), 0, n - 1))
                else:
                    if cum is None or cum.size != n:
                        cum = cumulative_lengths_xyz(path)
                        self._path_cum_len = cum
                    if enabled:
                        self._target_profile.step()
                    i = int(np.clip(self._target_profile.traj_index(cum), 0, n - 1))

                target = path[i].astype(np.float32)
                look = lookahead_points(
                    path_xyz=path,
                    traj_id=i,
                    fut_gap_m=float(args.lookahead_gap_m),
                    ahead_num=int(self.obs_builder.lookahead_num),
                )
                look_flat = look.reshape(-1)
                remain = float(np.clip((n - i) / max(1, n), 0.0, 1.0))
                return target, look_flat, remain

            # fallback: use reference pose if present, else zeros
            if self._ref_pose is not None:
                p = self._ref_pose.pose.position
                target = np.array([p.x, p.y, p.z], dtype=np.float32)
            else:
                target = np.zeros(3, dtype=np.float32)
            look_flat = np.tile(target.reshape(1, 3), (self.obs_builder.lookahead_num, 1)).reshape(-1)
            remain = 1.0
            return target, look_flat.astype(np.float32), float(remain)

        def _on_timer(self) -> None:
            if self._odom is None or self._imu is None or self._arm_js is None:
                if self._warn.should_log("missing_inputs"):
                    self.get_logger().warn(
                        f"Waiting for inputs: odom={self._odom is not None}, imu={self._imu is not None}, "
                        f"arm_js={self._arm_js is not None}"
                    )
                self._publish_zero()
                return

            odom = self._odom
            imu = self._imu
            try:
                arm_yaw, arm_pitch, arm_yaw_vel, arm_pitch_vel, q_hw_pitch, q_hw_yaw = self._extract_arm_urdf_state()
            except Exception as exc:
                if self._warn.should_log("arm_state"):
                    self.get_logger().warn(f"Arm state invalid: {exc}")
                self._publish_zero()
                return

            # base pose from odom
            px = float(odom.pose.pose.position.x)
            py = float(odom.pose.pose.position.y)
            pz = float(odom.pose.pose.position.z)
            q = odom.pose.pose.orientation
            yaw = yaw_from_quat_xyzw(q.x, q.y, q.z, q.w)

            # chassis feedback (body frame velocities are encoded into Imu.orientation.{x,y,z})
            vx_body = float(imu.orientation.x)
            vy_body = float(imu.orientation.y)
            wz = float(imu.orientation.z)
            vx_w, vy_w = body_vel_to_world(vx_body, vy_body, yaw)

            self.obs_builder.update_chassis_hist(vx_w, vy_w, wz)

            # FK joint map (ignore gimbal)
            q_fk = {
                "base_joint_vx": px,
                "base_joint_vy": py,
                "base_joint_wz": yaw,
                "joint6_arm_yaw": arm_yaw,
                "joint5_arm_pitch": arm_pitch,
                "joint3_gimbal_yaw": 0.0,
                "joint2_gimbal_pitch": 0.0,
                "joint1_gimbal_roll": 0.0,
            }

            try:
                # Match training env: PyBullet getLinkState()[0] returns COM position.
                base_pos = self.fk.link_com_position(self.cfg.frames.base_frame, q_fk)
                ee_pos = self.fk.link_com_position(self.cfg.frames.ee_frame, q_fk)
            except Exception as exc:
                if self._warn.should_log("fk"):
                    self.get_logger().warn(f"FK failed: {exc}")
                self._publish_zero()
                return

            target, look_flat, remain = self._compute_target_and_lookahead(enabled=bool(self.enabled))

            obs = self.obs_builder.build_obs(
                base_x=px,
                base_y=py,
                base_yaw=yaw,
                vx_world=vx_w,
                vy_world=vy_w,
                wz=wz,
                arm_yaw=arm_yaw,
                arm_pitch=arm_pitch,
                arm_yaw_vel=arm_yaw_vel,
                arm_pitch_vel=arm_pitch_vel,
                base_pos_xyz=base_pos,
                ee_pos_xyz=ee_pos,
                target_xyz=target,
                lookahead_xyz=look_flat,
                remain_ratio=remain,
            )

            # policy inference
            try:
                act = self.policy.predict(obs)
            except Exception as exc:
                if self._warn.should_log("onnx"):
                    self.get_logger().warn(f"ONNX inference failed: {exc}")
                self._publish_zero()
                return

            act = np.asarray(act, dtype=np.float32).reshape(-1)
            if act.shape != (5,):
                if self._warn.should_log("act_shape"):
                    self.get_logger().warn(f"Unexpected action shape: {act.shape}")
                self._publish_zero()
                return

            # map actions to commands (match training MobileMMTrajEnv.step)
            vx_cmd = float(act[0]) * 0.5
            vy_cmd = float(act[1]) * 0.5
            wz_cmd = float(act[2]) * 0.1
            dq_yaw = float(act[3]) * 0.02
            dq_pitch = float(act[4]) * 0.02

            if not self.enabled:
                if self._warn.should_log("disabled"):
                    self.get_logger().info(
                        f"DISABLED: act={act.tolist()} cmd(vx,vy,wz)=({vx_cmd:+.3f},{vy_cmd:+.3f},{wz_cmd:+.3f})"
                    )
                self._publish_zero()
                return

            if self.dry_run:
                self.get_logger().info(
                    f"dry_run: cmd(vx,vy,wz)=({vx_cmd:+.3f},{vy_cmd:+.3f},{wz_cmd:+.3f}) "
                    f"dq(yaw,pitch)=({dq_yaw:+.4f},{dq_pitch:+.4f})"
                )
                return

            # publish base velocity command (body frame)
            tw = Twist()
            tw.linear.x = vx_cmd
            tw.linear.y = vy_cmd
            tw.angular.z = wz_cmd
            self.pub_cmd_vel.publish(tw)

            # arm: integrate in URDF space then convert back to hardware joint space
            yaw_target = arm_yaw + dq_yaw
            pitch_target = arm_pitch + dq_pitch

            # clamp using URDF limits if present
            for jn, v in [("joint6_arm_yaw", yaw_target), ("joint5_arm_pitch", pitch_target)]:
                lo, hi = self.fk.joint_limit(jn)
                if lo is not None and hi is not None and float(lo) <= float(hi):
                    if jn == "joint6_arm_yaw":
                        yaw_target = float(np.clip(v, float(lo), float(hi)))
                    else:
                        pitch_target = float(np.clip(v, float(lo), float(hi)))

            # Convert desired URDF targets to HW targets
            rn_pitch, rn_yaw = self.cfg.arm.ros_joint_names  # [joint5, joint6]
            s_pitch, s_yaw = self.cfg.arm.sign
            o_pitch, o_yaw = self.cfg.arm.zero_offset_rad

            hw_pitch_target = _calib_pos_urdf_to_hw(pitch_target, s_pitch, o_pitch)
            hw_yaw_target = _calib_pos_urdf_to_hw(yaw_target, s_yaw, o_yaw)

            cmd = TwistStamped()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.header.frame_id = self.cfg.frames.base_frame
            cmd.twist.linear.x = float(hw_pitch_target)
            cmd.twist.linear.y = float(hw_yaw_target)
            cmd.twist.angular.x = 0.0
            cmd.twist.angular.y = 0.0
            self.pub_arm_cmd.publish(cmd)

    rclpy.init()
    node = RecomoRlPolicyNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
