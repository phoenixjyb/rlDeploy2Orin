from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


RECOMO_OBS_DIM = 51
RECOMO_ACT_DIM = 5

RECOMO_LOOKAHEAD_NUM = 5
RECOMO_HIST_NUM = 3

RECOMO_Q_ORDER = (
    "base_joint_vx",
    "base_joint_vy",
    "base_joint_wz",
    "joint6_arm_yaw",
    "joint5_arm_pitch",
    "joint3_gimbal_yaw",
    "joint2_gimbal_pitch",
    "joint1_gimbal_roll",
)
RECOMO_YAW_JOINT = "base_joint_wz"
RECOMO_YAW_INDEX = RECOMO_Q_ORDER.index(RECOMO_YAW_JOINT)


def yaw_from_quat_xyzw(x: float, y: float, z: float, w: float) -> float:
    """Yaw (about +Z) from quaternion in ROS ordering (x,y,z,w)."""
    x = float(x)
    y = float(y)
    z = float(z)
    w = float(w)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


def body_vel_to_world(vx_body: float, vy_body: float, yaw: float) -> tuple[float, float]:
    cy = float(np.cos(float(yaw)))
    sy = float(np.sin(float(yaw)))
    vx_b = float(vx_body)
    vy_b = float(vy_body)
    vx_w = cy * vx_b - sy * vy_b
    vy_w = sy * vx_b + cy * vy_b
    return vx_w, vy_w


def _as_float32_xyz(xyz: Iterable[float]) -> np.ndarray:
    a = np.asarray(list(xyz), dtype=np.float32).reshape(-1)
    if a.shape != (3,):
        raise ValueError(f"Expected xyz=(3,), got {a.shape}")
    return a


@dataclass
class RecomoObsBuilder:
    lookahead_num: int = RECOMO_LOOKAHEAD_NUM
    hist_num: int = RECOMO_HIST_NUM
    chassis_hist: np.ndarray = field(default_factory=lambda: np.zeros((RECOMO_HIST_NUM, 3), dtype=np.float32))

    def reset(self) -> None:
        self.chassis_hist[...] = 0.0

    def update_chassis_hist(self, vx_world: float, vy_world: float, wz: float) -> np.ndarray:
        self.chassis_hist = np.roll(self.chassis_hist, -1, axis=0)
        self.chassis_hist[-1, :] = np.array([vx_world, vy_world, wz], dtype=np.float32)
        return self.chassis_hist

    def build_obs(
        self,
        *,
        base_x: float,
        base_y: float,
        base_yaw: float,
        vx_world: float,
        vy_world: float,
        wz: float,
        arm_yaw: float,
        arm_pitch: float,
        arm_yaw_vel: float,
        arm_pitch_vel: float,
        base_pos_xyz: Iterable[float],
        ee_pos_xyz: Iterable[float],
        target_xyz: Iterable[float],
        lookahead_xyz: Iterable[float],
        remain_ratio: float,
        gimbal_yaw: float = 0.0,
        gimbal_pitch: float = 0.0,
        gimbal_roll: float = 0.0,
        gimbal_yaw_vel: float = 0.0,
        gimbal_pitch_vel: float = 0.0,
        gimbal_roll_vel: float = 0.0,
    ) -> np.ndarray:
        if int(self.lookahead_num) != RECOMO_LOOKAHEAD_NUM or int(self.hist_num) != RECOMO_HIST_NUM:
            raise ValueError(
                f"Only lookahead_num={RECOMO_LOOKAHEAD_NUM} and hist_num={RECOMO_HIST_NUM} "
                f"are supported (got lookahead_num={self.lookahead_num}, hist_num={self.hist_num})."
            )

        q = np.array(
            [
                float(base_x),
                float(base_y),
                float(base_yaw),
                float(arm_yaw),
                float(arm_pitch),
                float(gimbal_yaw),
                float(gimbal_pitch),
                float(gimbal_roll),
            ],
            dtype=np.float32,
        )

        qdot = np.array(
            [
                float(vx_world),
                float(vy_world),
                float(wz),
                float(arm_yaw_vel),
                float(arm_pitch_vel),
                float(gimbal_yaw_vel),
                float(gimbal_pitch_vel),
                float(gimbal_roll_vel),
            ],
            dtype=np.float32,
        )

        yaw = float(q[RECOMO_YAW_INDEX])
        q_with_ang = np.concatenate(
            [q[:RECOMO_YAW_INDEX], np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32), q[RECOMO_YAW_INDEX + 1 :]],
            axis=0,
        )

        chassis_hist_flat = np.asarray(self.chassis_hist, dtype=np.float32).reshape(-1)
        base_pos = _as_float32_xyz(base_pos_xyz)
        ee_pos = _as_float32_xyz(ee_pos_xyz)
        target = _as_float32_xyz(target_xyz)

        lookahead = np.asarray(list(lookahead_xyz), dtype=np.float32).reshape(-1)
        if lookahead.shape != (RECOMO_LOOKAHEAD_NUM * 3,):
            raise ValueError(
                f"Expected lookahead flattened shape ({RECOMO_LOOKAHEAD_NUM*3},), got {lookahead.shape}"
            )

        obs = np.concatenate(
            [
                q_with_ang,
                qdot,
                chassis_hist_flat,
                base_pos,
                ee_pos,
                target,
                lookahead,
                np.array([float(remain_ratio)], dtype=np.float32),
            ],
            axis=0,
        ).astype(np.float32)

        if obs.shape != (RECOMO_OBS_DIM,):
            raise RuntimeError(f"recomo obs dim mismatch: expected {RECOMO_OBS_DIM}, got {obs.shape}")
        return obs

