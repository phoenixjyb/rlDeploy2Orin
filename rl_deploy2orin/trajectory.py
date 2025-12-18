from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def cumulative_lengths_xyz(path_xyz: np.ndarray) -> np.ndarray:
    """Return cumulative arc-length per waypoint (meters), shape (N,)."""
    xyz = np.asarray(path_xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"Expected path_xyz shape (N,3), got {xyz.shape}")
    n = int(xyz.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    if n == 1:
        return np.zeros((1,), dtype=np.float64)

    seg = xyz[1:] - xyz[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.zeros((n,), dtype=np.float64)
    cum[1:] = np.cumsum(seg_len)
    return cum


def compute_s_from_step(
    *,
    step: int,
    total_len_m: float,
    step_dt: float = 0.1,
    cruise_speed: float = 0.2,
    ramp_up_time: float = 2.0,
    ramp_down_time: float = 2.0,
) -> float:
    """Training-matching speed profile (see JSONNearestTargetGenerator in cinebotRL).

    Returns traveled arc-length s in meters, clamped to [0,total_len_m].
    """
    step_dt = float(step_dt)
    v_cruise = float(cruise_speed)
    ramp_up = float(ramp_up_time)
    ramp_down = float(ramp_down_time)
    total_len = float(total_len_m)

    if total_len <= 0.0:
        return 0.0

    T_total = total_len / max(1e-12, v_cruise) + 0.5 * (ramp_up + ramp_down)
    t = float(int(step)) * step_dt

    if t <= 0.0:
        s = 0.0
    elif t < ramp_up:
        s = v_cruise * (t * t) / (2.0 * ramp_up)
    elif t < (T_total - ramp_down):
        s_ramp = 0.5 * v_cruise * ramp_up
        s = s_ramp + v_cruise * (t - ramp_up)
    elif t < T_total:
        tau = t - (T_total - ramp_down)
        s = total_len - 0.5 * v_cruise * ((ramp_down - tau) ** 2) / max(1e-12, ramp_down)
    else:
        s = total_len

    return float(max(0.0, min(s, total_len)))


def s_to_index(cum_len: np.ndarray, s_m: float) -> int:
    """Map arc-length s (meters) to a waypoint index (int)."""
    lpp = np.asarray(cum_len, dtype=np.float64).reshape(-1)
    n = int(lpp.shape[0])
    if n == 0:
        return 0
    if n == 1:
        return 0

    s = float(s_m)
    if s >= float(lpp[-1]):
        return n - 1
    if s <= 0.0:
        return 0

    lo = 0
    hi = n - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if float(lpp[mid]) <= s:
            if mid + 1 < n and float(lpp[mid + 1]) > s:
                lo = mid
                break
            lo = mid + 1
        else:
            hi = mid - 1
    return int(min(lo, n - 1))


def find_gap_id(path_xyz: np.ndarray, cur_id: int, fut_gap_m: float) -> int:
    """Training-matching lookahead spacing by Euclidean gap from current waypoint."""
    xyz = np.asarray(path_xyz, dtype=np.float64)
    n = int(xyz.shape[0])
    if n <= 1:
        return 0

    i0 = int(np.clip(int(cur_id), 0, n - 1))
    cur = xyz[i0]
    fut_gap = float(fut_gap_m)

    for i in range(i0, n):
        nxt = xyz[i]
        if float(np.linalg.norm(nxt - cur)) > fut_gap:
            return int(i - i0)
    return int((n - 1) - i0)


def lookahead_points(path_xyz: np.ndarray, traj_id: int, fut_gap_m: float, ahead_num: int) -> np.ndarray:
    """Return (ahead_num,3) lookahead points."""
    xyz = np.asarray(path_xyz, dtype=np.float64)
    n = int(xyz.shape[0])
    out = np.zeros((int(ahead_num), 3), dtype=np.float32)
    if n == 0:
        return out

    i0 = int(np.clip(int(traj_id), 0, n - 1))
    gap_id = int(find_gap_id(xyz, i0, float(fut_gap_m)))
    for k in range(int(ahead_num)):
        j = int(min(i0 + gap_id * (k + 1), n - 1))
        out[k, :] = xyz[j].astype(np.float32)
    return out


@dataclass
class SpeedProfileTarget:
    step_dt: float = 0.1
    cruise_speed: float = 0.2
    ramp_up_time: float = 2.0
    ramp_down_time: float = 2.0
    step_count: int = 0

    def reset(self) -> None:
        self.step_count = 0

    def step(self) -> int:
        self.step_count += 1
        return int(self.step_count)

    def traj_index(self, cum_len: np.ndarray) -> int:
        total_len = float(cum_len[-1]) if cum_len.size > 0 else 0.0
        s = compute_s_from_step(
            step=int(self.step_count),
            total_len_m=total_len,
            step_dt=float(self.step_dt),
            cruise_speed=float(self.cruise_speed),
            ramp_up_time=float(self.ramp_up_time),
            ramp_down_time=float(self.ramp_down_time),
        )
        return int(s_to_index(cum_len, s))

