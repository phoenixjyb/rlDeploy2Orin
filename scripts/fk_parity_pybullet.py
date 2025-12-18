#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rl_deploy2orin.urdf_fk import URDFKinematics, default_recomo_urdf_path


def _rewrite_recomo_urdf_for_pybullet(urdf_path: str) -> str:
    """Rewrite package://recomoDemo1/meshes/* URIs so PyBullet can load the URDF."""
    gik_root = os.environ.get("GIK_WBC9DOF_ROOT", "/home/converge/data/yanbo/gikWBC9DOF")
    mesh_dir = Path(gik_root) / "meshes" / "recomoDemo1"
    src = "package://recomoDemo1/meshes/"
    dst = str(mesh_dir) + "/"

    p = Path(urdf_path)
    text = p.read_text(encoding="utf-8", errors="replace")
    rewritten = text.replace(src, dst)
    if rewritten == text:
        return str(p)

    fd, out = tempfile.mkstemp(prefix="recomoDemo1_pybullet.", suffix=".urdf")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(rewritten)
    return out


def _joint_name_to_index(body_id: int) -> dict[str, int]:
    import pybullet as p

    out: dict[str, int] = {}
    for i in range(p.getNumJoints(body_id)):
        name = p.getJointInfo(body_id, i)[1].decode("utf-8")
        out[name] = int(i)
    return out


def _random_in_limits(rng: np.random.Generator, lo: float | None, hi: float | None, fallback: tuple[float, float]) -> float:
    if lo is None or hi is None or float(lo) > float(hi):
        lo, hi = fallback
    return float(rng.uniform(float(lo), float(hi)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare rl_deploy2orin FK vs PyBullet link positions (dev-only).")
    ap.add_argument("--urdf", type=str, default="")
    ap.add_argument("--ee", type=str, default="ee_tool")
    ap.add_argument("--base", type=str, default="base_link")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    urdf_path = (args.urdf or "").strip() or default_recomo_urdf_path()
    if not urdf_path:
        # Dev convenience fallback (not required for Orin deployment).
        fallback = Path("/home/converge/data/yanbo/gikWBC9DOF/models/recomoDemo1/recomoDemo1.urdf")
        if fallback.is_file():
            urdf_path = str(fallback)
        else:
            raise SystemExit("Set --urdf or export GIK_WBC9DOF_ROOT so default recomo URDF can be found.")

    fk = URDFKinematics.from_file(urdf_path)

    import pybullet as p

    cid = p.connect(p.DIRECT)
    tmp_urdf = ""
    try:
        tmp_urdf = _rewrite_recomo_urdf_for_pybullet(urdf_path)
        body = p.loadURDF(tmp_urdf, useFixedBase=True)
        name_to_idx = _joint_name_to_index(body)

        def _link_index(link_name: str) -> int:
            for i in range(p.getNumJoints(body)):
                info = p.getJointInfo(body, i)
                child = info[12].decode("utf-8")
                if child == link_name:
                    return int(i)
            raise KeyError(f"Link not found in PyBullet: {link_name}")

        ee_idx = _link_index(args.ee)
        base_idx = _link_index(args.base)

        rng = np.random.default_rng(int(args.seed))
        errs = []
        for _ in range(int(args.n)):
            # Sample a small workspace around origin (meters/radians).
            q = {}
            q["base_joint_vx"] = _random_in_limits(rng, *fk.joint_limit("base_joint_vx"), fallback=(-1.0, 1.0))
            q["base_joint_vy"] = _random_in_limits(rng, *fk.joint_limit("base_joint_vy"), fallback=(-1.0, 1.0))
            q["base_joint_wz"] = float(rng.uniform(-math.pi, math.pi))
            q["joint6_arm_yaw"] = _random_in_limits(rng, *fk.joint_limit("joint6_arm_yaw"), fallback=(-1.0, 1.0))
            q["joint5_arm_pitch"] = _random_in_limits(rng, *fk.joint_limit("joint5_arm_pitch"), fallback=(-1.0, 1.0))
            q["joint3_gimbal_yaw"] = 0.0
            q["joint2_gimbal_pitch"] = 0.0
            q["joint1_gimbal_roll"] = 0.0

            for jn, qv in q.items():
                if jn not in name_to_idx:
                    continue
                p.resetJointState(body, name_to_idx[jn], targetValue=float(qv), targetVelocity=0.0)

            pb_base = np.asarray(p.getLinkState(body, base_idx, computeForwardKinematics=True)[0], dtype=np.float64)
            pb_ee = np.asarray(p.getLinkState(body, ee_idx, computeForwardKinematics=True)[0], dtype=np.float64)
            fk_base = fk.link_com_position(args.base, q).astype(np.float64)
            fk_ee = fk.link_com_position(args.ee, q).astype(np.float64)

            errs.append(np.linalg.norm(pb_base - fk_base))
            errs.append(np.linalg.norm(pb_ee - fk_ee))

        errs = np.asarray(errs, dtype=np.float64)
        print("=" * 60)
        print("FK PARITY (PyBullet vs rl_deploy2orin)")
        print("=" * 60)
        print(f"URDF: {urdf_path}")
        print(f"Links: base={args.base}, ee={args.ee}")
        print(f"Samples: {args.n}, seed={args.seed}")
        print(f"Error norm (m): mean={errs.mean():.6g}, p95={np.percentile(errs,95):.6g}, max={errs.max():.6g}")
    finally:
        if tmp_urdf and tmp_urdf != urdf_path:
            try:
                os.unlink(tmp_urdf)
            except Exception:
                pass
        try:
            p.disconnect(cid)
        except Exception:
            pass


if __name__ == "__main__":
    main()
