from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional
import xml.etree.ElementTree as ET

import numpy as np


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr = float(np.cos(roll))
    sr = float(np.sin(roll))
    cp = float(np.cos(pitch))
    sp = float(np.sin(pitch))
    cy = float(np.cos(yaw))
    sy = float(np.sin(yaw))

    # Rz(yaw) * Ry(pitch) * Rx(roll)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _xyz_rpy_to_T(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rpy_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    T[:3, 3] = xyz.astype(np.float64)
    return T


def _axis_angle_to_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(axis))
    if n < 1e-12:
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        axis = axis / n

    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class JointSpec:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_T: np.ndarray
    axis: np.ndarray
    limit_lower: Optional[float]
    limit_upper: Optional[float]

    def clamp(self, q: float) -> float:
        if self.joint_type == "continuous":
            return float(q)
        if self.limit_lower is None or self.limit_upper is None:
            return float(q)
        lo = float(self.limit_lower)
        hi = float(self.limit_upper)
        if lo > hi:
            return float(q)
        return float(np.clip(float(q), lo, hi))


class URDFKinematics:
    """Minimal URDF forward kinematics (no meshes, no dynamics).

    Computes link poses in the URDF root link frame given joint values.
    Intended for realtime-ish inference on Orin (small joint chains).
    """

    def __init__(
        self,
        *,
        urdf_path: str,
        root_link: str,
        joints: Dict[str, JointSpec],
        link_inertial_T: Dict[str, np.ndarray],
        topo_joints: Iterable[str],
    ):
        self.urdf_path = str(urdf_path)
        self.root_link = str(root_link)
        self.joints = dict(joints)
        self.link_inertial_T = dict(link_inertial_T)
        self.topo_joints = list(topo_joints)

    @staticmethod
    def _parse_xyz(attr: Optional[str]) -> np.ndarray:
        if not attr:
            return np.zeros(3, dtype=np.float64)
        vals = [float(x) for x in attr.split()]
        if len(vals) != 3:
            raise ValueError(f"Expected xyz with 3 floats, got: {attr!r}")
        return np.asarray(vals, dtype=np.float64)

    @staticmethod
    def _parse_rpy(attr: Optional[str]) -> np.ndarray:
        if not attr:
            return np.zeros(3, dtype=np.float64)
        vals = [float(x) for x in attr.split()]
        if len(vals) != 3:
            raise ValueError(f"Expected rpy with 3 floats, got: {attr!r}")
        return np.asarray(vals, dtype=np.float64)

    @classmethod
    def from_file(cls, urdf_path: str) -> "URDFKinematics":
        urdf_path = str(urdf_path)
        root = ET.parse(urdf_path).getroot()
        if root.tag != "robot":
            raise ValueError(f"Not a URDF robot file: {urdf_path}")

        link_names: set[str] = set()
        link_inertial_T: Dict[str, np.ndarray] = {}
        for link_elem in root.findall("link"):
            ln = link_elem.get("name")
            if not ln:
                continue
            link_names.add(ln)

            inertial_elem = link_elem.find("inertial")
            origin_elem = inertial_elem.find("origin") if inertial_elem is not None else None
            xyz = cls._parse_xyz(origin_elem.get("xyz") if origin_elem is not None else None)
            rpy = cls._parse_rpy(origin_elem.get("rpy") if origin_elem is not None else None)
            link_inertial_T[ln] = _xyz_rpy_to_T(xyz, rpy)

        joints: Dict[str, JointSpec] = {}
        child_links = set()
        children_by_parent: Dict[str, list[str]] = {}

        for j in root.findall("joint"):
            name = j.get("name")
            jtype = j.get("type", "fixed")
            if not name:
                continue

            parent_elem = j.find("parent")
            child_elem = j.find("child")
            if parent_elem is None or child_elem is None:
                continue
            parent = parent_elem.get("link")
            child = child_elem.get("link")
            if not parent or not child:
                continue

            origin_elem = j.find("origin")
            xyz = cls._parse_xyz(origin_elem.get("xyz") if origin_elem is not None else None)
            rpy = cls._parse_rpy(origin_elem.get("rpy") if origin_elem is not None else None)
            origin_T = _xyz_rpy_to_T(xyz, rpy)

            axis_elem = j.find("axis")
            axis = cls._parse_xyz(axis_elem.get("xyz") if axis_elem is not None else "1 0 0")

            limit_lower = None
            limit_upper = None
            limit_elem = j.find("limit")
            if limit_elem is not None:
                lo = limit_elem.get("lower")
                hi = limit_elem.get("upper")
                if lo is not None:
                    try:
                        limit_lower = float(lo)
                    except Exception:
                        limit_lower = None
                if hi is not None:
                    try:
                        limit_upper = float(hi)
                    except Exception:
                        limit_upper = None

            joints[name] = JointSpec(
                name=name,
                joint_type=jtype,
                parent=parent,
                child=child,
                origin_T=origin_T,
                axis=axis,
                limit_lower=limit_lower,
                limit_upper=limit_upper,
            )
            child_links.add(child)
            children_by_parent.setdefault(parent, []).append(name)

        roots = sorted([ln for ln in link_names if ln not in child_links])
        if not roots:
            raise ValueError("Could not determine URDF root link (no link outside child set)")
        if len(roots) > 1:
            # URDF can technically have multiple roots, but our robot models shouldn't.
            raise ValueError(f"Multiple URDF root links found: {roots}")
        root_link = roots[0]

        topo_joints: list[str] = []
        stack = [root_link]
        while stack:
            parent = stack.pop()
            for jn in children_by_parent.get(parent, []):
                topo_joints.append(jn)
                stack.append(joints[jn].child)

        return cls(
            urdf_path=urdf_path,
            root_link=root_link,
            joints=joints,
            link_inertial_T=link_inertial_T,
            topo_joints=topo_joints,
        )

    def joint_limit(self, joint_name: str) -> tuple[Optional[float], Optional[float]]:
        js = self.joints.get(joint_name)
        if js is None:
            raise KeyError(f"Unknown joint: {joint_name}")
        return js.limit_lower, js.limit_upper

    def forward_kinematics(self, q: Mapping[str, float]) -> Dict[str, np.ndarray]:
        """Return link_name -> 4x4 pose in URDF root frame."""
        T_by_link: Dict[str, np.ndarray] = {self.root_link: np.eye(4, dtype=np.float64)}

        for jn in self.topo_joints:
            js = self.joints[jn]
            parent_T = T_by_link[js.parent]

            qv = float(q.get(jn, 0.0))
            qv = js.clamp(qv)

            if js.joint_type in {"fixed"}:
                motion_T = np.eye(4, dtype=np.float64)
            elif js.joint_type in {"revolute", "continuous"}:
                R = _axis_angle_to_rot(js.axis, qv)
                motion_T = np.eye(4, dtype=np.float64)
                motion_T[:3, :3] = R
            elif js.joint_type in {"prismatic"}:
                axis = np.asarray(js.axis, dtype=np.float64).reshape(3)
                n = float(np.linalg.norm(axis))
                if n < 1e-12:
                    axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                else:
                    axis = axis / n
                motion_T = np.eye(4, dtype=np.float64)
                motion_T[:3, 3] = axis * qv
            else:
                raise ValueError(f"Unsupported joint type: {js.joint_type} ({js.name})")

            child_T = parent_T @ js.origin_T @ motion_T
            T_by_link[js.child] = child_T

        return T_by_link

    def link_pose(self, link_name: str, q: Mapping[str, float]) -> np.ndarray:
        poses = self.forward_kinematics(q)
        if link_name not in poses:
            raise KeyError(f"Link not found: {link_name}. URDF={self.urdf_path}")
        return poses[link_name]

    def link_position(self, link_name: str, q: Mapping[str, float]) -> np.ndarray:
        T = self.link_pose(link_name, q)
        return T[:3, 3].astype(np.float32)

    def link_com_pose(self, link_name: str, q: Mapping[str, float]) -> np.ndarray:
        """Pose of the link inertial frame (COM) in URDF root frame."""
        T_link = self.link_pose(link_name, q)
        T_inertial = self.link_inertial_T.get(link_name, np.eye(4, dtype=np.float64))
        return (T_link @ T_inertial).astype(np.float64)

    def link_com_position(self, link_name: str, q: Mapping[str, float]) -> np.ndarray:
        T = self.link_com_pose(link_name, q)
        return T[:3, 3].astype(np.float32)


def default_recomo_urdf_path() -> str:
    """Default URDF path, expected to match gikWBC9DOF layout."""
    root = os.environ.get("GIK_WBC9DOF_ROOT", "/home/converge/data/yanbo/gikWBC9DOF")
    return str(Path(root) / "models" / "recomoDemo1" / "recomoDemo1.urdf")
