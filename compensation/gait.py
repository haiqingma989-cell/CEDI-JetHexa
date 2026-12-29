"""JetHexa foot-space gait and URDF-derived inverse kinematics.

This module only returns joint position references. Motor effort limits and a
failed leg's zero motor strength belong to the physics backend. Coordinates are
metres/radians in ``base_link``: +x forward, +y left, +z up.
"""
from __future__ import annotations

from pathlib import Path
import math
import xml.etree.ElementTree as ET

import numpy as np


LEGS = ("LF", "LM", "LR", "RF", "RM", "RR")
JOINT_NAMES = tuple(f"{part}_{leg}_joint" for leg in LEGS
                    for part in ("coxa", "femur", "tibla"))
_XACRO = "{http://www.ros.org/wiki/xacro}"


def _xyz(value: str | None) -> np.ndarray:
    return np.fromstring(value or "0 0 0", sep=" ")


def _rpy(rpy: np.ndarray) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def _origin(element: ET.Element | None) -> np.ndarray:
    result = np.eye(4)
    if element is not None:
        result[:3, :3] = _rpy(_xyz(element.get("rpy")))
        result[:3, 3] = _xyz(element.get("xyz"))
    return result


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Homogeneous Rodrigues rotation, matching URDF's joint-local axis."""
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    result = np.eye(4)
    result[:3, :3] += math.sin(angle)*skew + (1.-math.cos(angle))*(skew @ skew)
    return result


class LegKinematics:
    def __init__(self, origins, axes, lower, upper, endpoint=None):

        self.origins = np.asarray(origins)
        self.axes = np.asarray(axes, dtype=float)
        self.axes /= np.linalg.norm(self.axes, axis=1)[:, None]
        self.lower, self.upper = np.asarray(lower), np.asarray(upper)
        self.endpoint = np.append(np.zeros(3) if endpoint is None else endpoint, 1.)
        self.hip = self.origins[0][:3, 3].copy()

    def forward(self, q, jacobian=False):
        transform = self.origins[0].copy()
        axes, centers = [], []
        for index in range(3):
            transform = transform @ self.origins[index+1]
            if jacobian:
                centers.append(transform[:3, 3].copy())
                axes.append(transform[:3, :3] @ self.axes[index])
            transform = transform @ _rotation(self.axes[index], float(q[index]))
        foot = (transform @ self.origins[4] @ self.endpoint)[:3]
        if jacobian:
            return foot, np.cross(np.asarray(axes), foot-np.asarray(centers)).T
        return foot

    def link_points(self, q):
        """Actual chain points in base_link for a joint-state replay skeleton."""
        transform = self.origins[0].copy()
        points = [transform[:3, 3].copy()]
        for index in range(3):
            transform = transform @ self.origins[index+1]


            if index > 0:
                points.append(transform[:3, 3].copy())
            transform = transform @ _rotation(self.axes[index], float(q[index]))
        points.append((transform @ self.origins[4] @ self.endpoint)[:3])
        return np.asarray(points)

    def inverse(self, target, seed=None, iterations=14):
        """Damped least-squares IK, preserving the seed's elbow branch."""
        q = np.clip(np.zeros(3) if seed is None else seed, self.lower, self.upper).copy()
        target = np.asarray(target)
        for _ in range(iterations):
            actual, jac = self.forward(q, jacobian=True)
            error = target-actual
            if error @ error < 1e-10:
                break
            step = jac.T @ np.linalg.solve(jac @ jac.T + 2e-7*np.eye(3), error)
            q = np.clip(q + np.clip(step, -.30, .30), self.lower+.005, self.upper-.005)
        return q


def load_kinematics(urdf_path: str | Path) -> dict[str, LegKinematics]:
    """Read expanded URDF, or the supplied JetHexa legs xacro without xacro."""
    path = Path(urdf_path)
    root = ET.parse(path).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    if "coxa_LF_joint" in joints:
        result = {}
        for leg in LEGS:
            chain = [joints[f"leg_center_{leg}_joint"],
                     *(joints[f"{part}_{leg}_joint"] for part in ("coxa", "femur", "tibla")),
                     joints[f"end_{leg}_joint"]]
            origins = [_origin(j.find("origin")) for j in chain]
            axes = [_xyz(j.find("axis").get("xyz")) for j in chain[1:4]]
            lower = [float(j.find("limit").get("lower")) for j in chain[1:4]]
            upper = [float(j.find("limit").get("upper")) for j in chain[1:4]]

            link = root.find(f"link[@name='end_{leg}']")
            collision = None if link is None else link.find("collision/origin")
            endpoint = np.zeros(3) if collision is None else _xyz(collision.get("xyz"))
            result[leg] = LegKinematics(origins, axes, lower, upper, endpoint)
        return result
    if path.name != "jethexa_legs.xacro":
        path = path.with_name("jethexa_legs.xacro")
        root = ET.parse(path).getroot()
    result = {}
    for invocation in root.iter(_XACRO+"jethexa_leg_segment"):
        leg = invocation.get("prefix")
        if leg not in LEGS:
            continue
        origins = [_origin(x) for x in invocation.findall("origin")]
        axes = [_xyz(x.get("xyz")) for x in invocation.findall("axis")][1:]
        lower = [float(invocation.get(f"lower_limit_{p}")) for p in ("coxa", "femur", "tibla")]
        upper = [float(invocation.get(f"upper_limit_{p}")) for p in ("coxa", "femur", "tibla")]
        endpoint = _xyz(invocation.get("end_collision_origin_xyz"))
        result[leg] = LegKinematics(origins, axes, lower, upper, endpoint)
    if set(result) != set(LEGS):
        raise ValueError(f"Missing leg kinematics in {urdf_path}: {set(LEGS)-set(result)}")
    return result


class TripodCommand:
    """Vendor 45 mm / 15 mm / 0.96 s open-loop tripod reference sampled at 50 Hz.

    The first stored row is the standing pose, then one full 48-command cycle.
    The table is generated by backend/export_vendor_tripod.py from the vendor
    VM SDK. It contains joint commands before physical servo quantization.
    No heading feedback or body pose forces are applied.
    """
    joint_names = JOINT_NAMES
    period = .96
    dt = .02

    def __init__(self, urdf_path, calibration=None):
        if calibration:
            raise ValueError("The uncalibrated vendor tripod accepts no parameter overrides")
        legs = load_kinematics(urdf_path)
        self.lower = np.concatenate([legs[leg].lower for leg in LEGS])
        self.upper = np.concatenate([legs[leg].upper for leg in LEGS])
        path = Path(__file__).with_name("backend") / "vendor_tripod_rad.csv"
        with path.open(encoding="utf-8") as src:
            if tuple(src.readline().strip().split(",")) != JOINT_NAMES:
                raise ValueError("Invalid tripod table joint order")
            table = np.loadtxt(src, delimiter=",")
        if (table.shape != (49,18) or not np.isfinite(table).all()
                or np.any(table < self.lower) or np.any(table > self.upper)):
            raise ValueError("Invalid vendor tripod command table for this URDF")
        self._neutral = table[0]
        self._cycle = table[1:]

    @property
    def neutral_targets(self):
        return self._neutral.copy()

    def targets(self, t, fault_leg=None, retained=.8, residual=None):
        """Command held for each 20 ms tick. Residuals are 18 joint radians.

        Apply a leg fault after the residual and about that leg's standing
        angles. The physics client must keep all six motor strengths at one.
        """
        if not math.isfinite(t) or t < 0:
            raise ValueError("Time must be a finite nonnegative walk time")
        if not math.isfinite(retained) or not 0 <= retained <= 1:
            raise ValueError("Retained excursion must be in [0, 1]")
        tick = math.floor(t / self.dt + 1e-8) % len(self._cycle)
        q = self._cycle[tick].copy()
        if residual is not None:
            delta = np.asarray(residual, dtype=float)
            if delta.shape != (18,) or not np.isfinite(delta).all():
                raise ValueError("Residual must contain 18 finite joint angles")
            q = np.clip(q + delta, self.lower, self.upper)
        if fault_leg is not None:
            index = LEGS.index(fault_leg) * 3
            s = slice(index,index+3)
            q[s] = self._neutral[s] + retained*(q[s]-self._neutral[s])
        return q
