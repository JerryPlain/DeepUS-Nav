"""A Franka Research 3 for the renders: its MJCF kinematics, its visual meshes, and an IK.

Display only. The navigation simulator moves the probe directly; nothing in the experiments
depends on this file. The renders pose an FR3 so that its probe sits exactly at each logged
probe pose, which is how the real robot carries it.

The model is MuJoCo Menagerie's ``franka_fr3`` (Apache-2.0), read from a checkout:

    git clone --depth 1 --filter=blob:none --sparse \\
        https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie
    git -C third_party/mujoco_menagerie sparse-checkout set franka_fr3

Units are millimetres throughout, to match the patients.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie" / "franka_fr3"
#: a natural working posture (the model's home keyframe), used to warm-start and as the
#: null-space preference of the IK
HOME = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
FLANGE_MM = 107.0                       # link 7 -> flange, along +z


def _quat_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


@dataclass
class Link:
    name: str
    T_parent: np.ndarray                         # parent body -> this body, at q = 0
    joint: tuple[float, float] | None            # (lower, upper) of the z-axis revolute joint
    visuals: list[tuple[str, tuple]] = field(default_factory=list)   # (mesh file, rgba)


class FR3:
    """``fk(q)`` -> the 4 x 4 pose of every link; ``ik(T_tool, q0)`` -> joint angles."""

    def __init__(self, model_dir: Path = DEFAULT_DIR, tool: np.ndarray | None = None):
        model_dir = Path(model_dir)
        xml = model_dir / "fr3.xml"
        if not xml.exists():
            raise FileNotFoundError(f"{xml} not found: clone MuJoCo Menagerie's franka_fr3 (see {__file__})")
        root = ET.parse(xml).getroot()
        meshdir = model_dir / root.find("compiler").get("meshdir", "")
        self.mesh_files = {m.get("name") or Path(m.get("file")).stem: meshdir / m.get("file")
                           for m in root.iter("mesh")}
        materials = {m.get("name"): tuple(float(v) for v in m.get("rgba").split())
                     for m in root.iter("material")}
        self.links: list[Link] = []

        def walk(body):
            T = np.eye(4)
            if body.get("pos"):
                T[:3, 3] = 1000.0 * np.array([float(v) for v in body.get("pos").split()])
            if body.get("quat"):
                T[:3, :3] = _quat_mat([float(v) for v in body.get("quat").split()])
            j = body.find("joint")
            rng = tuple(float(v) for v in j.get("range").split()) if j is not None else None
            link = Link(body.get("name"), T, rng)
            for g in body.findall("geom"):
                if g.get("class") == "visual" and g.get("mesh") and g.get("material"):
                    link.visuals.append((g.get("mesh"), materials[g.get("material")]))
            self.links.append(link)
            for child in body.findall("body"):
                walk(child)

        for body in root.find("worldbody").findall("body"):
            walk(body)
        self.joints = [i for i, ln in enumerate(self.links) if ln.joint is not None]
        lim = np.array([self.links[i].joint for i in self.joints])
        self.lo, self.hi = lim[:, 0], lim[:, 1]
        #: link 7 -> the tool frame (the probe face); by default the flange
        self.tool = np.eye(4) if tool is None else np.asarray(tool, float)
        if tool is None:
            self.tool[2, 3] = FLANGE_MM

    # ------------------------------------------------------------------ kinematics
    def fk(self, q: np.ndarray, base: np.ndarray | None = None) -> list[np.ndarray]:
        """World pose of every link (mm), then the tool frame last."""
        T = np.eye(4) if base is None else np.asarray(base, float)
        out, k = [], 0
        for ln in self.links:
            T = T @ ln.T_parent
            if ln.joint is not None:
                T = T @ _rz(q[k])
                k += 1
            out.append(T)
        out.append(T @ self.tool)
        return out

    def tool_pose(self, q: np.ndarray, base: np.ndarray | None = None) -> np.ndarray:
        return self.fk(q, base)[-1]

    def ik(self, target: np.ndarray, q0: np.ndarray, base: np.ndarray | None = None,
           iters: int = 200, w_rot: float = 150.0, damping: float = 2.0,
           q_pref: np.ndarray | None = None) -> tuple[np.ndarray, float, float]:
        """Damped least squares on the tool pose, joints kept in range, the redundancy pulled
        towards ``q_pref`` (default: ``HOME``). Returns (q, position error mm, angle error deg)."""
        q = np.clip(np.asarray(q0, float).copy(), self.lo + 1e-3, self.hi - 1e-3)
        q_pref = HOME if q_pref is None else q_pref
        target = np.asarray(target, float)

        def err(q):
            T = self.tool_pose(q, base)
            dp = target[:3, 3] - T[:3, 3]
            R = target[:3, :3] @ T[:3, :3].T
            ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
            if ang < 1e-9:
                dr = np.zeros(3)
            else:
                dr = ang / (2 * np.sin(ang)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
            return np.concatenate([dp, w_rot * dr]), np.linalg.norm(dp), np.degrees(ang)

        e, pe, ae = err(q)
        for _ in range(iters):
            if pe < 0.05 and ae < 0.05:
                break
            J = np.empty((6, 7))
            for i in range(7):
                dq = np.zeros(7)
                dq[i] = 1e-5
                J[:, i] = (err(q - dq)[0] - e) / 1e-5      # d(target - pose)/dq = -J
            JJt = J @ J.T + damping ** 2 * np.eye(6)
            step = J.T @ np.linalg.solve(JJt, e)
            N = np.eye(7) - np.linalg.pinv(J) @ J
            step += 0.1 * N @ (q_pref - q)
            q = np.clip(q + np.clip(step, -0.2, 0.2), self.lo + 1e-3, self.hi - 1e-3)
            e, pe, ae = err(q)
        return q, float(pe), float(ae)
