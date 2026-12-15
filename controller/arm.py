"""Kinematics of the nominal Franka DROID. Only the robot XML is loaded."""

import os
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

# Relative to fr3_link0 and gripper/base, respectively. Quaternion order is wxyz.
LENSES = {
    "side": ((0.1, 0.57, 0.66), (-0.3633, -0.1241, 0.4263, 0.8191), 71.0),
    "wrist": ((0.031, 0.074, 0.022), (-0.0056340336, -0.0009662819, 0.98559308, 0.16903712), 56.74),
}
UP = np.array([0.0, 0.0, 1.0])
HOME = np.array([0.0, -0.7853, 0.0, -2.35619, 0.0, 1.57079, 0.0])
ID = np.eye(3)
ZERO = np.zeros(3)


def unit(v):
    return v / max(np.linalg.norm(v), 1e-8)


def forward(az=0.0, pitch=0.0):
    return np.array([np.cos(az) * np.cos(pitch), np.sin(az) * np.cos(pitch), np.sin(pitch)])


def face(direction, across=None):
    z = unit(direction)
    if across is None:
        across = np.cross(z, UP) if abs(z[2]) < 0.99 else -ID[1]
    y = unit(np.cross(z, across))
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


@lru_cache(maxsize=4)
def rays(lens, h, w):
    _, _, fov = LENSES[lens]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    f = h / (2 * np.tan(np.deg2rad(fov * 0.5)))
    return np.stack(
        [(xx + 0.5 - w * 0.5) / f, (h * 0.5 - yy - 0.5) / f, -np.ones_like(yy)], axis=-1
    )


def camera(lens, tool=None):
    shift, quat, _ = LENSES[lens]
    p, r = (ZERO, ID) if lens == "side" else tool
    return p + r @ np.array(shift), r @ Rotation.from_quat(quat, scalar_first=True).as_matrix()


def cloud(obs, lens, tool, stride=1):
    z = obs[lens + "_z"]
    p, r = camera(lens, tool)
    vectors = rays(lens, *z.shape)[::stride, ::stride] @ r.T.astype(np.float32)
    return vectors * z[::stride, ::stride, None] + p.astype(np.float32)


class Arm:
    def __init__(self, path):
        self.model = mj.MjModel.from_xml_path(str(path))
        self.data = mj.MjData(self.model)
        m = self.model
        self.id = m.body("gripper/base").id
        self.lo, self.hi = m.jnt_range[:7].T.copy()
        self.J = np.zeros((6, m.nv))

    def pose(self, q):
        d = self.data
        d.qpos[:7] = q
        mj.mj_kinematics(self.model, d)
        return d.xpos[self.id].copy(), d.xmat[self.id].reshape(3, 3).copy()

    def tip(self, q, length=0.173):
        p, r = self.pose(q)
        return p + length * r[:, 2], r

    def solve(self, q, goal, axes, length=0.173, weight=0.18, iters=64, damp=0.022):
        """Position of a contact point, optional orientation with a soft weight."""
        q = q.copy()
        best = (float("inf"), q)
        w = np.broadcast_to(weight, 3)
        lo, hi = self.lo + 0.024, self.hi - 0.024
        jw = self.J[3:, :7]
        jp = self.J[:3, :7]
        other = axes.T * w[:, None]
        for _ in range(iters):
            point, rot = self.tip(q, length)
            dr = Rotation.from_matrix(axes @ rot.T).as_rotvec()
            b = np.r_[goal - point, other @ dr]
            loss = b @ b
            if loss < best[0]:
                best = loss, q
                if loss < 1e-8:
                    break
            mj.mj_comPos(self.model, self.data)
            mj.mj_jac(self.model, self.data, self.J[:3], self.J[3:], point, self.id)
            jac = np.vstack((jp, other @ jw))
            wt = damp * damp
            rest = np.clip(0.06 * (HOME - q), -0.1, 0.1)
            g = jac.T @ b + wt * rest
            mat = jac.T @ jac + wt * np.eye(7)
            dq = np.linalg.solve(mat, g)
            fixed = ((q < lo + 0.001) & (dq < 0)) | ((q > hi - 0.001) & (dq > 0))
            if fixed.any():
                mat[fixed, :] = np.eye(7)[fixed]
                g[fixed] = 0
                dq = np.linalg.solve(mat, g)
            qnew = np.clip(q + dq * min(1.0, 0.23 / max(np.abs(dq).max(), 1e-9)), lo, hi)
            if np.linalg.norm(qnew - q) < 1e-6:
                break
            q = qnew
        return best[1]


@lru_cache(maxsize=1)
def robot():
    if "MLSPACES_ASSETS_DIR" in os.environ:
        root = Path(os.environ["MLSPACES_ASSETS_DIR"])
    else:
        from molmo_spaces.molmo_spaces_constants import ASSETS_DIR as root
    return Arm(root / "robots/franka_droid/model.xml")
