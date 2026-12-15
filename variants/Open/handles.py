"""Infer grasps for protrusions on visible vertical surfaces.

Coordinates use the robot base frame. Points are from calibrated depth
observations only. A normal points away from the viewer into the furniture.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from arm import UP, unit
from panels import planes

GRID = 0.003
WIDTH = 1.32
TRAVEL = np.array([1.0, 0.0, 0.0])


@dataclass
class Handle:
    wall: np.ndarray
    normal: np.ndarray
    reach: float
    half: np.ndarray
    backing: float
    area: int
    quality: float
    score: float = 0.0

    @property
    def vertical(self):
        return self.half[1] > self.half[0]

    @property
    def diameter(self):
        return 2.0 * min(self.half)

    @property
    def cross(self):
        return np.cross(UP, self.normal) if self.vertical else UP

    @property
    def bar(self):
        return UP if self.vertical else np.cross(UP, self.normal)

    @property
    def point(self):
        return self.wall - self.reach * self.normal

    def grasp(self, shift=0.0):
        length = max(0.0, max(self.half) - 0.023)
        bias = np.clip(
            -0.54 * (self.point - [0.5, 0.0, 0.405]) @ self.bar, -0.58 * length, 0.58 * length
        )
        return self.wall + np.clip(bias + shift, -length, length) * self.bar

    def vector(self):
        return np.round(
            np.r_[self.point, self.normal[:2], 2 * self.half, self.reach, self.backing, self.score],
            3,
        )


def bitmap(y, z):
    a = np.rint((y + WIDTH) / GRID).astype(np.int32)
    b = np.rint(z / GRID).astype(np.int32)
    return b, a


def backed(wall, u, v, half, vertical):
    # Require flat depth samples immediately outside the jaws on both sides.
    aperture = np.arange(0.012, 0.067, 0.006)
    u0, z0 = (np.arange(-0.032, 0.033, 0.004), aperture + min(half))
    along, perp = np.meshgrid(u0, z0)
    hits = []
    for sign in (-1.0, 1.0):
        y, z = (u + sign * perp, v + along) if vertical else (u + along, v + sign * perp)
        rr, cc = bitmap(y, z)
        valid = (rr >= 0) & (rr < wall.shape[0]) & (cc >= 0) & (cc < wall.shape[1])
        hits.append(float(wall[rr[valid], cc[valid]].sum()) / valid.size)
    return 0.5 * sum(hits) + 0.25 * min(hits)


def relief(points, n, d, support, cutoff=0.0065, fringe=False):
    axis = unit(np.cross(UP, n))
    pts_u = support @ axis
    wall = np.zeros((348, 888), dtype=np.uint8)
    iy, ix = bitmap(pts_u, support[:, 2])
    wall[iy, ix] = 1
    wall = cv2.dilate(wall, np.ones((4, 4), np.uint8))
    h = d - points @ n
    use = (h > cutoff) & (h < 0.074)
    p = points[use]
    if len(p) < 22:
        return
    uv = np.stack([p @ axis, p[:, 2]], axis=1)
    h = h[use]
    y, x = bitmap(*uv.T)
    occupied = np.zeros_like(wall)
    occupied[y, x] = 1
    thick = cv2.dilate(occupied, np.ones((3, 3), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(thick)
    ids = labels[y, x]
    for idx in range(1, num):
        _, _, w, z, vis = stats[idx]
        if vis < 16 or min(w, z) > 33 or max(w, z) > 285:
            continue
        mask = ids == idx
        if mask.sum() < 14:
            continue
        dist = h[mask]
        peak = float(np.percentile(dist, 97.5))
        if peak < 0.0072:
            continue
        loc = uv[mask]
        front = loc[dist > max(peak * 0.56, peak - 0.016)]
        if len(front) < 9:
            continue
        lo, hi = np.percentile(front, [1, 99], axis=0)
        half = 0.5 * (hi - lo)
        if min(half) < 0.0013 or max(half) < 0.005 or min(half) > 0.039:
            continue
        mid = 0.5 * (lo + hi)
        u, v = mid
        center = n * d + u * axis + v * UP
        if not (0.165 < center[0] < 0.90 and abs(center[1]) < 0.60 and 0.084 < v < 0.79):
            continue
        contact = backed(wall, u, v, half, half[1] > half[0])
        # An edge-on view of a tall rail partly hides the panel behind it.
        remote = fringe and half[1] > 0.048 and half[0] < 0.014 and peak > 0.014
        if contact < (0.22 if remote else 0.3):
            continue
        fit = float(np.mean(dist > peak * 0.64))
        yield Handle(center, n.copy(), peak, half, contact, len(front), fit)


def rank(handle, command):
    p = handle.grasp()
    normal = handle.normal
    x, y, z = p
    facing = normal @ unit(np.r_[p[:2], 0.0])
    reach = np.linalg.norm(p - [0.085, 0.0, 0.35])
    wide = max(handle.half)
    tall = handle.vertical
    slender = np.clip(wide / (min(handle.half) + 0.0001), 1.0, 8.0) / 8.0
    door = any(
        s in command for s in ["cupboard", "cabinet", "refrigerator", "fridge", "door", "safe"]
    )
    quality = handle.quality + 0.64 * min(1.0, np.log1p(handle.area) / 7.4)
    score = 0.4 * normal[0] + 0.8 * facing + 1.24 * handle.backing + quality
    score += 0.55 * slender + 0.48 * min(1.0, wide / 0.049)
    score -= 2.2 * abs(x - 0.54) + 3.25 * abs(y) + 3.45 * abs(z - 0.418)
    score -= 12.0 * max(0.0, reach - 0.60) + 2.8 * max(0.0, 0.55 - facing)
    score -= 5.0 * max(0.0, wide - 0.23)
    score += 0.5 * min(1.0, handle.reach / 0.03) - 0.30 * max(0.0, handle.reach / 0.04 - 1.0)
    if wide > 0.049:
        score += 0.58 if tall == door else -0.42
    if handle.diameter > 0.059:
        score -= 0.4
    if handle.reach < 0.013 and handle.backing < 0.83:
        score -= 0.45
    if "table" in command or "stand" in command:
        # A lip covering the whole width is often part of the frame. A
        # recessed drawer may only have two small, round pulls on its face.
        if (
            0.014 < handle.diameter <= 0.044
            and 2 * wide < 0.048
            and handle.diameter > 1.03 * wide
            and 0.0075 < handle.reach < 0.037
            and handle.backing >= 0.48
        ):
            score += 2.8
            if handle.diameter > 0.026 and handle.backing > 0.71:
                score += 1.35
    if "dresser" in command and tall and handle.diameter < 0.026 and handle.reach > 0.024:
        score += 1.65
    return float(score)


def oblique_candidates(points, directions, command):
    """Look for recessed panels parallel to the base-to-workspace axis."""
    for i, (n, d, support) in enumerate(planes(points, directions, True)):
        if i >= 13:
            break
        if n[0] > 0.08 or d < 0.065 or len(support) < 430:
            continue
        for cut in (0.014, 0.0065):
            for h in relief(points, n, d, support, cut, fringe=True):
                if h.reach < 0.015 or h.reach > 0.059 or h.diameter > 0.049:
                    continue
                if max(h.half) < 0.033:
                    continue
                if "cabinet" in command and not h.vertical:
                    continue
                h.score = rank(h, command) + 0.14
                yield h


def find(history, command):
    points, directions = (np.concatenate(k) for k in zip(*history))
    candidates = []
    for i, (n, d, support) in enumerate(planes(points, directions)):
        if i > 24:
            break
        if d < 0.096 or len(support) < 130:
            continue
        for handle in relief(points, n, d, support):
            handle.score = rank(handle, command.lower())
            candidates.append(handle)
        if len(support) < 920:
            continue
        # When a visible inset has a second plane just in front of it, a
        # thin vertical pull can connect to the trim in a single silhouette.
        # Separate raised regions and estimate the local backing of each one.
        delta = d - points @ n
        front = (delta > 0.005) & (delta < 0.013) & (directions @ n > 0.985)
        if np.count_nonzero(front) < 104:
            continue
        middle = np.median(delta[front])
        adjust = (abs(delta - middle) < 0.0036) & (directions @ n > 0.985)
        combined = np.concatenate([support, points[adjust]])
        for handle in relief(points, n, d - middle, combined):
            if handle.reach < 0.013 or max(handle.half) < 0.027:
                continue
            handle.score = rank(handle, command.lower()) - 0.18
            candidates.append(handle)
    if not candidates or max(h.score for h in candidates) < 3.19:
        candidates.extend(oblique_candidates(points, directions, command.lower()))
    kept = []
    for h in sorted(candidates, key=lambda k: -k.score):
        if not any(
            np.linalg.norm(g.point - h.point) < 0.025 and g.normal @ h.normal > 0.86 for g in kept
        ):
            kept.append(h)
    return kept
