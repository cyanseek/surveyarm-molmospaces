"""Extract vertical patches and their local depth contrast in the robot frame."""

from dataclasses import dataclass

import cv2
import numpy as np
from arm import UP, camera, cloud, robot, unit

cv2.setNumThreads(1)
STEP = 0.006
WORLD = 0.95
N = int(np.ceil(2 * WORLD / STEP)) + 4
Z = int(np.ceil(0.96 / STEP)) + 4


def observe(obs, stride=3):
    arm = robot()
    tool = arm.pose(obs["angles"])
    ret = []
    for lens in ("side", "wrist"):
        origin, _ = camera(lens, tool)
        xyz = cloud(obs, lens, tool, stride)
        dx = xyz[1:-1, 2:] - xyz[1:-1, :-2]
        dy = xyz[2:, 1:-1] - xyz[:-2, 1:-1]
        xyz = xyz[1:-1, 1:-1].reshape(-1, 3)
        norm = np.cross(dx, dy).reshape(-1, 3)
        valid = (
            (xyz[:, 0] > 0.115)
            & (np.abs(xyz[:, 1]) < 0.81)
            & (xyz[:, 0] < 0.99)
            & (xyz[:, 2] > 0.025)
            & (xyz[:, 2] < 0.91)
        )
        # Exclude the arm and hand using only the measured robot angles.
        hp = (xyz - tool[0]) @ tool[1]
        hand = (
            (np.abs(hp[:, 0]) < 0.09)
            & (np.abs(hp[:, 1]) < 0.082)
            & (hp[:, 2] > -0.105)
            & (hp[:, 2] < 0.184)
        )
        valid &= ~hand
        xyz = xyz[valid]
        norm = norm[valid]
        n = np.linalg.norm(norm, axis=1)
        norm /= np.maximum(n[:, None], 1e-10)
        away = (norm * (xyz - origin)).sum(1) < 0
        norm[away] *= -1.0
        ret.append((xyz, norm))
    return tuple(np.concatenate(v) for v in zip(*ret))


@dataclass
class Patch:
    normal: np.ndarray
    tangent: np.ndarray
    point: np.ndarray
    width: float
    height: float
    pixels: int
    fill: float
    back: int
    knob: int
    depth: float
    score: float = 0.0

    def short(self):
        return np.round(np.r_[self.point, self.normal[:2], self.width, self.height, self.score], 3)

    def aim(self):
        t = self.tangent
        v = max(0.0, self.width * 0.5 - 0.055)
        bias = np.clip(-0.68 * (self.point[1] * t[1] + (self.point[0] - 0.48) * t[0]), -v, v)
        return self.point + bias * t


def planes(points, normals, fringe=False):
    # Horizontal Hough transform for the azimuth and signed radius of the
    # supporting planes. Only stable, locally vertical neighborhoods vote.
    good = (abs(normals[:, 2]) < 0.055) & (normals[:, 0] > (-0.54 if fringe else 0.08))
    if fringe:
        # The side camera can see a projecting drawer from the free end
        # even if the base is on the occupied side of the infinite plane.
        good &= (normals[:, 0] <= 0.08) | ((normals * points).sum(1) < -0.278)
    pts = points[good]
    dirs = normals[good].copy()
    if len(pts) < 30:
        return
    dirs[:, 2] = 0
    dirs /= np.maximum(1e-7, np.linalg.norm(dirs, axis=1)[:, None])
    az = np.arctan2(dirs[:, 1], dirs[:, 0])
    h = (dirs * pts).sum(1)
    offset = 1.6 + 48 / 64 if fringe else 1.6
    bins = np.rint((az + offset) * 64).astype(np.int32) * 512 + np.rint((h + 1.45) * 159).astype(
        np.int32
    )
    peak = np.bincount(bins)
    seen = []
    for idx in np.argsort(-peak)[:72]:
        if peak[idx] < 20:
            break
        angle = (idx // 512) / 64 - offset
        dist = (idx % 512) / 159 - 1.45
        if any(abs(angle - a) < 0.02 and abs(dist - d) < 0.009 for a, d in seen):
            continue
        group = (np.abs(az - angle) < 0.018) & (np.abs(h - dist) < 0.009)
        n = unit(np.median(dirs[group], axis=0))
        d = np.median(pts[group] @ n)
        angle = np.arctan2(n[1], n[0])
        if any(abs(angle - a) < 0.01 and abs(d - old) < 0.007 for a, old in seen):
            continue
        seen.append((float(angle), float(d)))
        # A side-mounted camera can see the front of an extended drawer
        # even when the robot origin lies behind its supporting plane.
        if d < (-0.57 if fringe else -0.30) or d > 0.86:
            continue
        area = (np.abs(pts @ n - d) < 0.005) & (np.abs(az - angle) < 0.063)
        if area.sum() < 42:
            continue
        yield n, d, pts[area]


def patches(points, normals, fringe=False):
    for n, d, pts in planes(points, normals, fringe):
        t = np.cross(UP, n)
        dist = pts @ t
        ii = np.rint((dist + WORLD) / STEP).astype(int) + 1
        jj = np.rint(pts[:, 2] / STEP).astype(int) + 1
        inside = (ii > 0) & (ii < N - 1)
        ii, jj = ii[inside], jj[inside]
        mask = np.zeros((Z, N), np.uint8)
        mask[jj, ii] = 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        tags = labels[jj, ii]
        pv = points @ n - d
        u = points @ t
        v = points[:, 2]
        parallel = np.abs(normals @ n) > 0.995
        for k in range(1, num):
            x, z, w, h, count = stats[k]
            width, height = w * STEP, h * STEP
            lateral = (x - 1 + 0.5 * (w - 1)) * STEP - WORLD
            center = (z - 1 + 0.5 * (h - 1)) * STEP
            point = t * lateral + n * d + UP * center
            pixels = int((tags == k).sum())
            if pixels < 28 or width < 0.078 or height < 0.035:
                continue
            if not (0.115 < point[0] < 0.86 and abs(point[1]) < 0.61 and 0.06 < center < 0.82):
                continue
            bbox = (np.abs(u - lateral) < width / 2) & (np.abs(v - center) < height / 2)
            behind = (np.abs(u - lateral) < width / 2 + 0.12) & (
                np.abs(v - center) < height / 2 + 0.16
            )
            back = (pv > 0.057) & (pv < 0.33) & parallel & behind & ~bbox
            knob = (pv < -0.008) & (pv > -0.067) & bbox
            hits = np.histogram(pv[back], range=(0.05, 0.35), bins=20)[0]
            i = hits.argmax()
            depth = 0.0575 + 0.015 * i
            yield Patch(
                n,
                t,
                point,
                width,
                height,
                pixels,
                count / (w * h),
                int(hits[i]),
                int(knob.sum()),
                depth,
            )


def rate(p, command):
    door = any(s in command for s in ("door", "fridge", "refrigerator", "cabinet", "safe"))
    w, h = p.width, p.height
    x, y, z = p.aim()
    score = 0.0
    score -= 2.6 * abs(x - 0.48) + 3.7 * abs(y) + 3.3 * abs(z - 0.405)
    score += 0.8 * p.normal[0] + 0.75 * p.fill + 0.22 * min(1, p.pixels / 500)
    score += 1.4 * min(1.0, p.back / 85) + 0.58 * min(1.0, p.knob / 33)
    score -= 4 * max(0.0, 0.23 - w) + 11 * max(0.0, 0.135 - h)
    if not door:
        score -= min(3.0, 8.0 * max(0.0, h - 0.27))
        score += 0.24 * min(1.0, w / 0.35)
    else:
        score -= min(1.0, 5 * max(0.0, 0.3 - h))
    return float(score)


def curved(flat):
    """Geometric completion for bow-front drawers.

    The center of a curved face need not be planar. Two short tangent
    segments of similar height can define a more useful point of contact.
    """
    for i, left in enumerate(flat):
        if not (0.043 < left.height < 0.21 and left.width < 0.205):
            continue
        for right in flat[i + 1 :]:
            if abs(left.height - right.height) > 0.036 or right.width > 0.205:
                continue
            span = right.point - left.point
            angle = left.normal @ right.normal
            if abs(span[2]) > 0.022 or not (0.76 < angle < 0.996):
                continue
            n = unit(right.normal + left.normal)
            t = np.cross(UP, n)
            w = abs(span @ t)
            curve = span @ (left.normal - right.normal)
            if abs(span @ n) > 0.026 or curve < 0.023 or not (0.13 < w < 0.51):
                continue
            # Convex arc sagitta is approximately chord * angle / 8.
            point = 0.5 * (right.point + left.point) - n * min(0.037, curve / 8)
            yield Patch(
                n,
                t,
                point,
                w + (left.width + right.width) * 0.5,
                (left.height + right.height) * 0.5,
                left.pixels + right.pixels,
                (left.fill + right.fill) * 0.5,
                left.back + right.back,
                left.knob + right.knob,
                (left.depth + right.depth) * 0.5,
            )


def alternatives(candidates):
    """Prefer a different face when an approach was obstructed."""
    result = []
    other = []
    for p in candidates:
        if any(
            abs((p.point - q.point) @ q.normal) < 0.052
            and abs(p.point[2] - q.point[2]) < 0.093
            and p.normal @ q.normal > 0.92
            for q in result
        ):
            other.append(p)
        else:
            result.append(p)
    return result + other


def hinge_evidence(panel, patches):
    """One edge meets a less tilted plane, the other protrudes."""
    if panel.width < 0.12 or panel.height < 0.16:
        return 0.0
    strength = 0.0
    for back in patches:
        if back.width < 0.17 or back.height < 0.14:
            continue
        cosine = back.normal @ panel.normal
        if not 0.30 < cosine < 0.935:
            continue
        relative = panel.point - back.point
        if abs(relative[2]) > 0.5 * (back.height + panel.height) + 0.08:
            continue
        angle = panel.tangent @ back.normal
        half = 0.5 * panel.width * np.sign(angle)
        reach = half * angle
        if reach < 0.057:
            continue
        attached = relative + half * panel.tangent
        residual = abs(attached @ back.normal)
        if residual > 0.071 or abs(attached @ back.tangent) > back.width / 2 + 0.36:
            continue
        strength = max(strength, min(1.0, back.pixels / 120.0) * max(0.0, 1.0 - residual / 0.082))
    return strength


def predict(views, command):
    pts, ns = (np.concatenate(part) for part in zip(*views))
    candidates = list(patches(pts, ns))
    for p in candidates:
        p.score = rate(p, command)
        if any(n in command for n in ("door", "cabinet", "safe", "fridge", "refrigerator")):
            p.score += 1.62 * hinge_evidence(p, candidates)
    for arc in curved(list(candidates)):
        arc.score = rate(arc, command) + 0.24
        candidates.append(arc)
    return alternatives(sorted(candidates, key=lambda p: -p.score))


def oblique(views, command):
    """Allow a side view to override the frontal prior for projecting drawers."""
    pts, ns = (np.concatenate(part) for part in zip(*views))
    options = []
    for p in patches(pts, ns, fringe=True):
        if not (0.19 < p.width and 0.081 < p.height < 0.43 and p.pixels > 110 and p.fill > 0.31):
            continue
        # Disambiguate side walls using both a handle and the parallel
        # faces of the neighboring drawers. Favor a coherent return plane.
        if p.knob <= 38 or p.back <= 250 or p.depth < 0.068:
            continue
        p.score = rate(p, command) + min(1.6, 0.45 * np.log1p(p.back / 85.0))
        if p.score > 0:
            options.append(p)
    return max(options, key=lambda p: p.score, default=None)


def lateral_door(views):
    """A large door can extend to the side of, or behind, the shoulder."""
    pts, ns = (np.concatenate(part) for part in zip(*views))
    options = []
    for p in patches(pts, ns, fringe=True):
        clearance = p.point @ p.normal
        if (
            abs(p.normal[0]) < 0.38
            and 0.09 < clearance < 0.43
            and p.height > 0.49
            and p.width > 0.13
            and p.fill > 0.35
            and p.pixels > 300
        ):
            p.score = 1.6 + p.fill + min(0.40, p.width)
            options.append(p)
    return max(options, key=lambda p: p.score, default=None)


def moving_edge(views):
    """Find the free vertical edge of a door that opens toward the arm.

    The inside of a wide door often has shallow trays and rails, visible
    from the side as several near-parallel plates. Look for the thin edge
    perpendicular to these plates before going around the free end.
    """
    pts, ns = (np.concatenate(part) for part in zip(*views))
    proposals = []
    for n, d, face in planes(pts, ns):
        if not (0.12 < n[0] < 0.66 and abs(n[1]) > 0.72 and 0.29 < d < 0.78):
            continue
        t = np.cross(n, UP) * np.sign(n[1])
        lo, hi = np.percentile(face @ t, [1, 99])
        a, b = np.percentile(face[:, 2], [2, 98])
        if hi - lo < 0.22 or b - a < 0.28:
            continue
        rel = pts @ t - lo
        away = pts @ n - d
        rim = (abs(rel) < 0.046) & (away > -0.03) & (away < 0.14) & (abs(ns @ t) > 0.93)
        if rim.sum() < 105 or np.ptp(pts[rim, 2]) < 0.25:
            continue
        far = np.percentile(away[rim], 96)
        edge = (
            t * (lo + np.median(rel[rim]))
            + n * (d + max(0.028, far))
            + UP * np.clip(0.5 * (a + b), 0.22, 0.45)
        )
        if not (0.27 < edge[0] < 0.69 and 0.25 < abs(edge[1]) < 0.70):
            continue
        if np.sign(n[1]) != np.sign(edge[1]):
            continue
        proposals.append(((b - a) * min(1.0, (hi - lo) / 0.4), edge, n, t))
    return max(proposals, key=lambda u: u[0], default=None)
