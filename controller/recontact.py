"""Alternative contact paths for short drawers, receding surfaces and exposed sides."""

import numpy as np
from arm import UP, face, unit
from panels import patches, rate


def broadside(views, panels):
    """Infer a return face from a narrow side next to the fixed body."""
    p, n = (np.concatenate(v) for v in zip(*views))
    options = []
    for w in panels:
        if not (0.071 < w.width < 0.28 and 0.045 < w.height < 0.214 and w.normal[0] > 0.30):
            continue
        if not (0.194 < w.point[0] < 0.736 and abs(w.point[1]) < 0.475 and w.back < 222):
            continue
        delta = p - w.point
        u = delta @ w.tangent
        lateral = delta @ w.normal
        near = (abs(delta[:, 2]) < 0.248) & (lateral > -0.149) & (lateral < 0.082)
        parallel = near & (abs(n @ w.normal) > 0.965)

        def density(sign):
            interval = (u * sign > w.width * 0.5 + 0.016) & (u * sign < w.width * 0.5 + 0.259)
            return (near & interval).sum() + 0.4 * (parallel & interval).sum()

        left, right = density(-1), density(1)
        ratio = (max(left, right) + 140) / (min(left, right) + 140)
        if ratio < 2.85 or max(left, right) < 1400:
            continue
        inward = w.tangent * (1 if right > left else -1)
        edge = w.point - inward * (w.width * 0.5 + 0.023)
        score = np.log(ratio) * 0.66 + w.score * 0.45 - 0.5 * abs(edge[1])
        options.append((score, edge, inward, w.normal))
    return max(options, key=lambda r: r[0], default=None)


def low_sweep(arm, initial, w, steep=False):
    """A straighter wrist trajectory avoids the underside of a projecting top."""
    n = w.normal
    p = w.aim().copy()
    t = w.tangent
    desired = np.array([0.40, 0.00, p[2]])
    side_shift = (desired - p) @ t
    side_space = max(0.0, 0.5 * w.width - 0.049 - abs((p - w.point) @ t))
    p += np.clip(side_shift * 0.66, -side_space, side_space) * t
    p[2] -= min(0.018, 0.12 * w.height)
    q = initial.copy()
    goal = p - 0.093 * n
    path = []
    for j, dist in enumerate(np.linspace(0.0, 0.348, 22)):
        current = goal + n * dist
        if steep:
            direction = unit(n * 0.48 + np.array([0.18, 0.0, -1.0]))
        else:
            direction = unit(n * 0.68 + unit(np.r_[p[:2], 0.0]) * 0.55 - UP * 0.079)
        axes = face(direction)
        q = arm.solve(
            q,
            current,
            axes,
            weight=0.154 if not steep else 0.093,
            iters=65 if not j else 17,
            damp=0.019,
        )
        if path:
            q = np.clip(q, path[-1] - 0.123, path[-1] + 0.123)
        path.append(q)
    return p, np.array(path)


def around_side(arm, edge, inward, tangent, alt=False):
    """Clear the end of a drawer, then sweep across the outer corner."""
    height = edge[2]
    entry = edge - 0.090 * tangent - 0.101 * inward
    q = np.array([np.arctan2(entry[1], entry[0]), -0.35, 0.0, -2.31, 0.0, 2.06, 0.0])
    point = edge + (0.126 if alt else 0.053) * tangent
    arrive = point - 0.085 * inward
    targets = list(np.linspace(entry, arrive, 9))
    targets += list(np.linspace(arrive, point + 0.245 * inward, 15)[1:])
    path = []
    for j, p in enumerate(targets):
        if alt:
            direction = unit(tangent + 0.95 * inward - UP * (1.55 if height < 0.43 else 0.63))
        else:
            direction = unit(tangent + 0.18 * inward - UP * 0.31)
        q = arm.solve(q, p, face(direction), weight=0.07, iters=65 if j == 0 else 17, damp=0.021)
        if path:
            q = np.clip(q, path[-1] - 0.13, path[-1] + 0.13)
        path.append(q)
    return point, np.asarray(path)


def fallback(views, text):
    """When the front is hidden, also admit near-profile faces."""
    p, n = (np.concatenate(v) for v in zip(*views))
    pool = list(patches(p, n, True))
    for w in pool:
        w.score = rate(w, text)
    return max(pool, key=lambda w: w.score, default=None)


def small_panel(views):
    """Use denser rays to find a short face viewed edge-on near the base."""
    p, n = (np.concatenate(v) for v in zip(*views))
    candidates = []
    for w in patches(p, n):
        if not (
            0.052 < w.height < 0.16
            and 0.108 < w.width < 0.41
            and w.back > 515
            and w.fill > 0.36
            and w.depth > 0.092
        ):
            continue
        if np.linalg.norm(w.point[:2]) > 0.376:
            continue
        value = 1.5 * w.fill - abs(w.width - 0.25) - 3.6 * abs(w.height - 0.086)
        candidates.append((value, w))
    return max(candidates, key=lambda e: e[0], default=(None, None))[1]


def vertical(arm, w, alt=False):
    """Use the long side of the gripper to move a face close to the base."""
    n = w.normal
    t = w.tangent
    d = np.clip((w.point[0] * t[0] + w.point[1] * t[1]) * 0.46, -0.058, 0.058)
    p = w.point + (0 if alt else d) * t
    p[2] -= 0.025 if not alt else 0.004
    origin = p - 0.112 * n
    a = np.arctan2(p[1], p[0])
    q = np.array([a, -0.41, 0.0, -2.49, 0.0, 2.08, 0.0])
    axes = face(unit(0.12 * n - UP), np.r_[np.sin(a), -np.cos(a), 0.0])
    path = []
    for j, v in enumerate(np.linspace(0.0, 0.353, 22)):
        point = origin + v * n
        q = arm.solve(q, point, axes, weight=0.114, iters=65 if j == 0 else 17)
        if path:
            q = np.clip(q, path[-1] - 0.118, path[-1] + 0.118)
        path.append(q)
    return p, np.array(path)
