"""Push an extended face using a closed hand. Camera and joint inputs only."""

import numpy as np
from arm import UP, face, robot, unit
from panels import lateral_door, moving_edge, oblique, observe, predict
from recontact import around_side, broadside, fallback, low_sweep, small_panel, vertical
from survey import HIGH, LOW, glide


def approach(arm, q0, point, n, offset=0.0, alt=0):
    """Find a path across a face with a compliant orientation objective."""
    p = point + UP * offset
    # Work near the center of a visible span. The wrist can trail overhead,
    # which keeps it on the free side of a panel at short reach.
    distance = np.linalg.norm(p[:2] - [0.19, 0.0])
    slope = np.clip(1.34 - 1.27 * distance - 1.06 * (p[2] - 0.24), 0.21, 1.46)
    if alt:
        slope = max(0.20, slope - 0.22)
    toward = unit(np.r_[p[0], p[1], 0.0] + 0.27 * n)
    axes = face(toward * np.cos(slope) - UP * np.sin(slope))
    q = arm.solve(q0, p - 0.079 * n, axes, weight=0.049, iters=48)
    path = [q]
    for delta in np.arange(-0.061, 0.291, 0.018):
        q = arm.solve(q, p + delta * n, axes, weight=0.035, iters=12)
        q = np.clip(q, path[-1] - 0.12, path[-1] + 0.12)
        path.append(q)
    return np.array(path)


def wraparound(arm, edge, out, tangent, turn=False, alt=False):
    """Approach around the exposed edge before driving a panel inward."""
    point = edge.copy()
    if alt:
        point[2] -= 0.06
    if turn:
        lead = 0.102
        arc = 0.735
        span = 0.48
        clearance = 0.040
    else:
        lead = 0.137
        arc = 0.0
        span = 0.27
        clearance = 0.084
    side = np.sign(out[1])
    q = np.array([1.65 * side, -0.30, -0.75 * side, -1.96, 0.18 * side, 1.83, 0.0])
    result = []
    to_start = point - lead * tangent + clearance * out
    to_contact = point + (0.055 if not alt else 0.023) * tangent + clearance * out
    targets = list(np.linspace(to_start, to_contact, 9))
    for v in np.linspace(0.0, span + clearance, 15)[1:]:
        more = 0.0 if not turn else (v * 0.77) ** 2 / (2 * arc)
        targets.append(to_contact - v * out + more * tangent)
    for j, target in enumerate(targets):
        down = 0.26 if turn else 0.42
        heading = tangent + 0.20 * out - down * UP
        axes = face(heading)
        q = arm.solve(q, target, axes, weight=0.055, iters=48 if j == 0 else 15)
        if result:
            q = np.clip(q, result[-1] - 0.13, result[-1] + 0.13)
        result.append(q)
    return np.asarray(result)


def restore(arm, patch, alt):
    """Vary the shoulder side and the height after a blocked attempt."""
    q0 = np.array([-0.15, -0.34, 0.12, -1.98, 0.1, 2.26, 0.2])
    p = patch.aim()
    p[2] += min(0.13, patch.height * 0.25) * (-1 if alt == 1 else 1)
    return approach(arm, q0, p, patch.normal, offset=0.003, alt=1)


def turn_first(q, start):
    """Round the free edge with the shoulder before straightening the elbow."""
    cmds = glide(q, start, count=21)
    # The first and third joints steer the reach. Move the shoulder ahead
    # of the rest of the joints and approach the free end from outside.
    tau = np.arange(1, 22) / 21.0
    p = tau**2 * (3 - 2 * tau)
    advance = 0.47 * np.sin(np.pi * p)
    cmds[:21, 0] += advance * np.sign(start[0] - q[0])
    return cmds


def near_side(arm, patch, q):
    """Reach down along the wall when the base is close to the moving plane."""
    n = patch.normal
    along = patch.tangent * np.sign(patch.tangent[0])
    p = patch.point.copy()
    lo = -patch.width * 0.5 + 0.048
    hi = -lo
    radius = 0.235 if patch.height > 0.48 else 0.48
    p += along * np.clip((radius - p[0]) / along[0], lo, hi)
    goal = p - 0.071 * n
    if patch.height > 0.48:
        axes = face(unit(along + n * 0.53 - UP * 1.1))
    else:
        axes = face(np.array([1.0, np.sign(n[1]) * 0.078, -2.9]))
    q = arm.solve(q, goal, axes, weight=0.084, iters=58, damp=0.03)
    path = [q]
    for x in np.arange(0.017, 0.352, 0.017):
        drift = 0.12 * x * along if patch.height > 0.48 else 0.0
        q = arm.solve(q, goal + x * n + drift, axes, weight=0.038, iters=15)
        path.append(np.clip(q, path[-1] - 0.12, path[-1] + 0.12))
    return np.array(path)


class Push:
    def __init__(self):
        self.phase = 0
        self.history = []
        self.choices = []
        self.repeats = 0
        self.reverse = None
        self.side = None
        self.blocked = False
        self.tries = []
        self.dense = []
        self.recovery = False

    def propose(self, data):
        q = data["angles"]
        arm = robot()
        self.phase += 1
        if self.phase <= 3:
            self.history.append(observe(data))
            if "table" in data["text"]:
                self.dense.append(observe(data, stride=2))
        if self.phase == 1:
            self.initial = q.copy()
            return glide(q, LOW, count=14, settle=3)
        if self.phase == 2:
            return glide(q, HIGH, count=8, settle=3)
        if self.phase == 3:
            text = data["text"]
            self.choices = predict(self.history, text)[:6]
            hinged = any(x in text for x in ("cabinet", "door", "fridge", "refrigerator", "safe"))
            if not hinged:
                self.side = oblique(self.history, text)
                if self.side is None and not self.choices:
                    self.side = fallback(self.history, text)
            elif "door" in text:
                self.side = lateral_door(self.history)
            if "fridge" in text or "refrigerator" in text:
                self.reverse = moving_edge(self.history)
            if self.side is not None:
                if not self.choices or self.choices[0].score < self.side.score:
                    self.choices.insert(0, self.side)
                else:
                    self.choices.insert(1, self.side)
            self.hinged = hinged
            self.tries = list(range(len(self.choices)))
            if self.reverse is not None:
                self.tries.insert(0, -1)
            if not hinged and self.choices:
                self.corner = broadside(self.history, self.choices)
                self.short = small_panel(self.dense) if self.dense else None
                if self.short is not None:
                    recovery = [-11, -12]
                elif self.corner is not None and not (
                    self.choices[0].back > 240 and self.choices[0].knob > 110
                ):
                    recovery = [-7, -8]
                elif self.choices[0].width > 0.19 and self.choices[0].height < 0.32:
                    recovery = [-5, -6]
                else:
                    recovery = []
                self.tries[2:2] = recovery
            self.dense.clear()
            self.history.clear()
            print("faces", [p.short().tolist() for p in self.choices[:2]], flush=True)
        if not self.tries:
            return glide(q, LOW)
        step = (self.phase - 3) % 3
        if step == 0:
            idx = self.tries[self.repeats % len(self.tries)]
            self.first = idx == 0
            self.recovery = idx <= -5
            if idx in (-11, -12):
                pt, self.path = vertical(arm, self.short, idx == -12)
            elif idx in (-7, -8):
                pt, self.path = around_side(arm, *self.corner[1:], alt=idx == -8)
            elif idx in (-5, -6):
                pt, self.path = low_sweep(arm, self.initial, self.choices[0], idx == -6)
            elif idx == -1:
                _, pt, out, t = self.reverse
                self.path = wraparound(arm, pt, out, t, turn=True, alt=bool(self.repeats))
            else:
                patch = self.choices[max(idx, 0)]
                pt = patch.aim()
                if patch is self.side and patch.point @ patch.normal < -0.12:
                    t = patch.tangent * np.sign(patch.tangent[0])
                    self.path = wraparound(
                        arm,
                        patch.point - 0.5 * patch.width * t,
                        -patch.normal,
                        t,
                        alt=bool(self.repeats),
                    )
                elif patch is self.side and abs(patch.normal[1]) > 0.85:
                    self.path = near_side(arm, patch, self.initial)
                elif idx < 0:
                    self.path = restore(arm, patch, -idx - 1)
                else:
                    self.path = approach(arm, LOW, pt, patch.normal, offset=0.003)
            print(
                "move",
                np.round(np.r_[pt, arm.tip(self.path[0])[0], arm.tip(self.path[-1])[0]], 3),
                flush=True,
            )
            if idx == -1:
                return turn_first(q, self.path[0])
            return glide(q, self.path[0], pace=0.112, settle=3)
        if step == 1:
            here = arm.tip(q)[0]
            self.blocked = np.linalg.norm(here - arm.tip(self.path[0])[0]) > 0.033
            print("at", here.round(3), flush=True)
            return np.column_stack((self.path[1:], np.full(len(self.path) - 1, 255.0)))
        self.repeats += 1
        if self.first and self.hinged and self.blocked and self.repeats == 1:
            self.tries[1:1] = [-2, -3]
        print("after", arm.tip(q)[0].round(3), flush=True)
        if self.tries[self.repeats % len(self.tries)] <= -5:
            return glide(q, self.initial, pace=0.125, settle=3)
        return glide(q, LOW, pace=0.122, settle=3)
