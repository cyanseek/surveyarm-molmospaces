"""Robotiq pinch-and-pull controller for visible doors and drawers."""

import numpy as np
from arm import UP, face, robot
from handles import find
from panels import observe
from survey import HIGH, LOW, glide

HALF_TURN = np.pi * 0.50


def pose_error(arm, q, point, axes):
    p, r = arm.tip(q)
    diff = point - p
    orient = axes[:, 2] @ r[:, 2]
    pinch = axes[:, 0] @ r[:, 0]
    return np.linalg.norm(diff) + 0.11 * (1.0 - orient) + 0.065 * (1.0 - pinch)


def solve_at(arm, handle, shift, spin):
    n = handle.normal
    pt = handle.grasp(shift)
    x = handle.cross if not spin else handle.bar
    target = pt - 0.0015 * n
    best = None
    for sign in (-1.0, 1.0):
        frame = face(n, x * sign)
        q = LOW.copy()
        q[0] = np.clip(np.arctan2(pt[1], pt[0]), -1.22, 1.22)
        q[5] = 2.38
        q[6] = -HALF_TURN * sign if abs(x[2]) > 0.5 else (0.0 if sign < 0.0 else -2.70)
        candidate = arm.solve(q, target, frame, weight=0.21, iters=46, damp=0.016)
        err = pose_error(arm, candidate, target, frame)
        cost = err + max(0.0, np.max(abs(candidate - HIGH)) - 1.85) * 0.003
        if best is None or cost < best[0]:
            best = cost, candidate, frame
        if cost < 0.00028:
            break
    cost, q, r = best
    # Permit a tilted wrist for targets that would require a joint beyond
    # its range. Keep the pad normal aligned to the short axis of the bar.
    if cost > 0.002:
        for pitch in (0.17, 0.36, 0.58):
            axes = face(n * np.cos(pitch) - UP * np.sin(pitch), r[:, 0])
            desired = target - 0.022 * np.sin(pitch) * n
            end = arm.solve(q, desired, axes, iters=27, weight=0.19)
            t = pose_error(arm, end, desired, axes) + 0.009 * pitch * pitch
            if t < cost:
                cost, q, r = t, end, axes
        target = arm.tip(q)[0]
    return cost, q, r, target


def corner(arm, h, side):
    """Pinch a nearby horizontal bar under an overhang from the side."""
    axis = np.cross(UP, h.normal)
    p = h.point + 0.013 * h.normal - side * min(0.040, h.half[0] - 0.026) * axis
    q = np.array([-1.21 * side, -0.46, -0.065 * side, -2.76, 0.915 * side, 1.14, -0.91 * side])
    for yaw in [0.87, 0.99, 1.12, 1.25]:
        z = np.cos(yaw) * h.normal + np.sin(yaw) * axis * side - 0.021 * UP
        f = face(z, -side * UP)
        q = arm.solve(q, p, f, weight=0.21, damp=0.012, iters=39)
        e = pose_error(arm, q, p, f)
        if e < 0.0006:
            break
    return e, q, f, p


def side_pose(h, f):
    return abs(f[2, 2]) < 0.09 and f[:, 2] @ h.normal < 0.7


def route(arm, handle, contact, alt):
    side = side_pose(handle, contact[2])
    narrow = alt and handle.diameter < 0.022 and max(handle.half) > 0.045 and handle.reach > 0.017
    cost, q0, f, point = contact
    n = handle.normal
    width = handle.diameter
    opening = 12.0 if width > 0.036 else 63.0
    if alt:
        opening = 136.0 if narrow else 0.0
    full = 0.173
    gap = 0.159 + opening * 0.00010
    pad = 0.171 if width > 0.033 else 0.173
    if handle.reach > 0.038:
        retreat = 0.006
    else:
        retreat = 0.0007
    if narrow:
        retreat = max(0.003, min(0.012, handle.reach - 0.021))
    if side:
        opening = 158.0 if not alt else 131.0
        gap = 0.172
        retreat = 0.0
    descent = []
    q = q0
    vector = point - n * (retreat + (0.001 if alt else 0.0))
    for u in np.linspace(0.0, 0.078, 9):
        q = arm.solve(q, vector - u * n, f, length=gap, weight=0.19, iters=16, damp=0.017)
        descent.append(np.r_[q, opening])
    path = descent[::-1]
    path.extend([path[-1]] * 2)
    for u in (0.20, 0.55, 0.83, 1.0, 1.0, 1.0, 1.0, 1.0):
        q = arm.solve(q0, vector, f, length=gap + u * (pad - gap), weight=0.17, iters=7)
        path.append(np.r_[q, 255.0])
    outbound = []
    for u in np.linspace(0.004, 0.144, 17):
        q = arm.solve(
            q,
            vector - n * u + UP * (0.012 * u if alt else 0.0),
            f,
            length=full,
            weight=0.104,
            iters=12,
            damp=0.025,
        )
        outbound.append(np.r_[q, 255.0])
    return np.array(path), np.array(outbound)


def proposals(arm, handles):
    accepted = []
    for index, h in enumerate(handles[:6]):
        contact = solve_at(arm, h, 0.0, False)
        if (
            not h.vertical
            and h.diameter < 0.023
            and h.half[0] > 0.036
            and h.reach > 0.026
            and np.linalg.norm(h.point[:2]) < 0.346
            and contact[0] > 0.004
        ):
            raised = corner(arm, h, 1.0)
            if raised[0] < contact[0]:
                contact = raised
        err = contact[0]
        merit = h.score - 105.0 * err
        if h.reach > 0.066 and h.diameter < 0.045:
            merit -= 2.14
        accepted.append((merit, index, contact, False))
    accepted.sort(reverse=True, key=lambda x: x[0])
    options = accepted[:4]
    if accepted:
        merit, index, _, _ = accepted[0]
        h = handles[index]
        axis = h.half.max() < 0.033
        for i, shift in enumerate((0.046, -0.049)):
            pose = solve_at(arm, h, shift, i == 0 and axis)
            if side_pose(h, accepted[0][2][2]):
                pose = corner(arm, h, -1.0 if not i else 1.0)
            options.append((merit - 0.45 - 0.88 * i - 12.0 * pose[0], index, pose, True))
    ranked = sorted(options, key=lambda x: -x[0])
    if len(accepted) > 1:
        i, j = accepted[0][1], accepted[1][1]
        a, b = handles[i], handles[j]
        if (
            a.vertical
            and b.vertical
            and a.diameter < 0.022
            and b.diameter < 0.022
            and min(a.half[1], b.half[1]) > 0.060
            and a.normal @ b.normal > 0.97
            and np.linalg.norm(a.point - b.point) < 0.082
        ):
            # On closely spaced doors, keep both pads inside the adjacent rails.
            for k, entry in enumerate(ranked[:2]):
                gain, idx, c, _ = entry
                if idx in (i, j):
                    ranked[k] = (gain, idx, c, True)
    return ranked


class Pull:
    def __init__(self):
        self.phase = 0
        self.history = []
        self.choices = []
        self.plan = []
        self.cursor = 0

    def propose(self, data):
        arm = robot()
        q = data["angles"]
        self.phase += 1
        if self.phase <= 3:
            self.history.append(observe(data, stride=2))
        if self.phase == 1:
            return glide(q, LOW, count=14, settle=3)
        if self.phase == 2:
            return glide(q, HIGH, count=8, settle=3)
        if self.phase == 3:
            self.choices = find(self.history, data["text"])
            self.plan = proposals(arm, self.choices)
            self.history.clear()
            print(
                "handles",
                len(self.choices),
                [(i, round(m, 2), round(c[0], 4)) for m, i, c, _ in self.plan],
                flush=True,
            )
            for h in self.choices[:3]:
                print("shape", h.vector().tolist(), flush=True)
        if not self.plan:
            # An alternate arm posture can expose a previously occluded face.
            look = HIGH.copy()
            look[0] = 0.53 if self.phase % 2 else -0.53
            look[5] = 2.47
            self.history.append(observe(data, stride=2))
            self.history = self.history[-2:]
            self.choices = find(self.history, data["text"])
            self.plan = proposals(arm, self.choices)
            return glide(q, look)
        stage = self.cursor % 5
        self.cursor += 1
        if stage == 0:
            _, i, contact, alt = self.plan[((self.cursor - 1) // 5) % len(self.plan)]
            self.inward, self.outward = route(arm, self.choices[i], contact, alt)
            self.axis = self.choices[i].normal
            print("pull", i, alt, np.round(contact[3], 3), flush=True)
            return glide(q, self.inward[0, :7], pace=0.115, settle=3, grip=self.inward[0, 7])
        if stage == 1:
            return self.inward[1:]
        if stage == 2:
            print("pinch", arm.tip(q)[0].round(3), data["grip"].round(3), flush=True)
            return self.outward
        if stage == 3:
            print("draw", arm.tip(q)[0].round(3), data["grip"].round(3), flush=True)
            if 0.19 < data["grip"][0] < 0.81:
                # Keep drawing a heavy or wide door if the pads still hold a bar.
                pivot, axes = arm.tip(q)
                follow = []
                for x in np.linspace(0.007, 0.083, 10):
                    q = arm.solve(
                        q, pivot - self.axis * x, axes, weight=0.097, iters=13, damp=0.021
                    )
                    follow.append(np.r_[q, 255.0])
                return np.array(follow + [np.r_[q, 0.0]] * 4)
            return np.tile(np.r_[q, 0.0], (4, 1))
        return glide(q, HIGH, pace=0.117, settle=2, grip=0.0)
