"""Active RGB-D inspection of a work surface."""

import numpy as np

# Raise the camera line of sight in stages. Keep the wrist near the base to
# leave clearance in front of an open drawer. Closing the fingers clears pixels.
LOW = np.array([0.0, -1.64, 0.0, -2.50, 0.0, 1.52, 0.0])
HIGH = np.array([0.0, -1.64, 0.0, -2.50, 0.0, 2.00, 0.0])


def glide(a, b, pace=0.095, grip=255.0, settle=3, count=None):
    count = count or int(np.clip(np.ceil(1.35 * np.max(abs(a - b)) / pace), 3, 24 - settle))
    t = np.linspace(0.0, 1.0, count + 1)[1:]
    phase = t * t * (3 - 2 * t)
    pts = a + np.r_[phase, np.ones(settle)][:, None] * (b - a)
    return np.column_stack([pts, np.full(len(pts), grip)])


class Survey:
    def __init__(self):
        self.i = 0

    def propose(self, data):
        self.i += 1
        if self.i == 1:
            return glide(data["angles"], LOW, count=14, settle=3)
        if self.i == 2:
            return glide(data["angles"], HIGH, count=8, settle=3)
        return glide(data["angles"], HIGH, count=2, settle=0)
