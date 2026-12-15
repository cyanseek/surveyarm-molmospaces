"""Sensor-only adapter for the Franka joint-position interface."""

import hashlib
import os
from collections import deque
from pathlib import Path

import numpy as np
from molmo_spaces.configs.policy_configs import BasePolicyConfig
from molmo_spaces.configs.robot_configs import FrankaRobotConfig
from molmo_spaces.evaluation.configs.evaluation_configs import JsonBenchmarkEvalConfig
from molmo_spaces.policy.base_policy import BasePolicy


def sensors(observation, instruction):
    if isinstance(observation, (list, tuple)):
        if len(observation) != 1:
            raise ValueError("Expected one robot")
        observation = observation[0]
    allowed = dict(text=str(instruction))
    q = observation["qpos"]
    allowed["angles"] = np.asarray(q["arm"][:7], dtype=np.float64).copy()
    allowed["grip"] = np.asarray(q["gripper"][:2], dtype=np.float64).copy()
    for label, alias in (("exo_camera_1", "side"), ("wrist_camera", "wrist")):
        im = observation[label]
        d = observation[label + "_depth"]
        allowed[alias] = np.asarray(im).copy()
        allowed[alias + "_z"] = np.asarray(d, dtype=np.float32).squeeze().copy()
    return allowed


class Observe:
    """Hold a fixed position in the development-only interface test."""

    def __init__(self):
        self.t = 0
        self.commands = []

    def propose(self, data):
        self.t += 1
        q = data["angles"]
        g = np.clip(data["grip"][0] * 255 / 0.824033, 0, 255)
        return np.r_[q, g][None, :]


def dispatch(text):
    """Select the skill from the verb in a natural-language command."""
    verb, *_ = text.lower().strip().split()
    if verb == "close":
        from push import Push

        return Push()
    if verb == "open":
        from pull import Pull

        return Pull()
    raise ValueError("Expected an instruction to open or close something")


def save_packet(p, frame, data, cmd):
    if p is None:
        return
    folder = Path(p)
    content = hashlib.sha256(data["angles"].tobytes() + data["side"].tobytes()).hexdigest()[:15]
    name = folder / f"{content}-{frame:03}.npz"
    with name.open("xb") as f:
        np.savez_compressed(f, **data, proposed=cmd)


class Adapter(BasePolicy):
    def __init__(self, config, task):
        super().__init__(config, task)
        self.instruction = task.get_task_description()
        self.reset()

    def reset(self):
        kind = os.environ.get("MS_POLICY", "observe")
        if kind == "survey_arm":
            self.controller = dispatch(self.instruction)
        elif kind == "observe":
            self.controller = Observe()
        elif kind == "survey":
            from survey import Survey

            self.controller = Survey()
        elif kind == "push":
            from push import Push

            self.controller = Push()
        elif kind == "pull":
            from pull import Pull

            self.controller = Pull()
        else:
            raise ValueError(kind)
        self.frames = 0
        self.pending = deque()
        self.last_command = None
        self.single = os.environ.get("MS_SINGLE_ACTION", "1") == "1"

    def get_action_chunk(self, observation):
        if self.pending:
            return [self.pending.popleft()]
        data = sensors(observation, self.instruction)
        if self.frames == 0:
            print(
                "input",
                self.instruction,
                {k: v.shape for k, v in data.items() if hasattr(v, "shape")},
                flush=True,
            )
        cmd = np.asarray(self.controller.propose(data), dtype=float)
        self.frames += 1
        if (
            cmd.ndim != 2
            or not 0 < len(cmd) <= 24
            or cmd.shape[1] != 8
            or not np.isfinite(cmd).all()
        ):
            raise ValueError("Invalid commands")
        if not np.all((cmd[:, 7] >= 0) & (cmd[:, 7] <= 255)):
            raise ValueError("Gripper position outside its range")
        # Bound changes between targets even if a contact left the arm far
        # from the desired pre-contact position. Use the same targets in
        # development (chunked camera updates) and full-rate observation logs.
        if self.last_command is None:
            self.last_command = data["angles"].copy()
        for a in cmd:
            a[:7] = np.clip(a[:7], self.last_command - 0.158, self.last_command + 0.158)
            self.last_command = a[:7].copy()
        save_packet(os.environ.get("MS_DEV_CAMERA"), self.frames - 1, data, cmd)
        out = [dict(arm=a[:7].copy(), gripper=a[7:].copy()) for a in cmd]
        if self.single:
            self.pending.extend(out[1:])
            return [out[0]]
        return out

    def get_action(self, observation):
        return self.get_action_chunk(observation)[0]


class ArmEval(JsonBenchmarkEvalConfig):
    policy_dt_ms: float = 100.0
    end_on_success: bool = True
    robot_config: FrankaRobotConfig = FrankaRobotConfig()
    policy_config: BasePolicyConfig = BasePolicyConfig(
        policy_cls=Adapter, policy_factory=Adapter, policy_type="geometric", force_enable_depth=True
    )

    def model_post_init(self, context):
        super().model_post_init(context)
        # One work item per house. At 4d95e0c the JSON loader always yields all
        # episodes in the house, including for the second and later work items.
        self.task_sampler_config.episodes_per_batch = 4096

    @property
    def tag(self) -> str:
        if os.environ.get("MS_POLICY") == "survey_arm":
            return "survey_arm"
        return "rgbd_franka_open" if os.environ.get("MS_POLICY") == "pull" else "rgbd_franka_close"
