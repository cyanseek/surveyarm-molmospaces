"""Independent, one-to-one audit of the raw rollouts and upstream success table."""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.special import betaincinv


def sha(p):
    with p.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def decoded(v):
    return json.loads(bytes(v).split(b"\0", 1)[0])


def summarise(rows):
    final = sum(r["end"] for r in rows)
    ever = sum(r["ever"] for r in rows)
    return {"successes": final, "oracle_successes": ever, "total": len(rows)}


def motion(poses, actions, continuous):
    """Independent third difference, arm increment and target digest."""
    assert all(not q.get("base") and set(q) <= {"arm", "base", "gripper"} for q in poses)
    x = np.asarray([q["arm"] + q["gripper"] for q in poses], dtype=np.float64)
    assert x.shape == (len(poses), 9) and np.isfinite(x).all()
    jerk = None
    if len(x) >= 4:
        a = np.diff(x, n=3, axis=0) * 1000.0
        jerk = float(np.sqrt(np.sum(a**2, axis=1)).mean())
    record = dict(jerk=jerk)
    if continuous:
        values = [decoded(a) for a in actions]
        assert len(values) == len(x) and values[0] == {}
        assert all(set(v) == {"arm", "gripper"} for v in values[1:])
        u = np.asarray([v["arm"] + v["gripper"] for v in values[1:]], dtype="<f8")
        assert u.shape == (len(values) - 1, 8) and np.isfinite(u).all()
        assert np.all((u[:, 7] >= 0.0) & (u[:, 7] <= 255.0))
        delta = float(np.max(np.abs(np.diff(np.vstack((x[0, :7], u[:, :7])), axis=0))))
        assert delta < 0.158002, delta
        record.update(command_sha=hashlib.sha256(u.tobytes()).hexdigest(), max_arm_delta=delta)
    return record


def verify_row(t, scores, logs):
    """Recompute both intervals and the population moments in each CSV row."""
    n = scores["total"]
    for prefix, key in [("", "successes"), ("oracle_", "oracle_successes")]:
        wins = scores[key]
        interval = betaincinv(wins + 1, n - wins + 1, [0.025, 0.975])
        for side, value in zip(("low", "high"), interval, strict=True):
            col = f"{prefix}ci_95_{side}_pct"
            assert abs(100 * value - float(t[col])) <= 0.005001, (col, value, t[col])
    jerk = [v["jerk"] for v in logs if v["jerk"] is not None]
    for field, method in [("jerk_joint_mean", np.mean), ("jerk_joint_std", np.std)]:
        v = float(t[field])
        if jerk:
            assert abs(method(jerk) - v) < 0.00000051, (field, v, method(jerk))
        else:
            assert np.isnan(v)


def audit(benchmark, base, score, steps, continuous=False, *, paths=None):
    spec = json.loads(benchmark.read_bytes())
    fingerprints = {}
    for i, row in enumerate(spec):
        q = row["robot"]["init_qpos"]["arm"]
        k = (row["house_index"], row["task"]["pickup_obj_name"], tuple(np.float32(q)))
        assert k not in fingerprints
        fingerprints[k] = i
    reports = {}
    files = {}
    for fn in sorted(base.rglob("*.h5")) if paths is None else paths:
        m = re.fullmatch(r"house_(\d+)", fn.parent.name)
        assert m is not None and not fn.is_symlink()
        house = int(m[1])
        files[fn.relative_to(base).as_posix()] = sha(fn)
        with h5py.File(fn, "r") as f:
            assert f.keys()
            for key, g in f.items():
                assert re.fullmatch(r"traj_\d+", key)
                meta = json.loads(g["obs_scene"][()])
                name = meta["object_name"]
                q = decoded(g["obs/agent/qpos"][0])
                i = fingerprints[(house, name, tuple(np.float32(q["arm"])))]
                assert i not in reports
                ref = spec[i]
                task = ref["task"]
                assert meta["task_type"] == task["task_type"] and meta["policy_dt_ms"] == 100.0
                assert meta["task_description"] == ref["language"]["task_description"]
                assert np.allclose(
                    np.asarray(g["obs/extra/robot_base_pose"][0]),
                    task["robot_base_pose"],
                    rtol=0,
                    atol=2e-6,
                )
                assert np.allclose(
                    q["gripper"], ref["robot"]["init_qpos"]["gripper"], rtol=0, atol=1e-6
                )
                logs = [decoded(v) for v in g["obs/extra/task_info"][:]]
                clock = [t["episode_step"] for t in logs]
                assert len(clock) > 1 and clock[0] == 0 and clock[-1] <= steps
                assert np.all((np.diff(clock) > 0) & (np.diff(clock) <= (1 if continuous else 24)))
                ok = np.asarray(g["success"][:], bool)
                reward = np.asarray(g["rewards"][:])
                assert len(logs) == len(ok) == len(reward)
                assert np.isfinite(reward).all()
                assert np.array_equal(ok, [x["success"] for x in logs])
                threshold = task["task_success_threshold"]
                assert np.all(
                    (ok == (reward >= threshold)) | (np.abs(reward - threshold) < 2e-6)
                ), (i, reward, ok)
                qj = [float(t["joint_position"]) for t in logs]
                assert np.isfinite(qj).all()
                assert abs(qj[0] - task["joint_start_position"][0]) < 2e-5, (
                    i,
                    qj[0],
                    task["joint_start_position"],
                )
                assert ok[-1] or clock[-1] == steps, (i, clock)
                joints = [decoded(v) for v in g["obs/agent/qpos"][:]]
                assert len(joints) == len(clock)
                details = motion(joints, g["actions/commanded_action"][:], continuous)
                reports[i] = dict(
                    index=i,
                    house=house,
                    filename=fn.name,
                    key=key,
                    object=name,
                    category=name.split("_")[0].capitalize(),
                    start=qj[0],
                    last=qj[-1],
                    reward=float(reward[-1]),
                    end=bool(ok[-1]),
                    ever=bool(ok.any()),
                    clock=clock,
                    **details,
                )
    rows = [reports[i] for i in range(len(spec))]
    assert len(rows) == len(fingerprints) == len(reports)
    counts = defaultdict(list)
    for r in rows:
        counts["OVERALL"].append(r)
        counts[r["category"]].append(r)
    scores = {k: summarise(v) for k, v in counts.items()}
    with score.open(encoding="utf8") as f:
        table = list(csv.DictReader(s for s in f if not s.startswith("#")))
    assert len(scores) == len(table) and set(scores) == set(t["category"] for t in table)
    for t in table:
        verify_row(t, scores[t["category"]], counts[t["category"]])
        for k, v in scores[t["category"]].items():
            assert v == int(t[k]), (t, k, v)
        for ik, rate in [
            ("successes", "success_rate_pct"),
            ("oracle_successes", "oracle_rate_pct"),
        ]:
            assert abs(100.0 * int(t[ik]) / int(t["total"]) - float(t[rate])) <= 0.005001
    return dict(
        benchmark=sha(benchmark),
        csv=sha(score),
        h5=files,
        scores=scores,
        cap=steps,
        continuous=continuous,
        steps=sum(r["clock"][-1] for r in rows),
        episodes=rows,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark", "runs", "csv", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--horizon", type=int, default=300)
    p.add_argument("--continuous", action="store_true")
    a = p.parse_args()
    info = audit(a.benchmark, a.runs, a.csv, a.horizon, a.continuous)
    with a.output.open("x", encoding="utf8") as f:
        f.write(json.dumps(info, indent=1, sort_keys=True) + "\n")
    print(info["scores"]["OVERALL"], info["steps"], len(info["h5"]), sha(a.output))
