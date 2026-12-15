"""Run a MolmoSpaces JSON benchmark and check its exported trajectories.

Keep task selection separate from the controller. Use an unmodified package,
an index of exact input bytes and the original success CSV converter.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


HOME = Path(__file__).resolve().parent
SOURCE = Path(os.environ["MTAG"]).resolve()
sys.path[:0] = [str(HOME), str(SOURCE)]
if "XR" in os.environ:
    sys.path.insert(0, os.environ["XR"])


def stock(houses):
    from offline import mount, source

    return mount(source(), houses)


def inventory(folder):
    tree = json.loads((folder / "tree225.json").read_bytes())
    assert tree["sha"] == "4d95e0c1efd9c827ac826c5ab5133c8663fcb1d3"
    keys = {}
    for row in tree["tree"]:
        path = row["path"]
        if row["type"] != "blob" or not (
            path.startswith("molmo_spaces/")
            or path
            in ("README.md", "LICENSE", "pyproject.toml", "scripts/benchmarks/eval_to_csv.py")
        ):
            continue
        f = SOURCE / path
        assert not f.is_symlink() and f.resolve().is_relative_to(SOURCE)
        b = f.read_bytes()
        assert hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == row["sha"]
        keys[path] = row["sha"]
    assert len(keys) == 293
    seen = {p.relative_to(SOURCE).as_posix() for p in (SOURCE / "molmo_spaces").rglob("*.py")}
    assert seen == {
        name for name in keys if name.startswith("molmo_spaces/") and name.endswith(".py")
    }
    return tree["sha"]


def report(path, obj):
    with path.open("x", encoding="utf8") as f:
        f.write(json.dumps(obj, sort_keys=True, indent=1) + "\n")


SUITES = {
    "Close": (915, "efb6c8f2aa03d21d74f5fa953189f9877f99829bcfb722cc8d6a8ace85c5e559"),
    "Open": (1000, "8745b89f28c7199a08f64a88049a1333426f6e8320ae5e01046eb1f129fa30ef"),
}


def selection(a):
    expected = json.loads((a.meta / "summary.json").read_bytes())
    name = a.benchmark.name
    src = a.benchmark / "benchmark.json"
    assert not src.is_symlink() and src.is_file()
    if a.score:
        assert name in SUITES and not a.record_open
        kind = name
        record = expected["tasks"][name]
        config = record["main"]
        count, fingerprint = SUITES[name]
        assert record["total"] == count and record["houses"] == 41 and record["overlap"] == 0
        assert config["sha256"] == fingerprint and config["size"] == src.stat().st_size
    else:
        assert name not in SUITES and "-" in name
        kind, split = name.split("-", 1)
        assert kind in SUITES and split in {
            "simple",
            "pilot",
            "other",
            "broad",
            "field",
            "repair",
            "change",
            "reserve",
        }
        config = expected["tasks"][kind]["development"][split]
        count = config["count"]
    assert sha(src) == config["sha256"]
    items = json.loads(src.read_bytes())
    assert len(items) == count
    assert all(t["task"]["task_type"] == kind.lower() for t in items)
    assert all(t["task"]["task_horizon_sec"] == 30 for t in items)
    threshold = 0.85 if kind == "Close" else 0.15
    assert all(t["task"]["task_success_threshold"] == threshold for t in items)
    houses = sorted({r["house_index"] for r in items})
    if a.score:
        assert len(houses) == 41
    else:
        assert houses == config["houses"]
    assert 1 <= a.workers <= min(4, len(houses))
    if a.record_open:
        assert a.workers == 1 and name in {"Open-pilot", "Open-other"}
    return name, src, items, houses


def main(a):
    from importlib.metadata import version

    source = inventory(a.meta)
    assert version("mujoco") == "3.5.0" and version("molmospaces-resources") == "0.0.3a2"
    assert os.environ.get("MS_DEV_CAMERA") is None
    name, src, items, houses = selection(a)
    os.environ["MS_POLICY"] = "survey_arm"
    os.environ["MS_SINGLE_ACTION"] = "1"
    a.out.mkdir()
    if a.record_open:
        (a.out / "inputs").mkdir()
        os.environ["MS_DEV_CAMERA"] = str((a.out / "inputs").resolve())
    start = time.monotonic()
    stock(houses)
    inputs = {
        n: sha(HOME / n)
        for n in [
            "session.py",
            "push.py",
            "recontact.py",
            "pull.py",
            "handles.py",
            "survey.py",
            "panels.py",
            "arm.py",
            "adapter.py",
            "offline.py",
            "validate.py",
        ]
    }
    report(
        a.out / "setup.json",
        dict(
            version=source,
            source=inputs,
            split=name,
            dev=not a.score,
            policy="SurveyArm",
            benchmark=sha(src),
            houses=houses,
            episodes=len(items),
            workers=a.workers,
            continuous=True,
            recorded=a.record_open,
            python=sys.version,
            packages={
                k: version(k)
                for k in ["numpy", "mujoco", "scipy", "molmospaces-resources", "torch", "h5py"]
            },
        ),
    )
    t = time.monotonic()
    from adapter import ArmEval
    from molmo_spaces.evaluation import eval_main
    from validate import audit

    assert Path(eval_main.__file__).resolve() == SOURCE / "molmo_spaces/evaluation/eval_main.py"
    print(
        "loaded",
        name,
        len(items),
        a.workers,
        round(t - start, 2),
        round(time.monotonic() - t, 2),
        flush=True,
    )
    launched = time.monotonic()
    out = eval_main.run_evaluation(
        ArmEval, a.benchmark, output_dir=a.out / "run", num_workers=a.workers, end_on_success=True
    )
    elapsed = time.monotonic() - launched
    cfg = out.exp_config
    n = int(out.total_count)
    success = int(out.success_count)
    print("received", success, n, round(elapsed, 2), flush=True)
    assert cfg.policy_dt_ms == 100.0 and cfg.task_horizon == 300 and cfg.seed == 42
    assert cfg.end_on_success and cfg.task_sampler_config.episodes_per_batch == 4096
    assert n == len(items)
    score = a.out / "score.csv"
    converter = SOURCE / "scripts/benchmarks/eval_to_csv.py"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            converter,
            a.out / "run",
            "SurveyArm",
            "--success-condition",
            "both",
            "--output-csv",
            score,
            "--dt",
            "0.1",
        ],
        check=True,
    )
    final = audit(src, a.out / "run", score, 300, True)
    assert success == final["scores"]["OVERALL"]["oracle_successes"]
    assert all(sha(HOME / n) == v for n, v in inputs.items())
    report(a.out / "audit.json", final)
    runtime = dict(
        episodes=n,
        success=success,
        action_count=final["steps"],
        elapsed=elapsed,
        took=time.monotonic() - start,
        audit=sha(a.out / "audit.json"),
        converter=sha(converter),
        score=sha(score),
        received=sha(a.out / "setup.json"),
    )
    report(a.out / "receipt.json", runtime)
    print("complete", runtime, flush=True)


if __name__ == "__mp_main__":
    # Multiprocessing workers start clean Python interpreters. Restore the
    # offline resource backend before any robot module is imported.
    stock(())
elif __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("benchmark", "meta", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--record-open", action="store_true")
    p.add_argument("--score", action="store_true")
    main(p.parse_args())
