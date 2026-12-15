"""Verify published files, episode accounting and all numbers in the public CSVs."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
HEX = re.compile(r"[a-f0-9]{64}")
UPSTREAM = "4d95e0c1efd9c827ac826c5ab5133c8663fcb1d3"
EVAL = "de8472835aede191849ec1ce85ae9dcc1fb7b83257e773e103cc60648070a4ae"
BENCHMARKS = {
    "Close": "efb6c8f2aa03d21d74f5fa953189f9877f99829bcfb722cc8d6a8ace85c5e559",
    "Open": "8745b89f28c7199a08f64a88049a1333426f6e8320ae5e01046eb1f129fa30ef",
    "Pick": "d9da37fc44281b86f8518783df5630c8545a05bab1c0febb16dadfea2918e170",
    "Pick15": "c22a7e4262d0b9e2fa073cba0fe4713f7f7a45235332de77149ee771822ca42b",
    "Place": "a6622fc7d93c53f53745d9a6c2805a16f43fa3c4cc31400852837234fae2530e",
}
COUNTS = {
    "Close": (915, 41, 300),
    "Open": (1000, 41, 300),
    "Pick": (1000, 666, 300),
    "Pick15": (1000, 666, 200),
    "Place": (1000, 869, 450),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(root, leaf, sig):
    p = root / leaf
    assert not p.is_symlink() and p.resolve().is_relative_to(root.resolve())
    assert HEX.fullmatch(sig) and digest(p) == sig, leaf
    return p


def interval(success, total):
    # Equal-tailed Beta(success+1, total-success+1), as in eval_to_csv.
    # For integer parameters the CDF is a binomial upper tail.
    n = total + 1
    logs = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        for i in range(success + 1, n + 1)
    ]
    for probability in (0.025, 0.975):
        lo, hi = 0.0, 1.0
        for _ in range(47):
            x = (lo + hi) / 2
            a, b = math.log(x), math.log1p(-x)
            cdf = math.fsum(
                math.exp(c + i * a + (n - i) * b)
                for i, c in enumerate(logs, success + 1)
            )
            if cdf < probability:
                lo = x
            else:
                hi = x
        yield 50 * (hi + lo)


def recompute(row, group):
    n = len(group)
    assert row["policy"] == "SurveyArm" and n == int(row["total"]) > 0
    for prefix, column in (("", "end"), ("oracle_", "ever")):
        wins = sum(x[column] for x in group)
        assert wins == int(row[prefix + "successes"])
        assert (
            abs(
                float(row["success_rate_pct" if not prefix else "oracle_rate_pct"])
                - 100 * wins / n
            )
            < 0.005001
        )
        for bound, value in zip(("low", "high"), interval(wins, n), strict=True):
            assert abs(float(row[f"{prefix}ci_95_{bound}_pct"]) - value) < 0.005001
    jerk = [x["jerk"] for x in group if x["jerk"] is not None]
    for name, calc in (("mean", statistics.fmean), ("std", statistics.pstdev)):
        actual = float(row["jerk_joint_" + name])
        if jerk:
            assert abs(actual - calc(jerk)) < 0.00000051
        else:
            assert math.isnan(actual)


def audit(root, name, spec):
    assert name in COUNTS and spec["version"] == UPSTREAM and spec["converter"] == EVAL
    assert spec["policy"] == "SurveyArm" and spec["split"] == name
    assert (
        spec["continuous"] is True
        and spec["dev"] is False
        and spec["recorded"] is False
    )
    assert spec["workers"] == 4 and spec["seed"] == 42 and spec["dt"] == 0.1
    assert spec["benchmark"] == BENCHMARKS[name]
    n, houses, cap = COUNTS[name]
    assert n == spec["episodes"] and cap == spec["horizon"]
    assert len(spec["houses"]) == houses and spec["houses"] == sorted(
        set(spec["houses"])
    )
    assert set(spec["files"]) == set(spec["source"])
    for filename, sig in spec["source"].items():
        assert checked(root, spec["files"][filename], sig).name == filename
    checked(root / "meta", spec["index"], spec["index_sha256"])
    for key in [
        "benchmark",
        "ordered_command_hashes_sha256",
        "raw_audit",
        "raw_score",
        "readback",
    ]:
        assert HEX.fullmatch(spec[key])
    data = checked(root, spec["ledger"], spec["ledger_sha256"])
    rows = [json.loads(s) for s in data.read_text(encoding="ascii").splitlines()]
    assert [x["index"] for x in rows] == list(range(n))
    assert len({(x["house"], x["trajectory"]) for x in rows}) == n
    numbered = defaultdict(set)
    for entry in rows:
        assert type(entry["house"]) is int
        numbered[entry["house"]].add(entry["trajectory"])
    assert sorted(numbered) == spec["houses"]
    for keys in numbered.values():
        assert keys == {f"traj_{i}" for i in range(len(keys))}
    assert sorted(map(int, spec["trajectories"])) == spec["houses"]
    assert all(HEX.fullmatch(x) for x in spec["trajectories"].values())
    assert sum(x["steps"] for x in rows) == spec["actions"]
    assert sum(x["ever"] for x in rows) == spec["success"]
    assert max(x["max_arm_delta"] for x in rows) == spec["max_arm_increment"]
    assert (
        hashlib.sha256(
            "".join(x["command_sha"] for x in rows).encode("ascii")
        ).hexdigest()
        == spec["ordered_command_hashes_sha256"]
    )
    groups = defaultdict(list)
    for x in rows:
        assert type(x["steps"]) is int and 0 < x["steps"] <= cap
        assert type(x["end"]) is bool and x["end"] is x["ever"]
        if name in {"Open", "Close"}:
            cutoff = 0.15 if name == "Open" else 0.85
            assert type(x["terminal_reward"]) is float and math.isfinite(
                x["terminal_reward"]
            )
            assert (x["terminal_reward"] >= cutoff) == x["end"]
        assert x["end"] or x["steps"] == cap
        assert HEX.fullmatch(x["command_sha"]) and 0 <= x["max_arm_delta"] < 0.158002
        assert x["category"] and x["category"] != "OVERALL"
        assert x["jerk"] is None or 0 <= x["jerk"] and math.isfinite(x["jerk"])
        groups[x["category"]].append(x)
    groups["OVERALL"] = rows
    path = checked(root, spec["csv"], spec["csv_sha256"])
    lines = path.read_text(encoding="utf8").splitlines()
    assert lines[:4] == [
        "# policy_name: SurveyArm",
        "# run_path: " + name,
        "# dt: 0.1",
        "# max_steps: None",
    ]
    table = list(csv.DictReader(lines[4:]))
    assert len(table) == len(groups) and {x["category"] for x in table} == set(groups)
    for entry in table:
        recompute(entry, groups[entry["category"]])
    print(name, spec["success"], "/", n, spec["actions"], "actions")
    return path


def verify(root):
    checks = (root / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    covered = set()
    for line in checks:
        sig, key = line.split("  ", 1)
        assert key not in covered
        covered.add(key)
        checked(root, key, sig)
    assert {"runs.json", "SurveyArm.zip", "reproduce.py", "verify.py"}.issubset(covered)
    specs = json.loads((root / "runs.json").read_bytes())
    for spec in specs.values():
        assert {spec["ledger"], spec["csv"], "meta/" + spec["index"]} <= covered
        assert set(spec["files"].values()) <= covered
    files = [audit(root, k, v) for k, v in specs.items()]
    assert files
    with ZipFile(root / "SurveyArm.zip") as z:
        assert z.testzip() is None and sorted(z.namelist()) == sorted(
            p.name for p in files
        )
        for path in files:
            assert z.read(path.name) == path.read_bytes()
    print(
        "Verified",
        len(covered),
        "file digests and",
        sum(s["episodes"] for s in specs.values()),
        "episode summaries",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    argparse.ArgumentParser(description=__doc__).parse_args()
    verify(ROOT)
