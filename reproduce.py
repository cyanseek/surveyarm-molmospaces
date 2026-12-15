"""Verify the original archives and materialize the exact scored benchmark JSON."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent
R2 = "https://pub-3555e9bb2d304fab9c6c79819e48aa40.r2.dev/"
PREFIX = "benchmarks/molmospaces-bench-v1/20260408/molmospaces-bench-v1_"
V2 = "benchmarks/molmospaces-bench-v2/20260415/molmospaces-bench-v2_"
PACKAGES = {
    "procthor-10k": (
        139396582,
        "149da70fcf40fc9b2ec01cb0289deae49e2da337c3b068307eb6ed0e9ee2b267",
    ),
    "ithor": (
        4473638,
        "81f288c1bb0f9a6e36ae4be74ed0d6ce465b5fdf8eaf38600c4157ac5a3bac5f",
    ),
    "procthor-": (
        89026516,
        "247f7d9536ad114b6a1428fc3f9e4ff4ffdc37bbb3c7b7e8c8041497a50d78ba",
    ),
}
SPLITS = {
    "Open": ("ithor", "ithor/FrankaOpenDataGenConfig"),
    "Close": ("ithor", "ithor/FrankaCloseDataGenConfig"),
    "Pick": ("procthor-", "procthor-10k/FrankaPickDroidMiniBench"),
    "Pick15": (
        "procthor-10k",
        "procthor-10k/FrankaPickDroidMiniBench/FrankaPickDroidMiniBench_json_benchmark_20251231",
    ),
    "Place": ("procthor-", "procthor-10k/FrankaPickandPlaceDroidMiniBench"),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(root, key):
    p = root / key
    assert (
        not p.is_symlink() and p.resolve().is_relative_to(root.resolve()) and p != root
    )
    return p


def obtain(directory, key, size, digest, download):
    dst = checked(directory, key)
    if not dst.exists():
        if not download:
            raise FileNotFoundError(
                f"Missing {dst}. Supply the file or enable --download."
            )
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = R2 + urllib.parse.quote(key, safe="/")
        for attempt in range(3):
            try:
                with tempfile.TemporaryDirectory(dir=dst.parent) as d:
                    tmp = Path(d) / "package"
                    print("Fetching", key, size, flush=True)
                    with (
                        urllib.request.urlopen(url, timeout=180) as source,
                        tmp.open("xb") as out,
                    ):
                        left = size
                        while data := source.read(min(left + 1, 2**20)):
                            left -= len(data)
                            if left < 0:
                                raise ValueError(f"Unexpected file size for {key}")
                            out.write(data)
                    assert left == 0 and sha(tmp) == digest, key
                    os.link(tmp, dst)
                    break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))
    assert dst.stat().st_size == size and sha(dst) == digest, key
    return dst


def materialize(root, name, spec, download=False):
    import zstandard

    package, prefix = SPLITS[name]
    size, digest = PACKAGES[package]
    archive_key = (V2 if name == "Pick15" else PREFIX) + package + ".tar.zst"
    src = obtain(root, archive_key, size, digest, download)
    dst = checked(root, f"tasks/{name}/benchmark.json")
    if not dst.exists():
        matches = []
        with (
            src.open("rb") as f,
            zstandard.ZstdDecompressor().stream_reader(f) as plain,
            tarfile.open(fileobj=plain, mode="r|") as archive,
        ):
            for m in archive:
                if m.name.startswith(prefix + "/") and m.name.endswith(
                    "/benchmark.json"
                ):
                    assert m.isreg() and 0 < m.size < 48000000
                    matches.append(archive.extractfile(m).read())
        # The published v2 archive contains three copies at the same path.
        # All three must be present and byte-identical.
        if name == "Pick15":
            assert len(matches) == 3 and all(t == matches[0] for t in matches)
        else:
            assert len(matches) == 1
        raw = matches[0]
        assert hashlib.sha256(raw).hexdigest() == spec["benchmark"]
        assert len(json.loads(raw)) == spec["episodes"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as out:
            out.write(raw)
    assert sha(dst) == spec["benchmark"]
    return dst.parent


def stage(name, spec, root):
    dst = checked(root, f"drivers/{name}")
    dst.mkdir(parents=True, exist_ok=True)
    for filename, sig in spec["source"].items():
        src = checked(BASE, spec["files"][filename])
        assert src.name == filename and sha(src) == sig
        target = checked(dst, filename)
        if not target.exists():
            with target.open("xb") as out, src.open("rb") as inp:
                shutil.copyfileobj(inp, out)
        assert sha(target) == sig
    assert {x.name for x in dst.glob("*.py")} == set(spec["source"])
    return dst


def run(args, spec):
    root = args.work.resolve()
    root.mkdir(parents=True, exist_ok=True)
    name = args.suite
    driver = stage(name, spec, root)
    tasks = materialize(root, name, spec, args.download)
    meta = BASE / "meta"
    asset_list = meta / spec["index"]
    assert sha(asset_list) == spec["index_sha256"]
    inventory = json.loads(asset_list.read_bytes())
    archives = args.archives.resolve() if args.archives else root / "assets"
    for key, row in inventory.items():
        obtain(archives, key, row["bytes"], row["sha256"], args.download)
    print(
        "Verified",
        len(inventory),
        "asset files and",
        spec["episodes"],
        "episodes",
        flush=True,
    )
    src = args.source.resolve()
    cache = root / ("table" if name in {"Pick", "Place", "Pick15"} else "doors")
    settings = {
        "MTAG": src,
        "MS_ARCHIVES": archives,
        "MS_PROC_ARCHIVES": archives,
        "MS_ARCHIVE_INDEX": asset_list,
        "MLSPACES_ASSETS_DIR": cache / "share",
        "MLSPACES_CACHE_DIR": cache / "store",
        "MLSPACES_DOWNLOAD_EXTRACT_ALL_SCENES_OBJECTS_GRASPS": "False",
        "MLSPACES_SINGLE_THREAD_PROCS": "False",
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "EGL_PLATFORM": "surfaceless",
        "PYNPUT_BACKEND": "dummy",
        "WANDB_MODE": "disabled",
        "HF_HUB_OFFLINE": "1",
        "MALLOC_ARENA_MAX": "2",
    }
    for key in ("MLSPACES_ASSETS_DIR", "MLSPACES_CACHE_DIR"):
        settings[key].mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for key in (
        "MS_DEV_CAMERA",
        "MS_INITIAL_SCAN_ONLY",
        "XR",
        "PYTHONPATH",
        "PYTHONHOME",
    ):
        env.pop(key, None)
    for key in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "NUMBA", "LP", "RAYON"):
        env[key + "_NUM_THREADS"] = "1"
    env.update({k: str(v) for k, v in settings.items()})
    python = [sys.executable, "-I", "-B", "-u"]
    precheck = """
import sys, argparse
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import session
a=argparse.Namespace(benchmark=Path(sys.argv[2]),meta=Path(sys.argv[3]),
                     score=True,record_open=False,workers=4)
print('Upstream',session.inventory(a.meta))
name,_,rows,houses=session.selection(a)
print(name,len(rows),len(houses))
"""
    subprocess.run(python + ["-c", precheck, driver, tasks, meta], env=env, check=True)
    if args.run:
        args.run.parent.mkdir(parents=True, exist_ok=True)
        if args.run.exists():
            raise FileExistsError(args.run)
        subprocess.run(
            python
            + [
                driver / "session.py",
                tasks,
                meta,
                args.run,
                "--workers",
                "4",
                "--score",
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    specs = json.loads((BASE / "runs.json").read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=list(specs))
    parser.add_argument(
        "work", type=Path, help="Scratch directory for inputs and caches"
    )
    parser.add_argument(
        "--source", type=Path, required=True, help="Pinned MolmoSpaces checkout"
    )
    parser.add_argument(
        "--archives", type=Path, help="Existing asset tree rooted at R2 paths"
    )
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing archives from R2"
    )
    parser.add_argument(
        "--run", type=Path, help="Start evaluation in a new results directory"
    )
    args = parser.parse_args()
    run(args, specs[args.suite])
