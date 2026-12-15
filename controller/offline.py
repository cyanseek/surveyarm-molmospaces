"""An offline asset source for a standard MolmoSpaces v0.2.9 installation."""

import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path, PureWindowsPath

import zstandard
from molmospaces_resources import RemoteStorage, setup_resource_manager

INDEX_HASH = "bae22466ea5e8a0a23c7b193d4e41e576cb325a5ed01dc18e905df06448e52ce"
WITH_METADATA = "df9ddd75f61c4badfd3f79b3e8eddd4cbf2dc5b3d4727b446fcfd989d3a3269a"


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


class LocalArchive(RemoteStorage):
    def __init__(self, root, index):
        self.root = root.resolve()
        self.signature = digest(index)
        assert self.signature in (INDEX_HASH, WITH_METADATA)
        self.has_metadata = self.signature == WITH_METADATA
        self.entries = json.loads(index.read_bytes())
        assert len(self.entries) == (71 if self.has_metadata else 67)

    def __str__(self):
        return f"local:{self.root.as_posix()}:{self.signature}"

    def verified(self, rel):
        info = self.entries[rel.as_posix()]
        path = self.root / rel
        assert not path.is_symlink() and path.resolve().is_relative_to(self.root)
        assert path.stat().st_size == info["bytes"] and digest(path) == info["sha256"]
        return path

    def fetch_file(self, relative_path, filename, dest):
        assert filename in (
            "mjthor_resource_file_to_size_mb.json",
            "mjthor_resources_combined_meta.json.gz",
        )
        p = self.verified(relative_path / filename)
        shutil.copyfile(p, dest / filename)

    def stream_archive(self, relative_path, archive_name):
        rel = relative_path / archive_name
        return self.verified(rel).open("rb")


def audit(store):
    sizes = {}
    for name in sorted(store.entries):
        p = store.verified(Path(name))
        if not name.endswith(".tar.zst"):
            continue
        value = n = 0
        with (
            p.open("rb") as f,
            zstandard.ZstdDecompressor().stream_reader(f) as zs,
            tarfile.open(fileobj=zs, mode="r|") as tar,
        ):
            for info in tar:
                dest = Path(info.name)
                assert (info.isreg() or info.isdir()) and not dest.is_absolute()
                assert (
                    ".." not in dest.parts
                    and "\\" not in info.name
                    and os.name == "posix"
                    and not PureWindowsPath(info.name).drive
                )
                value += info.size
                n += 1
                assert value < 10 * 1024**3 and n < 500000
        sizes[name] = dict(members=n, bytes=value)
        if len(sizes) % 10 == 0:
            print("checked", len(sizes), flush=True)
    assert len(sizes) == (63 if store.has_metadata else 61)
    totals = {k: sum(f[k] for f in sizes.values()) for k in ("members", "bytes")}
    print(totals, flush=True)
    return dict(index=store.signature, raw=sizes, total=totals)


def mount(store, houses=()):
    from molmo_spaces import molmo_spaces_constants as ms

    assert ms._RESOURCE_MANAGER is None
    want = {"robots": ("franka_droid",), "objects": ("thor",), "scenes": ("ithor",)}
    if store.has_metadata:
        want["objects"] = ("thor", "objathor_metadata")
        assert ms.DATA_TYPE_TO_SOURCE_TO_VERSION["objects"]["objathor_metadata"] == "20260129"
    versions = {
        d: {s: ms.DATA_TYPE_TO_SOURCE_TO_VERSION[d][s] for s in srcs} for d, srcs in want.items()
    }
    # Narrow only storage to the required sources. Leave all version
    # assertions, task definitions, simulator and policy interfaces unchanged.
    manager = setup_resource_manager(
        store, symlink_dir=ms.ASSETS_DIR, versions=versions, cache_dir=ms.DATA_CACHE_DIR
    )
    ms._RESOURCE_MANAGER = manager
    assert ms.get_resource_manager() is manager
    if store.has_metadata:
        root = ms.ASSETS_DIR / "objects/objathor_metadata"
        for name, size in [
            ("clip_features.pkl", 811752854),
            ("objects_metadata.json.gz", 65200314),
        ]:
            assert (root / name).is_file() and (root / name).stat().st_size == size
    if houses:
        names = ["ithor_housegen_build_settings.json.tar.zst", "ithor_Textures.tar.zst"]
        names.extend(f"ithor_FloorPlan{int(i)}_physics.tar.zst" for i in houses)
        for i in range(0, len(names), 6):
            manager.install_packages("scenes", {"ithor": names[i : i + 6]})
        for h in houses:
            assert (ms.ASSETS_DIR / "scenes/ithor" / f"FloorPlan{int(h)}_physics.xml").is_file()
    print("assets", versions, "houses", list(houses), flush=True)
    return manager


def source():
    return LocalArchive(Path(os.environ["MS_ARCHIVES"]), Path(os.environ["MS_ARCHIVE_INDEX"]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions are required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "setup"))
    p.add_argument("--houses", nargs="*", type=int)
    p.add_argument("--log", type=Path, required=True)
    a = p.parse_args()
    stock = source()
    if a.action == "audit":
        assert not a.log.exists()
        report = audit(stock)
        with a.log.open("x", encoding="ascii") as f:
            f.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    else:
        report = json.loads(a.log.read_bytes())
        assert report["index"] == stock.signature
        mount(stock, a.houses)
