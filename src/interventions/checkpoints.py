"""Fetch public checkpoints after recording immutable revisions and file digests."""

import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
ARCHIVE = Path(__file__).resolve().parents[2] / "results" / "prompt_batches"
PY_STEPS = [
    0,
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    *range(1000, 10000, 1000),
    *range(10000, 140000, 10000),
    143000,
]


def check(cond, msg):
    if not cond:
        raise ValueError(str(msg))


def fetch(url, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.part")
    subprocess.run(
        [
            "curl",
            "-fLsS",
            "--connect-timeout",
            "12",
            "--max-time",
            "240",
            "--retry",
            "4",
            "--retry-delay",
            "2",
            url,
            "-o",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(path)


def verify(p, r):
    check(p.stat().st_size == r["size"], p)
    if "lfs" in r:
        with p.open("rb") as f:
            check(hashlib.file_digest(f, "sha256").hexdigest() == r["lfs"]["sha256"], p)
    else:
        check(
            hashlib.sha1(f"blob {r['size']}\0".encode() + p.read_bytes()).hexdigest()
            == r["blobId"],
            p,
        )


def repo_tag(name):
    size, seed, *step = name.split("-")
    return "EleutherAI/pythia-" + size + ("" if seed == "1234" else "-seed" + seed), "step" + (
        step[0] if step else "143000"
    )


def obtain(name, phase=None):
    repo, _ = repo_tag(name)
    index = ROOT / "meta" / f"{name}.json"
    source = ARCHIVE.parent / "landmark_selections" if phase == "landmarks" else ARCHIVE
    expected = json.loads((source / "checkpoints.json").read_text())[name]
    index.parent.mkdir(parents=True, exist_ok=True)
    if not index.exists():
        index.write_text(json.dumps(expected) + "\n")
    meta = json.loads(index.read_text())
    check(meta == expected and meta["id"] == repo and len(meta["sha"]) == 40, repo)
    paths = {r["rfilename"]: r for r in meta["siblings"]}
    files = ["config.json", "pytorch_model.bin"]
    if name == "70m-1234-0":
        files += ["tokenizer.json"]
    for f in files:
        p = ROOT / "cache" / name / f
        if not p.exists() or p.stat().st_size != paths[f]["size"]:
            check(shutil.disk_usage(ROOT).free > paths[f]["size"] + 26_000_000_000, "low disk")
            fetch(f"https://huggingface.co/{repo}/resolve/{meta['sha']}/{f}", p)
        verify(p, paths[f])
    print("checked", name, flush=True)
    return name


def jobs(phase):
    if phase == "landmarks":
        return sorted(json.loads((ARCHIVE.parent / "landmark_selections/checkpoints.json").read_text()))
    if phase == "py":
        return [
            f"{s}m-1234-{i}" if i != 143000 else f"{s}m-1234"
            for i in PY_STEPS
            for s in [70, 160, 410]
        ]
    raise ValueError(phase)


if __name__ == "__main__":
    failed = []
    for phase in sys.argv[1:]:
        with cf.ThreadPoolExecutor(5) as pool:
            runs = {pool.submit(obtain, key, phase): key for key in jobs(phase)}
            for fut in cf.as_completed(runs):
                if fut.exception():
                    print("FAILED", runs[fut], fut.exception(), flush=True)
                    failed.append(runs[fut])
    check(not failed, failed)
