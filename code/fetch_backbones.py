"""Download the pretrained embedding backbones (docs/DECISIONS.md 2026-11-24, "Embedding model plan") on the LOGIN
node (compute nodes have no DNS) into weights/backbones/<timm name>/, and write results/backbone_lock.csv with the
HuggingFace commit, file size and SHA-256 of every file. No token is read; telemetry is off.

    env311/bin/python code/fetch_backbones.py            download at the pinned commits (or HEAD if not yet locked)
    env311/bin/python code/fetch_backbones.py --verify   recompute SHA-256 against results/backbone_lock.csv
"""
import csv
import hashlib
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HOME"] = str(BASE / "weights/hf_cache")

NAMES = ["vit_small_patch14_dinov2.lvd142m", "resnet50.a1_in1k", "convnext_tiny.fb_in1k"]
FILES = ["model.safetensors", "config.json"]
OUT = BASE / "weights/backbones"
LOCK = BASE / "results/backbone_lock.csv"
FIELDS = ["model", "repo", "commit", "file", "bytes", "sha256"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    locked = list(csv.DictReader(open(LOCK))) if LOCK.exists() else []
    if "--verify" in sys.argv:
        if len(locked) != len(NAMES) * len(FILES):
            sys.exit("lock file incomplete")
        for r in locked:
            p = OUT / r["model"] / r["file"]
            ok = p.exists() and p.stat().st_size == int(r["bytes"]) and sha(p) == r["sha256"]
            print("OK " if ok else "BAD", r["model"], r["file"])
            if not ok:
                sys.exit(1)
        return
    from huggingface_hub import HfApi, hf_hub_download
    rows = []
    for n in NAMES:
        repo = "timm/" + n
        commit = next((r["commit"] for r in locked if r["model"] == n), None) or HfApi(token=False).model_info(repo).sha
        for f in FILES:
            hf_hub_download(repo, f, revision=commit, local_dir=str(OUT / n), token=False)
            p = OUT / n / f
            rows.append(dict(model=n, repo=repo, commit=commit, file=f, bytes=p.stat().st_size, sha256=sha(p)))
            print(rows[-1], flush=True)
    if locked and {(r["model"], r["file"], r["sha256"]) for r in locked} != {(r["model"], r["file"], r["sha256"]) for r in rows}:
        sys.exit("downloaded files differ from the lock file; lock file not changed")
    with open(LOCK, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
