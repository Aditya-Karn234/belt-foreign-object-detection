"""Whole-set duplicate check of object_detection frames listed in results/split_manifest.csv
(all rows, kept and dropped_buffer). Earlier leakage checks covered only split boundaries; this
covers every frame pair within each site.

Reports, per site:
  - byte-identical frames (MD5), within and across splits;
  - near-duplicate frame pairs across splits by perceptual hash (phash) Hamming distance,
    counted at several thresholds; pairs at distance <= LIST_MAX are listed in full.
Read-only. Runs in env (Python 3.6). Uses NCPUS workers.
"""
import csv
import hashlib
import os
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
THRESHOLDS = [0, 2, 4, 6, 8, 10]
LIST_MAX = 4


def hashes(row):
    p = BASE / row["path"]
    with open(str(p), "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    ph = imagehash.phash(Image.open(str(p)))
    bits = int(str(ph), 16)
    return row["site"], row["split"], int(row["frame"]), row["status"], md5, bits


def popcount64(a):
    a = a.astype(np.uint64)
    c = np.zeros(a.shape, dtype=np.uint8)
    for _ in range(64):
        c += (a & np.uint64(1)).astype(np.uint8)
        a = a >> np.uint64(1)
    return c


def main():
    with open(str(BASE / "results/split_manifest.csv")) as fh:
        rows = list(csv.DictReader(fh))
    with Pool(int(os.environ.get("NCPUS", "1"))) as pool:
        res = pool.map(hashes, rows, chunksize=16)

    for site in sorted({r[0] for r in res}):
        sr = [r for r in res if r[0] == site]
        print("==", site, "frames", len(sr))

        by_md5 = defaultdict(list)
        for _, split, frame, status, md5, _ in sr:
            by_md5[md5].append((split, frame, status))
        groups = [g for g in by_md5.values() if len(g) > 1]
        cross = [g for g in groups if len({s for s, _, _ in g}) > 1]
        print("  byte-identical groups:", len(groups), "of which span splits:", len(cross))
        for g in groups[:50]:
            print("    ", sorted(g))

        splits = ["train", "val", "test"]
        H = {s: np.array([r[5] for r in sr if r[1] == s], dtype=np.uint64) for s in splits}
        F = {s: [(r[2], r[3]) for r in sr if r[1] == s] for s in splits}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            counts = {t: 0 for t in THRESHOLDS}
            listed = []
            min_d = 64
            for i, h in enumerate(H[a]):
                d = popcount64(np.bitwise_xor(H[b], h))
                min_d = min(min_d, int(d.min()))
                for t in THRESHOLDS:
                    counts[t] += int((d <= t).sum())
                for j in np.nonzero(d <= LIST_MAX)[0]:
                    listed.append((int(d[j]), F[a][i], F[b][j]))
            print("  %s x %s: min phash distance %d; pairs at distance <= t: %s"
                  % (a, b, min_d, ", ".join("%d:%d" % (t, counts[t]) for t in THRESHOLDS)))
            for d, fa, fb in sorted(listed)[:200]:
                print("     d=%d %s frame %d (%s) ~ %s frame %d (%s)" % (d, a, fa[0], fa[1], b, fb[0], fb[1]))
    print("done")


if __name__ == "__main__":
    main()
