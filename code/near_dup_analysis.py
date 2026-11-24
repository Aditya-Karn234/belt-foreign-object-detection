"""Full near-duplicate analysis of object_detection frames, following job 30309 (which found
cross-split duplicates but printed only partial pair lists). Read-only on the dataset.

Writes:
  results/frame_hashes.csv   one row per manifest frame: site, split, frame, status, md5, phash (hex)
  results/frame_nearest.csv  per frame: nearest frame in each *other* split of the same site,
                             with its phash distance, and whether the MD5 matches exactly
  results/dup_montages/      side-by-side pairs sampled at cross-split distances 0..20, for the
                             visual check of where "same scene" ends
Prints calibration distributions: phash distance of frames 1 apart (same scene) and of random
far-apart pairs within one split (gap > 300 frames), per site, next to the cross-split nearest
distances. Runs in env (Python 3.6) with NCPUS workers.
"""
import csv
import hashlib
import os
import random
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
OUT = BASE / "results"
MONT = OUT / "dup_montages"
SPLITS = ["train", "val", "test"]
SAMPLE_DISTANCES = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
PER_BIN = 3
rng = random.Random(20261124)


def hashes(row):
    p = BASE / row["path"]
    with open(str(p), "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    ph = str(imagehash.phash(Image.open(str(p))))
    return row["site"], row["split"], int(row["frame"]), row["status"], row["path"], md5, ph


def popcount64(a):
    a = a.astype(np.uint64)
    c = np.zeros(a.shape, dtype=np.uint8)
    for _ in range(64):
        c += (a & np.uint64(1)).astype(np.uint8)
        a = a >> np.uint64(1)
    return c


def hist(values):
    c = Counter(min(v, 30) for v in values)
    return " ".join("%d:%d" % (k, c[k]) for k in sorted(c))


def montage(site, a, b, d, tag):
    ims = [Image.open(str(BASE / x[4])).convert("RGB") for x in (a, b)]
    ims = [im.resize((640, int(im.height * 640 / im.width))) for im in ims]
    out = Image.new("RGB", (1290, max(im.height for im in ims)), "white")
    out.paste(ims[0], (0, 0))
    out.paste(ims[1], (650, 0))
    name = "%s_d%02d_%s_%s%d_%s%d.jpg" % (site, d, tag, a[1], a[2], b[1], b[2])
    out.save(str(MONT / name), quality=85)


def main():
    with open(str(OUT / "split_manifest.csv")) as fh:
        rows = list(csv.DictReader(fh))
    with Pool(int(os.environ.get("NCPUS", "1"))) as pool:
        res = pool.map(hashes, rows, chunksize=16)
    res.sort(key=lambda r: (r[0], SPLITS.index(r[1]), r[2]))
    with open(str(OUT / "frame_hashes.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "split", "frame", "status", "path", "md5", "phash"])
        w.writerows(res)
    print("frame_hashes.csv rows:", len(res))

    MONT.mkdir(exist_ok=True)
    near_rows = []
    for site in sorted({r[0] for r in res}):
        sr = [r for r in res if r[0] == site]
        by_split = {s: [r for r in sr if r[1] == s] for s in SPLITS}
        H = {s: np.array([int(r[6], 16) for r in by_split[s]], dtype=np.uint64) for s in SPLITS}
        print("\n==", site)

        # Calibration: same scene (adjacent frames) vs different scene (far apart, same split).
        by_frame = {r[2]: r for r in sr}
        adj = [bin(int(by_frame[f][6], 16) ^ int(by_frame[f + 1][6], 16)).count("1")
               for f in sorted(by_frame) if f + 1 in by_frame and by_frame[f][1] == by_frame[f + 1][1]]
        far = []
        for s in SPLITS:
            fs = [r for r in by_split[s]]
            for _ in range(2000):
                a, b = rng.sample(fs, 2)
                if abs(a[2] - b[2]) > 300:
                    far.append(bin(int(a[6], 16) ^ int(b[6], 16)).count("1"))
        print("  calibration, adjacent frames (n=%d) distance histogram: %s" % (len(adj), hist(adj)))
        print("  calibration, same-split pairs > 300 frames apart (n=%d): %s" % (len(far), hist(far)))
        print("  (bins capped at 30)")

        md5_split = defaultdict(set)
        for r in sr:
            md5_split[r[5]].add(r[1])

        for s in SPLITS:
            for t in SPLITS:
                if s == t:
                    continue
                dists = []
                for i, r in enumerate(by_split[s]):
                    d = popcount64(np.bitwise_xor(H[t], np.uint64(int(r[6], 16))))
                    j = int(d.argmin())
                    nb = by_split[t][j]
                    dists.append(int(d[j]))
                    near_rows.append([site, s, r[2], r[3], t, nb[2], nb[3], int(d[j]), int(r[5] == nb[5]),
                                      int(t in md5_split[r[5]])])
                print("  %s frames: nearest %s frame distance histogram: %s" % (s, t, hist(dists)))

        # Montages: sample cross-split nearest pairs at each distance (train vs val/test, val vs test).
        for s, t in (("val", "train"), ("test", "train"), ("test", "val")):
            pool_by_d = defaultdict(list)
            for nr in near_rows:
                if nr[0] == site and nr[1] == s and nr[4] == t:
                    pool_by_d[nr[7]].append(nr)
            for d in SAMPLE_DISTANCES:
                for nr in rng.sample(pool_by_d[d], min(PER_BIN, len(pool_by_d[d]))):
                    a = by_frame[nr[2]]
                    b = by_frame[nr[5]]
                    montage(site, a, b, d, "%s-vs-%s" % (s, t))

    with open(str(OUT / "frame_nearest.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "split", "frame", "status", "other_split", "nearest_frame", "nearest_status",
                    "phash_distance", "nearest_md5_equal", "any_md5_copy_in_other_split"])
        w.writerows(near_rows)
    print("\nframe_nearest.csv rows:", len(near_rows))
    print("montages:", len(list(MONT.glob("*.jpg"))))
    print("done")


if __name__ == "__main__":
    main()
