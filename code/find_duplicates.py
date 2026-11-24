"""Deduplication of the released detection splits, as decided in docs/DECISIONS.md (2026-11-24:
"Deduplication rule C adopted" and "Near-copies within splits; grouped cross-validation; two test
reports"). Writes:

  results/duplicate_frames.csv  one row per affected frame, read by code/make_manifest.py:
      reason copy_of_test / copy_of_train / within_split_copy -> status dropped_duplicate
      reason test_near_copy                                   -> stays kept, primary_eval = 0
  results/copy_groups.csv       copy-group id for every kept train and val frame (for grouped CV folds)

Copy definition: phash distance <= 2 (results/frame_hashes.csv), or a shared annotated box
(coal, gangue, foreign_object) with the same class and exact coordinates (read from the XML).
Only frames outside the 720|721 buffer take part. The buffer is read from code/make_manifest.py.

Order:
  1. train frame that copies a test frame                      -> copy_of_test
  2. val frame that copies a remaining train frame or a test frame -> copy_of_train / copy_of_test
  3. val: copy groups among remaining val frames; all but the lowest frame -> within_split_copy
  4. test: copy groups among test frames; all but the lowest frame -> test_near_copy (not dropped)
  5. copy groups over remaining train + val frames -> copy_groups.csv (group id = lowest frame)
Runs in env311 (numpy >= 2 for bitwise_count).
"""
import csv
import hashlib
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
TARGET = {"coal", "gangue", "foreign_object"}
T = 2
SPLITS = ("train", "val", "test")

src = (BASE / "code/make_manifest.py").read_text()
ns = {"BASE": BASE}
exec("from pathlib import Path\n" + src[src.index("SITES = {"):src.index("PAT = ")], ns)
BUFFER = {site: drop for site, (_, _, drop) in ns["SITES"].items()}

# Frames with misaligned labels (results/label_alignment.csv, verdict suspect) are dropped from the
# manifest and excluded from copy groups; their mismatched boxes would chain unrelated scenes.
MISALIGNED = set()
if (BASE / "results/label_alignment.csv").exists():
    MISALIGNED = {(r["site"], int(r["frame"])) for r in csv.DictReader(open(BASE / "results/label_alignment.csv"))
                  if r["verdict"] == "suspect"}


def boxes_of(img_rel):
    p = BASE / img_rel
    out = set()
    for o in ET.parse(p.parents[1] / "annotation" / (p.stem + ".xml")).getroot().iter("object"):
        n = (o.findtext("name") or "").strip()
        if n in TARGET:
            b = o.find("bndbox")
            out.add((n,) + tuple(b.findtext(k).strip() for k in ("xmin", "ymin", "xmax", "ymax")))
    return out


class Site:
    def __init__(self, rows):
        self._cache = {}
        self.frames = [int(r["frame"]) for r in rows]
        self.split = {int(r["frame"]): r["split"] for r in rows}
        self.h = {int(r["frame"]): np.uint64(int(r["phash"], 16)) for r in rows}
        self.boxes = {int(r["frame"]): boxes_of(r["path"]) for r in rows}
        self.owner = defaultdict(set)
        for f, bs in self.boxes.items():
            for b in bs:
                self.owner[b].add(f)

    def dist(self, a, b):
        return int(np.bitwise_count(self.h[a] ^ self.h[b]))

    _cache = {}

    def _pool(self, pool):
        key = (id(pool), len(pool))
        if key not in self._cache:
            self._cache[key] = (pool, np.array([self.h[g] for g in pool], dtype=np.uint64), set(pool))
        return self._cache[key][1:]

    def partners(self, f, pool):
        """Frames in `pool` (sorted list) that are copies of f: [(frame, distance, shared boxes)]."""
        if not pool:
            return []
        arr, poolset = self._pool(pool)
        d = np.bitwise_count(np.bitwise_xor(arr, self.h[f]))
        hit = {pool[j]: int(d[j]) for j in np.nonzero(d <= T)[0]}
        shared = Counter(g for b in self.boxes[f] for g in self.owner[b] if g in poolset and g != f)
        return [(g, hit.get(g, self.dist(f, g)), shared.get(g, 0))
                for g in sorted((set(hit) | set(shared)) - {f})]

    def groups(self, pool):
        """Connected copy groups within `pool`. Returns {frame: lowest frame of its group}."""
        parent = {f: f for f in pool}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for f in pool:
            for g, _, _ in self.partners(f, pool):
                ra, rb = find(f), find(g)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
        return {f: find(f) for f in pool}


def main():
    hp = BASE / "results/frame_hashes.csv"
    rows = list(csv.DictReader(open(hp)))
    print("frame_hashes.csv sha256", hashlib.sha256(hp.read_bytes()).hexdigest())
    out, groups_out = [], []
    for site in sorted({r["site"] for r in rows}):
        S = Site([r for r in rows if r["site"] == site and int(r["frame"]) not in BUFFER[site]])
        by = {s: sorted(f for f in S.frames if S.split[f] == s) for s in SPLITS}
        dropped = set()

        for f in by["train"]:                                            # rule 1
            p = S.partners(f, by["test"])
            if p:
                dropped.add(f)
                out.append([site, "train", f, "copy_of_test", "test", *p[0], len(p)])
        train_left = [f for f in by["train"] if f not in dropped]
        for f in by["val"]:                                              # rule 2
            for pool, other, reason in ((train_left, "train", "copy_of_train"), (by["test"], "test", "copy_of_test")):
                p = S.partners(f, pool)
                if p:
                    dropped.add(f)
                    out.append([site, "val", f, reason, other, *p[0], len(p)])
                    break
        val_left = [f for f in by["val"] if f not in dropped]
        root = S.groups(val_left)                                        # rule 3
        for f in val_left:
            if root[f] != f:
                dropped.add(f)
                out.append([site, "val", f, "within_split_copy", "val", root[f], S.dist(f, root[f]),
                            len(S.boxes[f] & S.boxes[root[f]]), ""])
        root = S.groups(by["test"])                                      # rule 4
        for f in by["test"]:
            if root[f] != f:
                out.append([site, "test", f, "test_near_copy", "test", root[f], S.dist(f, root[f]),
                            len(S.boxes[f] & S.boxes[root[f]]), ""])
        pool = sorted(f for f in by["train"] + by["val"] if f not in dropped and (site, f) not in MISALIGNED)   # rule 5
        root = S.groups(pool)
        sizes = Counter(root.values())
        for f in pool:
            groups_out.append([site, S.split[f], f, root[f], sizes[root[f]]])
        multi = [g for g, n in sizes.items() if n > 1]
        span = sum(1 for g in multi if len({S.split[f] for f in pool if root[f] == g}) > 1)
        print("%s: train+val kept frames %d, copy groups %d, groups with >1 frame %d, spanning train and val %d"
              % (site, len(pool), len(sizes), len(multi), span))

    out.sort(key=lambda x: (x[0], SPLITS.index(x[1]), int(x[2])))
    p1 = BASE / "results/duplicate_frames.csv"
    with open(p1, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "split", "frame", "reason", "partner_split", "partner_frame",
                    "phash_distance", "shared_boxes", "n_partners"])
        w.writerows(out)
    p2 = BASE / "results/copy_groups.csv"
    with open(p2, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "split", "frame", "group", "group_size"])
        w.writerows(groups_out)
    for k, v in sorted(Counter((o[0], o[1], o[3]) for o in out).items()):
        print(k, v)
    for p in (p1, p2):
        print(p.name, "sha256", hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    sys.exit(main())
