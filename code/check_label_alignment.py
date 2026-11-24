"""Scan all detection frames for image/annotation misalignment: an XML whose boxes belong to a
different image. Found on Guobei frame 3706 (its boxes match image 3286; PROGRESS.md 2026-11-24).

Method: group frames by their complete box set (every object incl. unknown, exact class and
coordinates; frames with no boxes are skipped). Frames sharing a box set should show the same
scene. Within each group, cluster the images by phash (distance <= CLUSTER_T, single linkage).
If a group has more than one image cluster, the labels fit at most one of them:
  - the largest cluster is taken as correctly paired ("consistent");
  - frames in smaller clusters are "suspect" (labels likely from another image);
  - if the largest clusters tie, all their frames are "ambiguous".
Frames with a unique box set cannot be checked this way; the count of such frames is reported.

Writes results/label_alignment.csv (one row per frame in a multi-cluster group).
Read-only on the dataset. Runs in env311.
"""
import csv
import hashlib
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
CLUSTER_T = 10   # same-scene copies observed at <= 2; different scenes mostly >= 14 (calibration, job 30312)


def boxset(img_rel):
    p = BASE / img_rel
    s = []
    for o in ET.parse(p.parents[1] / "annotation" / (p.stem + ".xml")).getroot().iter("object"):
        b = o.find("bndbox")
        s.append(((o.findtext("name") or "").strip(),) + tuple(b.findtext(k).strip() for k in ("xmin", "ymin", "xmax", "ymax")))
    return frozenset(s)


def clusters(frames, H):
    parent = {f: f for f in frames}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, a in enumerate(frames):
        for b in frames[i + 1:]:
            if int(np.bitwise_count(np.uint64(H[a] ^ H[b]))) <= CLUSTER_T:
                parent[find(a)] = find(b)
    out = defaultdict(list)
    for f in frames:
        out[find(f)].append(f)
    return sorted(out.values(), key=lambda c: (-len(c), min(c)))


def main():
    rows = list(csv.DictReader(open(BASE / "results/frame_hashes.csv")))
    man = {(r["site"], int(r["frame"])): r for r in csv.DictReader(open(BASE / "results/split_manifest.csv"))}
    print("manifest sha256", hashlib.sha256((BASE / "results/split_manifest.csv").read_bytes()).hexdigest())
    out = []
    for site in sorted({r["site"] for r in rows}):
        sr = [r for r in rows if r["site"] == site]
        H = {int(r["frame"]): int(r["phash"], 16) for r in sr}
        groups = defaultdict(list)
        empty = 0
        for r in sr:
            bs = boxset(r["path"])
            if bs:
                groups[bs].append(int(r["frame"]))
            else:
                empty += 1
        unique = sum(1 for v in groups.values() if len(v) == 1)
        shared = [v for v in groups.values() if len(v) > 1]
        multi = 0
        for frames in shared:
            cl = clusters(sorted(frames), H)
            if len(cl) == 1:
                continue
            multi += 1
            tie = len(cl) > 1 and len(cl[0]) == len(cl[1])
            ref = min(cl[0])
            for k, c in enumerate(cl):
                if tie and len(c) == len(cl[0]):
                    verdict = "ambiguous"
                elif k == 0:
                    verdict = "consistent"
                else:
                    verdict = "suspect"
                for f in sorted(c):
                    m = man[(site, f)]
                    out.append([site, m["split"], f, m["status"], m["primary_eval"], len(frames), len(cl), k,
                                len(c), verdict, ref, int(np.bitwise_count(np.uint64(H[f] ^ H[ref])))])
        print("== %s: frames %d, no boxes %d, unique box set %d, shared box set groups %d (frames %d), groups with >1 image cluster %d"
              % (site, len(sr), empty, unique, len(shared), sum(len(v) for v in shared), multi))
        c = Counter((o[1], o[3], o[9]) for o in out if o[0] == site)
        for k in sorted(c):
            print("   ", k, c[k])
    path = BASE / "results/label_alignment.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "split", "frame", "status", "primary_eval", "boxset_group_frames", "n_image_clusters",
                    "cluster_rank", "cluster_size", "verdict", "reference_frame", "phash_to_reference"])
        w.writerows(out)
    print("rows", len(out), "->", path, "sha256", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
