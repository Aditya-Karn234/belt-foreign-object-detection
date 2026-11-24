"""Cross-validation folds, as fixed in docs/DECISIONS.md (2026-11-24, "Cross-validation layout fixed").

Reads results/split_manifest.csv (kept train + val frames) and results/copy_groups.csv.
Writes results/cv_folds.csv, one row per kept train/val frame:
  site, split, frame, group, scene_rank, fold, purged_for
where purged_for lists the held-out folds (e.g. "1;2") whose training set must exclude this frame.
Training set for held-out fold k = rows with fold != k and k not in purged_for.

Checks (exit non-zero on failure): every kept train/val frame appears once; no group spans folds;
no frame is purged for its own fold; fold sizes in groups differ by at most 1.
Light (CSV only); may run on the login node.
"""
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
K = 5
PURGE_GROUPS = {"guobei": 120}      # groups on each side, in group order
PURGE_FRAMES = {"wangjialing": 80}  # frames on each side of the block


def main():
    man = list(csv.DictReader(open(BASE / "results/split_manifest.csv")))
    grp = {(r["site"], int(r["frame"])): int(r["group"]) for r in csv.DictReader(open(BASE / "results/copy_groups.csv"))}
    for p in ("results/split_manifest.csv", "results/copy_groups.csv"):
        print(p, "sha256", hashlib.sha256((BASE / p).read_bytes()).hexdigest())
    out, errors = [], []
    for site in sorted({r["site"] for r in man}):
        kept = [r for r in man if r["site"] == site and r["status"] == "kept" and r["split"] in ("train", "val")]
        groups = defaultdict(list)
        for r in kept:
            key = (site, int(r["frame"]))
            if key not in grp:
                errors.append("kept frame without copy group: %s %s" % key)
                continue
            groups[grp[key]].append(r)
        order = sorted(groups)
        n = len(order)
        bounds = [round(n * k / K) for k in range(K + 1)]
        fold_of = {g: k for k in range(K) for g in order[bounds[k]:bounds[k + 1]]}
        rank = {g: i for i, g in enumerate(order)}
        purged = defaultdict(set)
        for k in range(K):
            block = order[bounds[k]:bounds[k + 1]]
            if site in PURGE_GROUPS:
                P = PURGE_GROUPS[site]
                near = order[max(0, bounds[k] - P):bounds[k]] + order[bounds[k + 1]:bounds[k + 1] + P]
            else:
                P = PURGE_FRAMES[site]
                f0 = min(block)
                f1 = max(int(r["frame"]) for g in block for r in groups[g])
                near = [g for g in order if fold_of[g] != k and (f0 - P <= g < f0 or f1 < g <= f1 + P)]
            for g in near:
                purged[g].add(k)
        sizes = Counter(fold_of.values())
        if max(sizes.values()) - min(sizes.values()) > 1:
            errors.append("%s fold sizes uneven: %s" % (site, dict(sizes)))
        for g in order:
            if fold_of[g] in purged[g]:
                errors.append("%s group %d purged for its own fold" % (site, g))
            for r in groups[g]:
                out.append([site, r["split"], int(r["frame"]), g, rank[g], fold_of[g],
                            ";".join(str(x) for x in sorted(purged[g]))])
        print("== %s: groups %d, frames %d" % (site, n, sum(len(v) for v in groups.values())))
        for k in range(K):
            fr = sum(len(groups[g]) for g in order if fold_of[g] == k)
            tr_g = [g for g in order if fold_of[g] != k and k not in purged[g]]
            print("   fold %d: groups %d, frames %d | training set: groups %d, frames %d, purged groups %d"
                  % (k, sizes[k], fr, len(tr_g), sum(len(groups[g]) for g in tr_g),
                     sum(1 for g in order if k in purged[g])))
    keys = Counter((o[0], o[2]) for o in out)
    dupes = [k for k, v in keys.items() if v > 1]
    if dupes:
        errors.append("frames assigned twice: %s" % dupes[:5])
    n_kept = sum(1 for r in man if r["status"] == "kept" and r["split"] in ("train", "val"))
    if len(out) != n_kept:
        errors.append("rows %d != kept train/val frames %d" % (len(out), n_kept))
    out.sort(key=lambda o: (o[0], o[2]))
    path = BASE / "results/cv_folds.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "split", "frame", "group", "scene_rank", "fold", "purged_for"])
        w.writerows(out)
    print("rows", len(out), "->", path, "sha256", hashlib.sha256(path.read_bytes()).hexdigest())
    if errors:
        print("FAILED:", *errors[:20], sep="\n  ")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
