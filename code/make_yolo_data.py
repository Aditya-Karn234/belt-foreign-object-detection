"""YOLO-format data for the class-agnostic detector (docs/DECISIONS.md 2026-11-24, "Detector settings fixed").

Reads results/split_manifest.csv (kept frames) and results/cv_folds.csv. For each site writes under data_yolo/<site>/:
  labels_master/<site>_<frame:07d>.txt   one line per box "0 cx cy w h" (normalised), classes
                                          coal, gangue, foreign_object, unknown (all -> class 0)
  sets/<set>/images/<name>.jpg            symlink to the original frame
  sets/<set>/labels/<name>.txt            symlink to labels_master
  fold<k>.yaml, full.yaml
Sets: fold<k>_train (fold != k and k not in purged_for), fold<k>_val (fold == k), full_train (all kept
train + val), test (all kept test frames; primary_eval kept in results/yolo_frames.csv).
full.yaml uses full_train as its val set, so test is never touched during training.
Also writes results/yolo_frames.csv (site, split, frame, n_boxes, n_unknown, primary_eval, sets).

Checks (exit non-zero): every XML size equals the image size of its site; no unexpected label; no
degenerate box; box totals per class equal results/crop_index.csv for coal/gangue/foreign_object;
fold sets match cv_folds.csv; train and val sets of a fold are disjoint; test frames in no training set.
Read-only on the dataset. Runs in a PBS job (many small files).
"""
import csv
import hashlib
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
OUT = BASE / "data_yolo"
SIZE = {"guobei": (4096, 2168), "wangjialing": (1440, 1080)}
CLASSES = {"coal", "gangue", "foreign_object", "unknown"}
K = 5


def main():
    errors = []
    man = [r for r in csv.DictReader(open(BASE / "results/split_manifest.csv")) if r["status"] == "kept"]
    folds = {(r["site"], int(r["frame"])): r for r in csv.DictReader(open(BASE / "results/cv_folds.csv"))}
    for p in ("results/split_manifest.csv", "results/cv_folds.csv", "results/crop_index.csv"):
        print(p, "sha256", hashlib.sha256((BASE / p).read_bytes()).hexdigest())
    crop_counts = Counter()
    for r in csv.DictReader(open(BASE / "results/crop_index.csv")):
        crop_counts[(r["site"], r["split"], r["frame"], r["class"])] += 1
    kept_keys = {(r["site"], r["split"], r["frame"]) for r in man}
    crop_tot = Counter()
    for (s, sp, f, c), n in crop_counts.items():
        if (s, sp, f) in kept_keys:
            crop_tot[(s, c)] += n

    if OUT.exists():
        shutil.rmtree(OUT)
    frames_out, box_tot = [], Counter()
    for site in ("guobei", "wangjialing"):
        rows = [r for r in man if r["site"] == site]
        lm = OUT / site / "labels_master"
        lm.mkdir(parents=True)
        sets = defaultdict(list)
        W, H = SIZE[site]
        for r in rows:
            f = int(r["frame"])
            name = "%s_%07d" % (site, f)
            img = BASE / r["path"]
            root = ET.parse(img.parents[1] / "annotation" / (img.stem + ".xml")).getroot()
            sw, sh = int(root.findtext("size/width")), int(root.findtext("size/height"))
            if (sw, sh) != (W, H):
                errors.append("%s size %dx%d" % (name, sw, sh))
            lines, nu = [], 0
            for o in root.iter("object"):
                c = (o.findtext("name") or "").strip()
                if c not in CLASSES:
                    errors.append("%s unexpected label %r" % (name, c))
                    continue
                b = o.find("bndbox")
                x0, y0, x1, y1 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
                if x1 - x0 < 1 or y1 - y0 < 1:
                    errors.append("%s degenerate %s box" % (name, c))
                    continue
                box_tot[(site, c)] += 1
                nu += c == "unknown"
                lines.append("0 %.6f %.6f %.6f %.6f" % ((x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H))
            (lm / (name + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            member = []
            if r["split"] == "test":
                member.append("test")
            else:
                fr = folds.get((site, f))
                if fr is None:
                    errors.append("%s not in cv_folds" % name)
                    continue
                member.append("full_train")
                k_own = int(fr["fold"])
                purged = {int(x) for x in fr["purged_for"].split(";") if x}
                for k in range(K):
                    if k == k_own:
                        member.append("fold%d_val" % k)
                    elif k not in purged:
                        member.append("fold%d_train" % k)
            for s in member:
                sets[s].append((name, img))
            frames_out.append([site, r["split"], f, len(lines), nu, r["primary_eval"], ";".join(member)])

        for s, items in sets.items():
            d = OUT / site / "sets" / s
            (d / "images").mkdir(parents=True)
            (d / "labels").mkdir()
            for name, img in items:
                os.symlink(img, d / "images" / (name + img.suffix.lower()))
                os.symlink(lm / (name + ".txt"), d / "labels" / (name + ".txt"))
        for k in range(K):
            tr = {n for n, _ in sets["fold%d_train" % k]}
            va = {n for n, _ in sets["fold%d_val" % k]}
            if tr & va:
                errors.append("%s fold %d train/val overlap %d" % (site, k, len(tr & va)))
            exp_va = {"%s_%07d" % (site, f) for (s_, f), fr in folds.items() if s_ == site and int(fr["fold"]) == k}
            exp_tr = {"%s_%07d" % (site, f) for (s_, f), fr in folds.items() if s_ == site and int(fr["fold"]) != k
                      and str(k) not in fr["purged_for"].split(";")}
            if va != exp_va or tr != exp_tr:
                errors.append("%s fold %d sets differ from cv_folds.csv" % (site, k))
            (OUT / site / ("fold%d.yaml" % k)).write_text(
                "path: %s\ntrain: sets/fold%d_train/images\nval: sets/fold%d_val/images\nnames:\n  0: object\n"
                % (OUT / site, k, k))
        (OUT / site / "full.yaml").write_text(
            "path: %s\ntrain: sets/full_train/images\nval: sets/full_train/images\nnames:\n  0: object\n" % (OUT / site))
        test = {n for n, _ in sets["test"]}
        for s, items in sets.items():
            if s != "test" and test & {n for n, _ in items}:
                errors.append("%s test frames in %s" % (site, s))
        print("== %s" % site)
        for s in sorted(sets):
            n_box = sum(int(Path(lm / (n + ".txt")).read_text().count("\n")) for n, _ in sets[s])
            print("   %-12s frames %5d  boxes %7d" % (s, len(sets[s]), n_box))
        for c in sorted(CLASSES):
            print("   boxes %-15s %7d   (crop_index %s)" % (c, box_tot[(site, c)], crop_tot.get((site, c), "-")))
            if c != "unknown" and box_tot[(site, c)] != crop_tot[(site, c)]:
                errors.append("%s %s boxes %d != crop_index %d" % (site, c, box_tot[(site, c)], crop_tot[(site, c)]))

    with open(BASE / "results/yolo_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "split", "frame", "n_boxes", "n_unknown", "primary_eval", "sets"])
        w.writerows(frames_out)
    print("results/yolo_frames.csv rows", len(frames_out), "sha256",
          hashlib.sha256((BASE / "results/yolo_frames.csv").read_bytes()).hexdigest())
    if errors:
        print("FAILED:", *errors[:30], sep="\n  ")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
