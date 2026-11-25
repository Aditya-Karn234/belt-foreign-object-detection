"""Index the out-of-fold detections that become classifier crops (docs/DECISIONS.md 2026-11-24 "Detector settings
fixed" item 5, "Rule B fixed"; 2026-11-25 fragments). No pixels are read; code/embed_crops.py cuts the crops.

    env311/bin/python code/mine_crops.py --site guobei --suffix ""        (1280 detectors)
    env311/bin/python code/mine_crops.py --site guobei --suffix _1920     (1920 detectors)

For each held-out fold k it reads results/detections/<site>_fold<k>_yolo11s<suffix>__fold<k>_val.csv and writes
  runs/crop_mining/<tag>/<site>_dets.csv   one row per detection (conf >= 0.001):
     label   coal / gangue / foreign_object   best IoU >= 0.5, class of the best box
             unknown      best IoU >= 0.5 with an unknown box (never trained on)
             background   best IoU < 0.1 to every labelled box
             fragment     rule B(b) credit with IoU to that box in [0.1, 0.5)
             excluded     everything else
     a_gt    index of the box matched one-to-one at IoU 0.5 (rule A; greedy by confidence), else empty
     b_gts   foreign_object box indices credited under rule B(b), ";"-separated
     gt_key  class + coordinates of the best box (IoU >= 0.5) or of the credited foreign_object box (fragment)
          = the evaluation's distinct-box key
  runs/crop_mining/<tag>/<site>_gts.csv    one row per labelled box (gt index within the frame)
Detections with zero area, or under 4 px wide or tall after clipping, are dropped before matching and counted.
Greedy matching by confidence means the rows with conf >= t carry the matches of the detector thresholded at t.
Test is never read.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_detector import BASE, ioa_matrix, iou_matrix, load_saved, match, rule_b  # noqa: E402

MIN_SIDE = 4
DET_FIELDS = ["site", "fold", "frame", "group", "purged_for", "img", "img_w", "img_h", "x0", "y0", "x1", "y1", "conf",
              "best_iou", "best_class", "label", "a_gt", "a_class", "b_gts", "gt_key"]
GT_FIELDS = ["site", "fold", "frame", "group", "gt", "class", "gt_key"]


def key(g):
    return g[0] + ":" + ",".join("%g" % v for v in g[1:])


def rule_b_pairs(dets, gts, det_to, ioa_thr=0.5):
    """(detection, gt) pairs credited under rule B(b), and the fragment detections. Same tests as eval_detector.rule_b;
    main() asserts both give the same catches and fragments."""
    others = np.array([g[1:] for g in gts if g[0] != "foreign_object"]).reshape(-1, 4)
    expl = np.zeros(len(dets), bool)
    if len(others) and len(dets):
        expl = (iou_matrix(dets[:, :4], others).max(1) >= 0.3) | (ioa_matrix(dets[:, :4], others).max(1) >= 0.5)
    pairs, frags = [], set()
    for j, g in enumerate(gts):
        if g[0] != "foreign_object" or len(dets) == 0:
            continue
        gb = np.array([g[1:]])
        cand = (ioa_matrix(dets[:, :4], gb)[:, 0] >= ioa_thr) & (det_to < 0) & ~expl
        iou = iou_matrix(dets[:, :4], gb)[:, 0]
        pairs += [(int(i), j) for i in np.where(cand)[0]]
        frags |= set(np.where(cand & (iou >= 0.1) & (iou < 0.5))[0].tolist())
    return pairs, frags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--suffix", default="", help='detector run suffix: "" (1280) or "_1920"')
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out-dir", help="default runs/crop_mining/det1280 or det<suffix>")
    a = ap.parse_args()
    tag = "det1280" if not a.suffix else "det" + a.suffix.lstrip("_")
    out = Path(a.out_dir) if a.out_dir else BASE / "runs/crop_mining" / tag
    out.mkdir(parents=True, exist_ok=True)
    cv = {int(r["frame"]): r for r in csv.DictReader(open(BASE / "results/cv_folds.csv")) if r["site"] == a.site}
    n = Counter()
    with open(out / (a.site + "_dets.csv"), "w", newline="") as fd, open(out / (a.site + "_gts.csv"), "w", newline="") as fg:
        wd = csv.DictWriter(fd, DET_FIELDS); wd.writeheader()
        wg = csv.DictWriter(fg, GT_FIELDS); wg.writeheader()
        for k in [int(v) for v in a.folds.split(",")]:
            run, st = "%s_fold%d_yolo11s%s" % (a.site, k, a.suffix), "fold%d_val" % k
            per_frame = load_saved(run, st, a.site)
            frames = {f for f, *_ in per_frame}
            want = {f for f, r in cv.items() if int(r["fold"]) == k}
            if frames != want:
                sys.exit("%s fold %d: frames in set %d, in cv_folds %d, differ" % (a.site, k, len(frames), len(want)))
            for frame, dets, gts, _ in per_frame:
                img = BASE / "data_yolo" / a.site / "sets" / st / "images" / ("%s_%07d.jpg" % (a.site, frame))
                with Image.open(img) as im:
                    W, H = im.size
                w = np.clip(dets[:, 2], 0, W) - np.clip(dets[:, 0], 0, W); h = np.clip(dets[:, 3], 0, H) - np.clip(dets[:, 1], 0, H)
                ok = (w >= MIN_SIDE) & (h >= MIN_SIDE)
                n["dropped_small"] += int((~ok).sum())
                dets = dets[ok]
                used, det_to = match(dets, gts, 0.5)
                pairs, frags = rule_b_pairs(dets, gts, det_to)
                caught, used2, frags2 = rule_b(dets, gts, 0.5)
                mine = used.copy()
                for _, j in pairs:
                    mine[j] = True
                assert (mine == caught).all() and (used == used2).all() and frags == frags2
                by_det = {}
                for i, j in pairs:
                    by_det.setdefault(i, []).append(j)
                M = iou_matrix(dets[:, :4], np.array([g[1:] for g in gts]).reshape(-1, 4))
                row = cv[frame]
                for j, g in enumerate(gts):
                    wg.writerow(dict(site=a.site, fold=k, frame=frame, group=row["group"], gt=j, gt_key=key(g), **{"class": g[0]}))
                    n["gt_" + g[0]] += 1
                for i, d in enumerate(dets):
                    bj = int(M[i].argmax()) if M.shape[1] else -1
                    bi = float(M[i, bj]) if bj >= 0 else 0.0
                    bc = gts[bj][0] if bj >= 0 else ""
                    if bi >= 0.5:
                        label = bc
                    elif i in frags:
                        label = "fragment"
                    elif bi < 0.1:
                        label = "background"
                    else:
                        label = "excluded"
                    n[label] += 1
                    t = int(det_to[i])
                    if t >= 0:
                        n["A_" + gts[t][0]] += 1
                    wd.writerow(dict(site=a.site, fold=k, frame=frame, group=row["group"], purged_for=row["purged_for"],
                                     img=str(img.relative_to(BASE)), img_w=W, img_h=H,
                                     x0=repr(float(d[0])), y0=repr(float(d[1])), x1=repr(float(d[2])), y1=repr(float(d[3])),
                                     conf=repr(float(d[4])), best_iou="%.4f" % bi, best_class=bc, label=label,
                                     a_gt=t if t >= 0 else "", a_class=gts[t][0] if t >= 0 else "",
                                     b_gts=";".join(map(str, by_det.get(i, []))), gt_key=key(gts[bj]) if bi >= 0.5 else (key(gts[by_det[i][0]]) if label == "fragment" else "")))
            print(a.site, "fold", k, "frames", len(per_frame), flush=True)
    for c in sorted(n):
        print("%-22s %d" % (c, n[c]))


if __name__ == "__main__":
    main()
