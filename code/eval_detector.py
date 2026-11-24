"""Evaluate a trained class-agnostic detector on a frame set, per labelled class (docs/DECISIONS.md 2026-11-24,
"Detector settings fixed", item 5).

    env311/bin/python code/eval_detector.py --run guobei_fold0_yolo11s --set fold0_val

Runs the run's final-epoch weights (weights/last.pt) over data_yolo/<site>/sets/<set>/images at imgsz 1280,
confidence >= 0.001 (so any later threshold can be applied), and writes
  results/detections/<run>__<set>.csv   site, frame, det_id, x0, y0, x1, y1, conf, best_iou, best_class
                                         (best_iou/best_class: highest IoU with any labelled box of any class)
Matching (one-to-one, greedy by confidence, per confidence threshold): a labelled box is found if a detection
with conf >= t has IoU >= thr with it (thr 0.5 primary, 0.3 secondary). Detections matched to unknown boxes are
ignored; unknown boxes are not counted as misses.
Reports, for each threshold t in CONF_GRID, recall per class (coal, gangue, foreign_object), counted both over
all boxes and over distinct boxes (copy groups: identical class + coordinates across frames count once), and
detections per frame split into matched / background (best IoU < 0.1) / ambiguous (0.1 <= best IoU < 0.5).
Rule B (object-level alarm, DECISIONS.md 2026-11-24 "Rule B fixed"), detector-only version: every detection
is treated as classified foreign_object, so this is the upper bound the classifiers can reach. A foreign_object
box is caught if matched under A (IoU 0.5) or if an A-unmatched detection has IoA(D, G) >= 0.5 and is not
explained by a coal/gangue/unknown box (IoU >= 0.3 or IoA >= 0.5). IoA thresholds 0.3 / 0.7 reported as
sensitivity only. B-only credits are listed for the visual audit.
Writes results/detector_eval/<run>__<set>.json. Prediction must run in a PBS GPU job after code/gpu_pick.sh;
--score-only rescores the saved detections CSV (no GPU, light).
"""
import argparse
import csv
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
CONF_GRID = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25]
CLASSES = ["coal", "gangue", "foreign_object"]


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter)


def gt_boxes(img_path):
    p = Path(os.path.realpath(img_path))
    out = []
    for o in ET.parse(p.parents[1] / "annotation" / (p.stem + ".xml")).getroot().iter("object"):
        b = o.find("bndbox")
        out.append(((o.findtext("name") or "").strip(),) + tuple(float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")))
    return out


def ioa_matrix(a, b):
    """Fraction of each box in a (rows) lying inside each box in b (columns). Zero-area rows give 0."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(area[:, None] > 0, inter / area[:, None], 0.0)


def rule_b(dets, gts, ioa_thr=0.5):
    """Detector-only rule B for one frame. dets sorted by conf desc. Returns (caught flags for gts under B,
    A-matched flags, indices of fragment detections (B (b) with IoU to the box in [0.1, 0.5)))."""
    keep = (dets[:, 2] > dets[:, 0]) & (dets[:, 3] > dets[:, 1])     # zero-area detections ignored
    dets = dets[keep]
    used, det_to = match(dets, gts, 0.5)
    caught = used.copy()
    others = np.array([g[1:] for g in gts if g[0] != "foreign_object"]) if any(g[0] != "foreign_object" for g in gts) else np.zeros((0, 4))
    expl = np.zeros(len(dets), bool)
    if len(others) and len(dets):
        expl = (iou_matrix(dets[:, :4], others).max(1) >= 0.3) | (ioa_matrix(dets[:, :4], others).max(1) >= 0.5)
    frags = set()
    for j, g in enumerate(gts):
        if g[0] != "foreign_object" or len(dets) == 0:
            continue
        gb = np.array([g[1:]])
        cand = (ioa_matrix(dets[:, :4], gb)[:, 0] >= ioa_thr) & (det_to < 0) & ~expl
        if cand.any():
            caught[j] = True
            iou = iou_matrix(dets[:, :4], gb)[:, 0]
            frags |= set(np.where(cand & (iou >= 0.1) & (iou < 0.5))[0].tolist())
    return caught, used, frags


def match(dets, gts, thr):
    """dets: (n,5) x0..y1,conf sorted by conf desc; gts: list of (cls, box). Returns matched-flag per gt and
    per det (det flag: index of gt or -1)."""
    gb = np.array([g[1:] for g in gts]) if gts else np.zeros((0, 4))
    M = iou_matrix(dets[:, :4], gb)
    gt_used = np.zeros(len(gts), bool)
    det_to = np.full(len(dets), -1)
    for i in range(len(dets)):
        if M.shape[1] == 0:
            break
        cand = np.where((M[i] >= thr) & ~gt_used)[0]
        if len(cand):
            j = cand[np.argmax(M[i, cand])]
            gt_used[j] = True
            det_to[i] = j
    return gt_used, det_to


def predict(a, site, weights, out_dir):
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        sys.exit("CUDA_VISIBLE_DEVICES not set: source code/gpu_pick.sh first")
    os.environ.setdefault("YOLO_OFFLINE", "1")
    from ultralytics import YOLO

    img_dir = BASE / "data_yolo" / site / "sets" / a.set / "images"
    imgs = sorted(str(p) for p in img_dir.iterdir())
    model = YOLO(str(weights))

    per_frame = []
    t0 = time.time()
    capped = 0
    with open(out_dir / ("%s__%s.csv" % (a.run, a.set)), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "frame", "det_id", "x0", "y0", "x1", "y1", "conf", "best_iou", "best_class"])
        # Ultralytics 8.4 treats a list source as one batch (job 30336 ran out of GPU memory), so feed chunks of 8.
        def results():
            for k in range(0, len(imgs), 8):
                yield from model.predict(source=imgs[k:k + 8], imgsz=a.imgsz, conf=0.001, iou=0.7, max_det=300,
                                         device=0, verbose=False)
        n_seen = 0
        for r in results():
            n_seen += 1
            frame = int(Path(r.path).stem.rsplit("_", 1)[1])
            d = r.boxes.xyxy.cpu().numpy(); c = r.boxes.conf.cpu().numpy()
            capped += len(c) >= 300
            order = np.argsort(-c)
            dets = np.hstack([d[order], c[order, None]]).astype(np.float64) if len(c) else np.zeros((0, 5))  # float64, as when rescored from the CSV
            gts = gt_boxes(r.path)
            gb = np.array([g[1:] for g in gts]) if gts else np.zeros((0, 4))
            M = iou_matrix(dets[:, :4], gb)
            best = M.max(1) if M.shape[1] else np.zeros(len(dets))
            bcls = [gts[j][0] for j in M.argmax(1)] if M.shape[1] else [""] * len(dets)
            for i in range(len(dets)):
                w.writerow([site, frame, i, *(repr(float(v)) for v in dets[i, :4]), repr(float(dets[i, 4])), "%.4f" % best[i], bcls[i]])
            per_frame.append((frame, dets, gts, best))
    pred_s = time.time() - t0
    if n_seen != len(imgs) or len({f for f, *_ in per_frame}) != len(imgs):
        sys.exit("predicted %d results for %d images" % (n_seen, len(imgs)))

    return per_frame, pred_s, capped


def load_saved(run, set_name, site):
    """Rebuild per-frame detections and labels from the saved CSV (for --score-only)."""
    img_dir = BASE / "data_yolo" / site / "sets" / set_name / "images"
    dets = defaultdict(list)
    for r in csv.DictReader(open(BASE / "results/detections" / ("%s__%s.csv" % (run, set_name)))):
        dets[int(r["frame"])].append([float(r[k]) for k in ("x0", "y0", "x1", "y1", "conf")])
    per_frame = []
    for p in sorted(img_dir.iterdir()):
        frame = int(p.stem.rsplit("_", 1)[1])
        d = np.array(sorted(dets[frame], key=lambda t: -t[4])) if dets[frame] else np.zeros((0, 5))
        gts = gt_boxes(str(p))
        gb = np.array([g[1:] for g in gts]) if gts else np.zeros((0, 4))
        M = iou_matrix(d[:, :4], gb)
        per_frame.append((frame, d, gts, M.max(1) if M.shape[1] else np.zeros(len(d))))
    return per_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--score-only", action="store_true", help="rescore saved detections; no GPU")
    a = ap.parse_args()
    if "test" in a.set:
        sys.exit("refusing to evaluate on test from this script; test is evaluated once, at the end")
    site = a.run.split("_fold")[0]
    run_dir = BASE / "runs/detector" / a.run
    weights = run_dir / "weights/last.pt"
    out_dir = BASE / "results/detections"; out_dir.mkdir(parents=True, exist_ok=True)
    ev_dir = BASE / "results/detector_eval"; ev_dir.mkdir(parents=True, exist_ok=True)
    pred_s, capped = None, None
    if a.score_only:
        per_frame = load_saved(a.run, a.set, site)
    else:
        per_frame, pred_s, capped = predict(a, site, weights, out_dir)
    # distinct-box key for copy-aware recall
    res = {"run": a.run, "set": a.set, "frames": len(per_frame), "weights": str(weights), "imgsz": a.imgsz,
           "predict_wall_s": round(pred_s, 1) if pred_s is not None else None,
           "frames_hitting_max_det": int(capped) if capped is not None else None, "by_iou": {}}
    for thr in (0.5, 0.3):
        rows = []
        for t in CONF_GRID:
            found = defaultdict(int); total = defaultdict(int)
            dfound = defaultdict(set); dtotal = defaultdict(set)
            n_match = n_bg = n_amb = n_unk = 0
            for frame, dets, gts, best in per_frame:
                keep = dets[:, 4] >= t
                dk, bk = dets[keep], best[keep]
                gt_used, det_to = match(dk, gts, thr)
                for j, g in enumerate(gts):
                    if g[0] in CLASSES:
                        key = g
                        total[g[0]] += 1; dtotal[g[0]].add(key)
                        if gt_used[j]:
                            found[g[0]] += 1; dfound[g[0]].add(key)
                for i in range(len(dk)):
                    if det_to[i] >= 0:
                        if gts[det_to[i]][0] == "unknown":
                            n_unk += 1
                        else:
                            n_match += 1
                    elif bk[i] < 0.1:
                        n_bg += 1
                    else:
                        n_amb += 1
            nf = len(per_frame)
            row = {"conf": t}
            for c in CLASSES:
                row[c] = {"boxes": total[c], "found": found[c], "recall": round(found[c] / total[c], 4) if total[c] else None,
                          "distinct": len(dtotal[c]), "distinct_found": len(dfound[c]),
                          "distinct_recall": round(len(dfound[c]) / len(dtotal[c]), 4) if dtotal[c] else None}
            row["dets_per_frame"] = {"matched": round(n_match / nf, 2), "on_unknown": round(n_unk / nf, 2),
                                     "background": round(n_bg / nf, 2), "ambiguous": round(n_amb / nf, 2)}
            rows.append(row)
            print("IoU %.1f conf %.3f | " % (thr, t) + " | ".join(
                "%s %d/%d (distinct %d/%d)" % (c, row[c]["found"], row[c]["boxes"], row[c]["distinct_found"], row[c]["distinct"])
                for c in CLASSES) + " | per frame: " + json.dumps(row["dets_per_frame"]), flush=True)
        res["by_iou"][str(thr)] = rows
    # Rule B, detector-only (every detection treated as foreign_object)
    res["rule_b"] = {}
    for ioa_thr in (0.5, 0.3, 0.7):
        rows = []
        for t in CONF_GRID:
            n = nA = nB = 0; dt, dA, dB = set(), set(), set(); nfrag = 0; b_only = []
            for frame, dets, gts, best in per_frame:
                dk = dets[dets[:, 4] >= t]
                caught, used, frags = rule_b(dk, gts, ioa_thr)
                nfrag += len(frags)
                for j, g in enumerate(gts):
                    if g[0] != "foreign_object":
                        continue
                    n += 1; dt.add(g); nA += used[j]; nB += caught[j]
                    if used[j]: dA.add(g)
                    if caught[j]: dB.add(g)
                    if caught[j] and not used[j]:
                        b_only.append([frame] + [round(v) for v in g[1:]])
            row = {"conf": t, "fo_boxes": n, "A_found": int(nA), "B_caught": int(nB), "distinct": len(dt),
                   "A_distinct": len(dA), "B_distinct": len(dB), "fragment_crops": nfrag}
            if ioa_thr == 0.5:
                row["B_only"] = b_only
            rows.append(row)
            print("rule B (detector-only) IoA %.1f conf %.3f | foreign_object A %d/%d  B %d/%d | distinct A %d/%d  B %d/%d | fragment crops %d"
                  % (ioa_thr, t, nA, n, nB, n, len(dA), len(dt), len(dB), len(dt), nfrag), flush=True)
        res["rule_b"]["ioa_%.1f" % ioa_thr] = rows
    (ev_dir / ("%s__%s.json" % (a.run, a.set))).write_text(json.dumps(res, indent=1))
    if pred_s is not None:
        print("predict wall time %.1f s for %d frames; frames hitting max_det: %d" % (pred_s, len(per_frame), capped))


if __name__ == "__main__":
    main()
