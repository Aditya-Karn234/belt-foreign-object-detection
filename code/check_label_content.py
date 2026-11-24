"""Content-based check that each frame's boxes cover objects, for frames the repeat-based check
(code/check_label_alignment.py) cannot reach. Decided in docs/DECISIONS.md (2026-11-24).

Per box (grey image scaled to 1024 px wide): contrast = |mean inside - mean of a surrounding ring|
/ frame grey std, and edge = mean gradient magnitude inside / mean in the ring. Ring = box grown by
30% per side, minus the box (and minus other boxes of the same label set).
Per frame and label set: median box contrast, median edge ratio.
Each frame is scored twice: with its own boxes ("own") and with the boxes of another frame of the
same site, chosen at random ("null"). A correctly labelled frame should score clearly above its
null; a misaligned frame should look like its null. margin = own - null.

Validation: the 278 frames flagged suspect (known misaligned) vs the 702 consistent frames in
results/label_alignment.csv. Reports AUC of each score, then applies a threshold chosen on the
validation set (the largest margin among known-misaligned frames' 95th percentile) to all frames.
Writes results/label_content.csv and up to 24 montages of the lowest-margin frames in Guobei test
and Wangjialing (all splits) to results/label_content_montages/ for visual review.
Read-only on the dataset. Runs in env311 with NCPUS workers.
"""
import csv
import os
import random
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
W = 1024
RING = 0.30
SEED = 20261124


def load_boxes(img_rel):
    p = BASE / img_rel
    out = []
    for o in ET.parse(p.parents[1] / "annotation" / (p.stem + ".xml")).getroot().iter("object"):
        b = o.find("bndbox")
        out.append(tuple(float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")))
    return out


def score(gray, grad, boxes, s):
    H, Wd = gray.shape
    fstd = float(gray.std()) + 1e-6
    mask_all = np.zeros_like(gray, dtype=bool)
    sb = []
    for x0, y0, x1, y1 in boxes:
        a, b, c, d = int(x0 * s), int(y0 * s), int(np.ceil(x1 * s)), int(np.ceil(y1 * s))
        a, b, c, d = max(0, a), max(0, b), min(Wd, c), min(H, d)
        if c - a < 2 or d - b < 2:
            continue
        sb.append((a, b, c, d))
        mask_all[b:d, a:c] = True
    con, edg = [], []
    for a, b, c, d in sb:
        gw, gh = int((c - a) * RING) + 1, int((d - b) * RING) + 1
        A, B, C, D = max(0, a - gw), max(0, b - gh), min(Wd, c + gw), min(H, d + gh)
        ring = ~mask_all[B:D, A:C]
        if ring.sum() < 20:
            continue
        gin, gring = gray[b:d, a:c], gray[B:D, A:C][ring]
        ein, ering = grad[b:d, a:c], grad[B:D, A:C][ring]
        con.append(abs(float(gin.mean()) - float(gring.mean())) / fstd)
        edg.append(float(ein.mean()) / (float(ering.mean()) + 1e-6))
    if not con:
        return float("nan"), float("nan"), 0
    return float(np.median(con)), float(np.median(edg)), len(con)


def work(task):
    site, split, frame, status, path, null_path = task
    im = Image.open(BASE / path).convert("L")
    s = W / im.width
    im = im.resize((W, round(im.height * s)))
    g = np.asarray(im, dtype=np.float32)
    gy, gx = np.gradient(g)
    grad = np.hypot(gx, gy)
    own = score(g, grad, load_boxes(path), s)
    null = score(g, grad, load_boxes(null_path), s)
    return [site, split, frame, status, own[2], own[0], null[0], own[0] - null[0], own[1], null[1], own[1] - null[1]]


def auc(pos, neg):
    """P(score of a positive < score of a negative): positives are misaligned, expected lower."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    rp = ranks[:len(pos)].sum()
    return 1 - (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    rng = random.Random(SEED)
    man = list(csv.DictReader(open(BASE / "results/split_manifest.csv")))
    by_site = {}
    for r in man:
        by_site.setdefault(r["site"], []).append(r)
    tasks = []
    for site, rows in by_site.items():
        for r in rows:
            other = r
            while other["frame"] == r["frame"]:
                other = rng.choice(rows)
            tasks.append((site, r["split"], int(r["frame"]), r["status"], r["path"], other["path"]))
    with Pool(int(os.environ.get("NCPUS", "1"))) as pool:
        res = pool.map(work, tasks, chunksize=8)
    known = {}
    for r in csv.DictReader(open(BASE / "results/label_alignment.csv")):
        known[(r["site"], int(r["frame"]))] = r["verdict"]
    cols = ["site", "split", "frame", "status", "n_boxes_scored", "own_contrast", "null_contrast",
            "margin_contrast", "own_edge", "null_edge", "margin_edge"]
    with open(BASE / "results/label_content.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols + ["known"])
        for r in res:
            w.writerow(r + [known.get((r[0], r[2]), "")])

    bad = [r for r in res if known.get((r[0], r[2])) == "suspect"]
    good = [r for r in res if known.get((r[0], r[2])) == "consistent"]
    print("validation: known misaligned %d, known consistent %d" % (len(bad), len(good)))
    best = None
    for i, name in ((5, "own_contrast"), (7, "margin_contrast"), (8, "own_edge"), (10, "margin_edge")):
        a = auc([r[i] for r in bad], [r[i] for r in good])
        print("  AUC %-16s %.4f   (misaligned median %.3f, consistent median %.3f)"
              % (name, a, np.median([r[i] for r in bad]), np.median([r[i] for r in good])))
        if best is None or a > best[0]:
            best = (a, i, name)
    a, i, name = best
    thr = float(np.percentile([r[i] for r in bad], 95))
    fp = sum(r[i] <= thr for r in good)
    print("chosen score %s (AUC %.4f); threshold = 95th percentile of misaligned = %.4f; "
          "known-consistent frames at or below it: %d of %d" % (name, a, thr, fp, len(good)))
    for site in sorted(by_site):
        for split in ("train", "val", "test"):
            rr = [r for r in res if r[0] == site and r[1] == split and r[3] == "kept"]
            flagged = [r for r in rr if r[i] <= thr]
            print("  %s %s kept frames %d, flagged %d" % (site, split, len(rr), len(flagged)))

    out = BASE / "results/label_content_montages"
    out.mkdir(exist_ok=True)
    paths = {(r["site"], int(r["frame"])): r["path"] for r in man}
    review = sorted([r for r in res if r[3] == "kept" and ((r[0] == "guobei" and r[1] == "test") or r[0] == "wangjialing")],
                    key=lambda r: r[i])[:24]
    for r in review:
        p = paths[(r[0], r[2])]
        im = Image.open(BASE / p).convert("RGB")
        d = ImageDraw.Draw(im)
        for x0, y0, x1, y1 in load_boxes(p):
            d.rectangle([x0, y0, x1, y1], outline="yellow", width=max(3, im.width // 400))
        im.resize((960, round(im.height * 960 / im.width))).save(
            out / ("%s_%s_%07d_%s%.3f.jpg" % (r[0], r[1], r[2], name, r[i])), quality=85)
    print("montages:", len(review), "->", out)


if __name__ == "__main__":
    main()
