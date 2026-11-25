"""Foreign-object audit on the validation folds (docs/DECISIONS.md 2026-11-24, "Foreign-object audit scope").

For every labelled foreign_object box in every validation fold of both sites, using the saved detections
(results/detections/<run>__fold<k>_val.csv, all detections, conf >= 0.001):
  status   A        matched under rule A (IoU >= 0.5, one-to-one)
           B_only   caught only under rule B (detector-only, IoA 0.5)
           missed   not caught under B
plus size, aspect, position, best IoU / IoA of any detection and its confidence, and the number of copies
(identical label box in other frames of the same fold = the evaluation's distinct-box key).

Writes results/fo_audit.csv (tracked) and contact sheets under results/figures/audit/ (not tracked):
  <status>_pNN.jpg   one tile per distinct object (first frame it appears in), for B_only and missed
  fragments_random50.jpg   50 fragment detections drawn at random (seed 0) over all folds
Test is never read.
"""
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_detector import BASE, iou_matrix, ioa_matrix, load_saved, match, rule_b  # noqa: E402

SITES = ["guobei", "wangjialing"]
FOLDS = range(5)
TILE = 360
OUT_FIG = BASE / "results/figures/audit"


def font(size):
    for p in ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F = font(13)


def tile(img_path, focus, gt_boxes, det_boxes, caption):
    """Crop a square region around focus (x0,y0,x1,y1) with context, draw label boxes (green) and
    detections (red, with conf), resize to TILE and add a caption strip."""
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    x0, y0, x1, y1 = focus
    side = max(x1 - x0, y1 - y0) * 1.8 + 120
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    L = int(max(0, min(cx - side / 2, W - side))); T = int(max(0, min(cy - side / 2, H - side)))
    R = int(min(W, L + side)); B = int(min(H, T + side))
    crop = im.crop((L, T, R, B))
    s = TILE / max(crop.size)
    crop = crop.resize((max(1, int(crop.size[0] * s)), max(1, int(crop.size[1] * s))))
    d = ImageDraw.Draw(crop)
    for b in gt_boxes:
        d.rectangle([(b[0] - L) * s, (b[1] - T) * s, (b[2] - L) * s, (b[3] - T) * s], outline=(0, 255, 0), width=2)
    for b in det_boxes:
        d.rectangle([(b[0] - L) * s, (b[1] - T) * s, (b[2] - L) * s, (b[3] - T) * s], outline=(255, 40, 40), width=2)
        d.text(((b[0] - L) * s + 2, (b[1] - T) * s + 1), "%.2f" % b[4], fill=(255, 40, 40), font=F)
    out = Image.new("RGB", (TILE, TILE + 52), (255, 255, 255))
    out.paste(crop, (0, 0))
    ImageDraw.Draw(out).multiline_text((3, TILE + 2), caption, fill=(0, 0, 0), font=F, spacing=1)
    return out


def sheet(tiles, path, cols=6):
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    W, H = tiles[0].size
    s = Image.new("RGB", (cols * W, rows * H), (200, 200, 200))
    for i, t in enumerate(tiles):
        s.paste(t, ((i % cols) * W, (i // cols) * H))
    s.save(path, quality=90)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="smoke test on one fold, e.g. guobei:1; outputs go to --out instead")
    ap.add_argument("--out", help="output directory for a smoke test")
    a = ap.parse_args()
    global OUT_FIG
    pairs = [(s_, k_) for s_ in SITES for k_ in FOLDS]
    csv_path = BASE / "results/fo_audit.csv"
    if a.only:
        s_, k_ = a.only.split(":"); pairs = [(s_, int(k_))]
        OUT_FIG = Path(a.out); csv_path = OUT_FIG / "fo_audit_smoke.csv"
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    rows, frag_pool = [], []
    for site, k in pairs:
        if True:
            run, set_name = "%s_fold%d_yolo11s" % (site, k), "fold%d_val" % k
            if not (BASE / "results/detections" / ("%s__%s.csv" % (run, set_name))).exists():
                sys.exit("missing detections for %s %s" % (run, set_name))
            img_dir = BASE / "data_yolo" / site / "sets" / set_name / "images"
            per_frame = load_saved(run, set_name, site)
            copies = defaultdict(int)
            for frame, dets, gts, best in per_frame:
                for g in gts:
                    if g[0] == "foreign_object":
                        copies[g] += 1
            for frame, dets, gts, best in per_frame:
                img = img_dir / ("%s_%07d.jpg" % (site, frame))
                caught, used, frags = rule_b(dets, gts, 0.5)
                keep = (dets[:, 2] > dets[:, 0]) & (dets[:, 3] > dets[:, 1])
                dk = dets[keep]                                   # same detections rule_b indexes into
                for i in frags:
                    frag_pool.append((site, k, frame, str(img), tuple(dk[i]), gts))
                if not any(g[0] == "foreign_object" for g in gts):
                    continue
                with Image.open(img) as im:
                    W, H = im.size
                for j, g in enumerate(gts):
                    if g[0] != "foreign_object":
                        continue
                    gb = np.array([g[1:]])
                    iou = iou_matrix(dk[:, :4], gb)[:, 0] if len(dk) else np.zeros(0)
                    ioa = ioa_matrix(dk[:, :4], gb)[:, 0] if len(dk) else np.zeros(0)
                    bi = int(np.argmax(iou)) if len(dk) else -1
                    w, h = g[3] - g[1], g[4] - g[2]
                    rows.append(dict(
                        site=site, fold=k, frame=frame,
                        x0=round(g[1]), y0=round(g[2]), x1=round(g[3]), y1=round(g[4]),
                        status="A" if used[j] else ("B_only" if caught[j] else "missed"),
                        w=round(w), h=round(h), area_frac=round(w * h / (W * H), 6), aspect=round(max(w, h) / max(1, min(w, h)), 2),
                        cx_frac=round((g[1] + g[3]) / 2 / W, 3), cy_frac=round((g[2] + g[4]) / 2 / H, 3),
                        best_iou=round(float(iou[bi]), 3) if bi >= 0 else 0.0,
                        best_iou_conf=round(float(dk[bi, 4]), 4) if bi >= 0 else "",
                        best_ioa=round(float(ioa.max()), 3) if len(dk) else 0.0,
                        n_dets_ioa_ge_0_1=int((ioa >= 0.1).sum()) if len(dk) else 0,
                        copies_in_fold=copies[g], img=str(img), _g=g, _dets=dk))
    fields = [c for c in rows[0] if not c.startswith("_") and c != "img"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # summary
    print("site fold | boxes A B_only missed | distinct A B_only missed")
    for site, k in pairs:
        if True:
            rs = [r for r in rows if r["site"] == site and r["fold"] == k]
            n = defaultdict(int); dist = {}
            for r in rs:
                n[r["status"]] += 1
                dist.setdefault(r["_g"], set()).add(r["status"])
            # a distinct object's status = its best status over its copies
            dn = defaultdict(int)
            for st in dist.values():
                dn["A" if "A" in st else ("B_only" if "B_only" in st else "missed")] += 1
            print("%-11s %d | %d %d %d %d | %d %d %d %d" % (site, k, len(rs), n["A"], n["B_only"], n["missed"],
                                                          len(dist), dn["A"], dn["B_only"], dn["missed"]))

    # contact sheets: one tile per distinct object and status (first frame in which it has that status)
    for status in ("B_only", "missed"):
        seen, tiles = set(), []
        for r in rows:
            key = (r["site"], r["fold"], r["_g"])
            if r["status"] != status or key in seen:
                continue
            seen.add(key)
            g, dk = r["_g"], r["_dets"]
            gb = np.array([g[1:]])
            near = dk[(ioa_matrix(dk[:, :4], gb)[:, 0] >= 0.1) | (iou_matrix(dk[:, :4], gb)[:, 0] >= 0.05)] if len(dk) else []
            n_status = sum(1 for q in rows if (q["site"], q["fold"], q["_g"]) == key and q["status"] == status)
            cap = "%s f%d fr%d  %s x%d/%d\n%dx%d px asp %.1f  IoU %.2f IoA %.2f\nbest-IoU det conf %s" % (
                r["site"][:2], r["fold"], r["frame"], status, n_status, r["copies_in_fold"], r["w"], r["h"], r["aspect"],
                r["best_iou"], r["best_ioa"], r["best_iou_conf"])
            tiles.append(tile(r["img"], g[1:], [g[1:]], [tuple(d) for d in near], cap))
        for p in range(0, max(1, len(tiles)), 30):
            sheet(tiles[p:p + 30], OUT_FIG / ("%s_p%02d.jpg" % (status, p // 30 + 1)))
        print("%s: %d distinct (site, fold, object) tiles" % (status, len(tiles)))

    # 50 random fragment crops (seed 0)
    random.seed(0)
    pick = random.sample(frag_pool, min(50, len(frag_pool)))
    tiles = []
    for site, k, frame, img, d, gts in pick:
        fo = [g[1:] for g in gts if g[0] == "foreign_object"]
        cap = "%s f%d fr%d fragment\nconf %.3f  %dx%d px" % (site[:2], k, frame, d[4], d[2] - d[0], d[3] - d[1])
        tiles.append(tile(img, d[:4], fo, [d], cap))
    sheet(tiles, OUT_FIG / "fragments_random50.jpg", cols=10)
    print("fragment pool %d; sampled %d (seed 0)" % (len(frag_pool), len(pick)))


if __name__ == "__main__":
    main()
