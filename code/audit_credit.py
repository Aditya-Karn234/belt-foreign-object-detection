"""Follow-up to code/audit_fo.py: which detection earned each rule-B credit, and what lies on each missed box.

For every distinct non-A foreign_object box (first frame with that status):
  B_only: every crediting detection (unmatched, IoA >= 0.5, not explained by a coal/gangue/unknown box; same
          conditions as rule_b), its confidence, IoU, IoA, and its overlap with the nearest other label;
  missed: the detection with the highest IoU and the share of the label box it covers (cover near 1 with
          low IoU = oversized box), and which class it was matched to, if any.
Also the minimum confidence at which each B credit survives (max conf over crediting detections).
Outputs: results/fo_audit_detail.csv (tracked); results/figures/audit/credit_pNN.jpg (not tracked; label box
green, crediting detections red, coal/gangue/unknown labels cyan). Validation folds only.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_fo import F, OUT_FIG, sheet  # noqa: E402
from eval_detector import BASE, gt_boxes, ioa_matrix, iou_matrix, match, rule_b  # noqa: E402

T = 560


def draw(img, g, others, dets, cap):
    im = Image.open(img).convert("RGB"); W, H = im.size
    side = max(g[2] - g[0], g[3] - g[1]) * 1.25 + 80
    cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
    L, U = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c = im.crop((L, U, int(min(W, cx + side / 2)), int(min(H, cy + side / 2))))
    s = T / max(c.size); c = c.resize((max(1, int(c.size[0] * s)), max(1, int(c.size[1] * s))))
    c = c.point(lambda v: min(255, int(v * 1.6)))          # brightened for viewing only
    d = ImageDraw.Draw(c)
    for bs, col, w in ((others, (0, 220, 255), 1), ([g], (0, 255, 0), 2), (dets, (255, 40, 40), 2)):
        for b in bs:
            d.rectangle([(b[0] - L) * s, (b[1] - U) * s, (b[2] - L) * s, (b[3] - U) * s], outline=col, width=w)
    out = Image.new("RGB", (T, T + 36), (255, 255, 255)); out.paste(c, (0, 0))
    ImageDraw.Draw(out).multiline_text((3, T + 1), cap, fill=(0, 0, 0), font=F, spacing=1)
    return out


rows, tiles, seen = [], [], set()
det_cache = {}
for r in csv.DictReader(open(BASE / "results/fo_audit.csv")):
    key = (r["site"], r["fold"], r["x0"], r["y0"], r["x1"], r["y1"], r["status"])
    if r["status"] == "A" or key in seen:
        continue
    seen.add(key)
    site, k, frame = r["site"], r["fold"], int(r["frame"])
    ck = (site, k)
    if ck not in det_cache:
        dd = {}
        for q in csv.DictReader(open(BASE / ("results/detections/%s_fold%s_yolo11s__fold%s_val.csv" % (site, k, k)))):
            dd.setdefault(int(q["frame"]), []).append([float(q[c]) for c in ("x0", "y0", "x1", "y1", "conf")])
        det_cache[ck] = dd
    img = BASE / ("data_yolo/%s/sets/fold%s_val/images/%s_%07d.jpg" % (site, k, site, frame))
    gts = gt_boxes(str(img))
    d = np.array(sorted(det_cache[ck].get(frame, []), key=lambda t: -t[4])).reshape(-1, 5)
    d = d[(d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])]
    caught, used, _ = rule_b(d, gts, 0.5)
    _, det_to = match(d, gts, 0.5)
    j = [i for i, g in enumerate(gts) if g[0] == "foreign_object" and [round(v) for v in g[1:]] == [int(r[c]) for c in ("x0", "y0", "x1", "y1")]][0]
    g = np.array([gts[j][1:]])
    oth = [x for x in gts if x[0] != "foreign_object"]
    ob = np.array([x[1:] for x in oth]).reshape(-1, 4)
    iou, ioa = iou_matrix(d[:, :4], g)[:, 0], ioa_matrix(d[:, :4], g)[:, 0]
    cov = ioa_matrix(g, d[:, :4])[0]
    expl = np.zeros(len(d), bool)
    if len(ob):
        expl = (iou_matrix(d[:, :4], ob).max(1) >= 0.3) | (ioa_matrix(d[:, :4], ob).max(1) >= 0.5)
    cand = (ioa >= 0.5) & (det_to < 0) & ~expl
    assert bool(cand.any() or used[j]) == bool(caught[j]), (site, frame)
    assert (r["status"] == "B_only") == (bool(caught[j]) and not used[j]), (site, frame)
    b = int(np.argmax(iou))
    cov_ok = (cov >= 0.9) & (iou >= 0.1)
    rows.append(dict(site=site, fold=k, frame=frame, x0=r["x0"], y0=r["y0"], x1=r["x1"], y1=r["y1"], status=r["status"], copies=r["copies_in_fold"],
                     n_credit=int(cand.sum()), max_credit_conf=round(float(d[cand, 4].max()), 4) if cand.any() else "",
                     credit_iou_max=round(float(iou[cand].max()), 3) if cand.any() else "",
                     credit_union_note=";".join("%.3f/%.2f/%.2f" % (d[i, 4], iou[i], ioa[i]) for i in np.where(cand)[0][:6]),
                     best_iou=round(float(iou[b]), 3), best_conf=round(float(d[b, 4]), 4), best_cover=round(float(cov[b]), 3),
                     best_matched_to=gts[det_to[b]][0] if det_to[b] >= 0 else "none",
                     n_oversized=int(cov_ok.sum()), oversized_max_conf=round(float(d[cov_ok, 4].max()), 4) if cov_ok.any() else ""))
    show = d[cand, :4] if r["status"] == "B_only" else d[iou >= 0.1, :4]
    tiles.append(draw(str(img), tuple(g[0]), [tuple(o) for o in ob], [tuple(x) for x in show],
                      "%s f%s fr%d %s n_red=%d maxconf %s\n(red = %s)" % (site[:2], k, frame, r["status"], len(show), rows[-1]["max_credit_conf"],
                       "crediting dets" if r["status"] == "B_only" else "dets with IoU>=0.1")))
with open(BASE / "results/fo_audit_detail.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for p in range(0, len(tiles), 12):
    sheet(tiles[p:p + 12], OUT_FIG / ("credit_p%02d.jpg" % (p // 12 + 1)), cols=4)
for r in rows:
    print({k: v for k, v in r.items() if k not in ("x0", "y0", "x1", "y1")})
