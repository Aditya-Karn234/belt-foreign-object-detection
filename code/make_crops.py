"""Cut object crops from the object_detection frames listed as kept in results/split_manifest.csv.

Settings are recorded in docs/DECISIONS.md (2026-11-24, object crops cut from detection frames).
Writes crops to <out-root>/<site>/<split>/<class>/<site>_<frame:07d>_<obj:03d>.jpg and one row per
crop to the index CSV. Exits non-zero if any check fails, so a finished run means every check passed.

Checks:
  - every kept manifest row has exactly one XML annotation;
  - XML <size> equals the real image size;
  - every label is one of coal, gangue, foreign_object, unknown;
  - in a full run, crops + skipped boxes per (site, split, class) equal the verified box counts
    in docs/DATASET.md (2026-10-17, "Box counts per split, after the manifest buffer").
"""
import argparse
import csv
import hashlib
import os
import platform
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import PIL
from PIL import Image

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
MANIFEST = BASE / "results/split_manifest.csv"
TARGET = ("coal", "gangue", "foreign_object")
KNOWN = set(TARGET) | {"unknown"}
MARGIN = 0.10      # context added on each side, as a fraction of box width/height
MAX_SIDE = 512     # long side cap in pixels; never upscale
MIN_SIDE = 4       # boxes narrower or shorter than this after clipping are skipped
JPEG_QUALITY = 95

# Verified kept-box counts, docs/DATASET.md (2026-10-17). Keys: (site, split, class).
EXPECTED = {
    ("guobei", "train", "coal"): 14140, ("guobei", "train", "gangue"): 256526,
    ("guobei", "train", "foreign_object"): 465,
    ("guobei", "val", "coal"): 3962, ("guobei", "val", "gangue"): 127781,
    ("guobei", "val", "foreign_object"): 319,
    ("guobei", "test", "coal"): 1523, ("guobei", "test", "gangue"): 1381,
    ("guobei", "test", "foreign_object"): 106,
    ("wangjialing", "train", "coal"): 1064, ("wangjialing", "train", "gangue"): 1158,
    ("wangjialing", "train", "foreign_object"): 594,
    ("wangjialing", "val", "coal"): 88, ("wangjialing", "val", "gangue"): 136,
    ("wangjialing", "val", "foreign_object"): 199,
    ("wangjialing", "test", "coal"): 169, ("wangjialing", "test", "gangue"): 338,
    ("wangjialing", "test", "foreign_object"): 160,
}

FIELDS = ["site", "split", "frame", "obj_idx", "class", "xmin", "ymin", "xmax", "ymax",
          "img_w", "img_h", "crop_x0", "crop_y0", "crop_x1", "crop_y1", "out_w", "out_h", "crop_path"]


def process(task):
    """Crop one frame. Returns (rows, counters, errors)."""
    site, split, frame, rel_img, out_root = task
    img_path = BASE / rel_img
    xml_path = img_path.parents[1] / "annotation" / (img_path.stem + ".xml")
    rows, cnt, errors = [], Counter(), []
    if not xml_path.is_file():
        return rows, cnt, [f"missing xml: {xml_path}"]
    root = ET.parse(xml_path).getroot()
    xw, xh = int(root.findtext("size/width")), int(root.findtext("size/height"))
    with Image.open(img_path) as im:
        if im.size != (xw, xh):
            return rows, cnt, [f"size mismatch {img_path}: image {im.size}, xml {(xw, xh)}"]
        im = im.convert("RGB")
        W, H = im.size
        for idx, obj in enumerate(root.iter("object")):
            name = (obj.findtext("name") or "").strip()
            if name not in KNOWN:
                errors.append(f"unexpected label {name!r} in {xml_path}")
                continue
            if name == "unknown":
                cnt[(site, split, "unknown", "skipped_unknown")] += 1
                continue
            b = obj.find("bndbox")
            x0, y0, x1, y1 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            cx0, cy0, cx1, cy1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
            if (cx0, cy0, cx1, cy1) != (x0, y0, x1, y1):
                cnt[(site, split, name, "clipped")] += 1
            bw, bh = cx1 - cx0, cy1 - cy0
            if bw < MIN_SIDE or bh < MIN_SIDE:
                cnt[(site, split, name, "skipped_small")] += 1
                continue
            px0 = int(max(0, round(cx0 - MARGIN * bw)))
            py0 = int(max(0, round(cy0 - MARGIN * bh)))
            px1 = int(min(W, round(cx1 + MARGIN * bw)))
            py1 = int(min(H, round(cy1 + MARGIN * bh)))
            crop = im.crop((px0, py0, px1, py1))
            s = MAX_SIDE / max(crop.size)
            if s < 1:
                crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))),
                                   Image.Resampling.LANCZOS)
            out = Path(out_root) / site / split / name / f"{site}_{frame:07d}_{idx:03d}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            crop.save(out, quality=JPEG_QUALITY)
            cnt[(site, split, name, "cropped")] += 1
            rows.append([site, split, frame, idx, name, x0, y0, x1, y1, W, H,
                         px0, py0, px1, py1, crop.width, crop.height, os.path.relpath(out, BASE)])
    return rows, cnt, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(BASE / "crops"))
    ap.add_argument("--index", default=str(BASE / "results/crop_index.csv"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NCPUS", "1")))
    ap.add_argument("--limit-per-site", type=int, default=0, help="smoke test: first N frames per site")
    args = ap.parse_args()
    full_run = args.limit_per_site == 0

    print("start", time.strftime("%Y-%m-%d %H:%M:%S"), "host", platform.node())
    print("python", sys.version.split()[0], "Pillow", PIL.__version__, "workers", args.workers)
    print("settings: margin", MARGIN, "max_side", MAX_SIDE, "min_side", MIN_SIDE, "jpeg_q", JPEG_QUALITY)
    print("manifest sha256", hashlib.sha256(MANIFEST.read_bytes()).hexdigest())

    out_root = Path(args.out_root)
    if out_root.exists() and any(out_root.iterdir()):
        sys.exit(f"refusing to write into non-empty {out_root}; stale crops would mix with new ones")

    tasks, per_site = [], Counter()
    with open(MANIFEST) as fh:
        for r in csv.DictReader(fh):
            if r["status"] != "kept":
                continue
            if not full_run and per_site[r["site"]] >= args.limit_per_site:
                continue
            per_site[r["site"]] += 1
            tasks.append((r["site"], r["split"], int(r["frame"]), r["path"], str(out_root)))
    print("frames to process:", dict(per_site))

    rows, cnt, errors = [], Counter(), []
    with Pool(args.workers) as pool:
        for r, c, e in pool.imap_unordered(process, tasks, chunksize=8):
            rows.extend(r)
            cnt.update(c)
            errors.extend(e)

    rows.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    idx_path = Path(args.index)
    tmp = idx_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        w.writerows(rows)
    os.replace(tmp, idx_path)

    print("\ncounts (site, split, class, outcome):")
    for k in sorted(cnt):
        print(" ", k, cnt[k])

    if full_run:
        for key, exp in sorted(EXPECTED.items()):
            got = sum(cnt[key + (o,)] for o in ("cropped", "skipped_small"))
            flag = "OK" if got == exp else "MISMATCH"
            print(f"  check {key}: boxes {got} expected {exp} {flag}")
            if got != exp:
                errors.append(f"box count mismatch {key}: {got} vs {exp}")
        on_disk = sum(1 for _ in out_root.rglob("*.jpg"))
        print("crops on disk", on_disk, "index rows", len(rows))
        if on_disk != len(rows):
            errors.append(f"crops on disk {on_disk} != index rows {len(rows)}")

    print("index", idx_path, "rows", len(rows), "sha256", hashlib.sha256(idx_path.read_bytes()).hexdigest())
    print("end", time.strftime("%Y-%m-%d %H:%M:%S"))
    if errors:
        print(f"\nFAILED: {len(errors)} error(s)")
        for e in errors[:50]:
            print("  ", e)
        sys.exit(1)
    print("ALL CHECKS PASSED" if full_run else "SMOKE TEST OK (count checks skipped)")


if __name__ == "__main__":
    main()
