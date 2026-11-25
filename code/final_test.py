"""Final, single evaluation on test, same-site and cross-site (docs/DECISIONS.md 2026-11-24 operating point; 2026-11-25
fast plan). Refuses to run until DECISIONS.md holds the line in SELECTION (backbone, set-up and settings chosen from
out-of-fold results only), and never overwrites an existing output.

    env311/bin/python code/final_test.py detect --source guobei --target wangjialing   detector <source>_foldall_yolo11s on <target> test
    env311/bin/python code/final_test.py mine   --source guobei --target wangjialing
    env311/bin/python code/embed_crops.py --cpu --tag test --site guobei_on_wangjialing --models <backbone> --min-conf 0.01
    env311/bin/python code/final_test.py score  --source guobei --target wangjialing --backbone <b> --setup hierarchical

score: the final SVMs are trained on all out-of-fold crops of the source site (train + val; same row rules as
code/classify.py with no held-out fold), settings = the source's out-of-fold choice, threshold = the source's pooled
out-of-fold threshold, applied unchanged. Reported on the deduplicated test (primary_eval = 1) and on the full test.
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classify as C  # noqa: E402

BASE = C.BASE
SELECTION = "FINAL SELECTION:"


def guard(p):
    if SELECTION not in (BASE / "docs/DECISIONS.md").read_text():
        sys.exit("final selection not recorded in docs/DECISIONS.md; refusing to touch test")
    if p.exists():
        sys.exit("exists, test is evaluated once: %s" % p)


def detect(a):
    out = BASE / "results/detections" / ("%s_foldall_yolo11s__%s_test.csv" % (a.source, a.target))
    guard(out)
    os.environ.setdefault("YOLO_OFFLINE", "1")
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(int(os.environ.get("NCPUS", "4")))
    model = YOLO(str(BASE / "runs/detector" / ("%s_foldall_yolo11s" % a.source) / "weights/last.pt"))
    imgs = sorted(str(p) for p in (BASE / "data_yolo" / a.target / "sets/test/images").iterdir())
    dev = 0 if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    t0 = time.time(); rows = []; capped = 0
    for k in range(0, len(imgs), 8):
        for r in model.predict(source=imgs[k:k + 8], imgsz=1280, conf=0.001, iou=0.7, max_det=300, device=dev, verbose=False):
            f = int(Path(r.path).stem.rsplit("_", 1)[1])
            x, c = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            capped += len(c) >= 300
            for i in np.argsort(-c):
                rows.append([a.target, f] + [repr(float(v)) for v in x[i]] + [repr(float(c[i]))])
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["site", "frame", "x0", "y0", "x1", "y1", "conf"]); w.writerows(rows)
    print("detected %d boxes in %d frames on %s, %.1f s, frames at max_det %d" % (len(rows), len(imgs), dev, time.time() - t0, capped))


def name(a):
    return "%s_on_%s" % (a.source, a.target)


def mine(a):
    from mine_crops import DET_FIELDS, GT_FIELDS, write_frame
    from eval_detector import gt_boxes
    out = BASE / "runs/crop_mining/test"; out.mkdir(parents=True, exist_ok=True)
    guard(out / (name(a) + "_dets.csv"))
    dets = {}
    for r in csv.DictReader(open(BASE / "results/detections" / ("%s_foldall_yolo11s__%s_test.csv" % (a.source, a.target)))):
        dets.setdefault(int(r["frame"]), []).append([float(r[k]) for k in ("x0", "y0", "x1", "y1", "conf")])
    n = Counter()
    with open(out / (name(a) + "_dets.csv"), "w", newline="") as fd, open(out / (name(a) + "_gts.csv"), "w", newline="") as fg:
        wd = csv.DictWriter(fd, DET_FIELDS); wd.writeheader(); wg = csv.DictWriter(fg, GT_FIELDS); wg.writeheader()
        for p in sorted((BASE / "data_yolo" / a.target / "sets/test/images").iterdir()):
            f = int(p.stem.rsplit("_", 1)[1])
            d = np.array(dets[f]) if f in dets else np.zeros((0, 5))
            write_frame(wd, wg, n, a.target, 0, f, f, "", p, d, gt_boxes(str(p)))
    print(dict(n))


def score(a):
    from sklearn.svm import SVC
    out = BASE / "runs/svm/test"; out.mkdir(parents=True, exist_ok=True)
    p_out = out / (name(a) + ".json")
    guard(p_out)
    src = argparse.Namespace(tag=a.tag, site=a.source, backbone=a.backbone, fragments=False, min_conf=a.min_conf, mine_dir=None, emb_dir=None, score_dir=None)
    R, X, gts = C.load(src)
    Z = np.load(C.score_path(src)); E = C.Eval(R, gts)
    rep = json.loads(C.score_path(src).with_suffix(".report.json").read_text())
    su = rep["setups"][a.setup]; setting = su["chosen"]; t = su["at_chosen"]["threshold"]
    k0, c0 = setting.split("_"); c0 = float(c0)
    s_oof = Z["A_" + setting] if a.setup == "hierarchical" else C.multi_scores(Z["M_" + setting])[0]
    assert abs(E.threshold(s_oof, [0, 1, 2, 3, 4]) - t) < 1e-9
    tgt = argparse.Namespace(tag="test", site=name(a), backbone=a.backbone, fragments=False, min_conf=a.min_conf, mine_dir=None, emb_dir=None, score_dir=None)
    RT, XT, gT = C.load(tgt)
    for r in RT + gT:                       # test frames are independent; every frame is its own copy group
        r["group"] = r["frame"]
    idx, lab, w = C.training_rows(R, -1, False)
    print("final training rows", dict(Counter(lab.tolist())), "setting", setting, "threshold", t)
    def fit(kind, kern, c):
        return C.fit_one(kind, -1, kern, c, np.concatenate([X, XT]), idx, lab, w, np.arange(len(X), len(X) + len(XT)))[1]
    if a.setup == "hierarchical":
        sc = fit("A", k0, c0)
        kb, cb = rep["svm_b"]["setting"].split("_")
        cls = np.where(fit("B", kb, float(cb)) >= 0, "coal", "gangue")
    else:
        sc, cls = C.multi_scores(fit("M", k0, c0))
    test = {(r["site"], int(r["frame"])) for r in csv.DictReader(open(BASE / "results/split_manifest.csv")) if r["split"] == "test"}
    prim = {(r["site"], int(r["frame"])) for r in csv.DictReader(open(BASE / "results/split_manifest.csv")) if r["split"] == "test" and r["primary_eval"] == "1"}
    res = dict(source=a.source, target=a.target, backbone=a.backbone, setup=a.setup, setting=setting, threshold=t, train_rows=len(idx), sets={})
    for nm, keep in (("deduplicated_test", lambda f: (a.target, f) in prim), ("full_test", lambda f: True)):
        ri = [i for i, r in enumerate(RT) if keep(int(r["frame"]))]
        gi = [g for g in gT if keep(int(g["frame"]))]
        Es = C.Eval([RT[i] for i in ri], gi); s = sc[ri]
        c = Es.counts(s, t, [0]); c["macro_f1_cg"] = C.f1(Es, s >= t, cls[ri], [0])
        d = Es.counts(s, -np.inf, [0])                                   # detector alone: every detection kept
        c["detector"] = {k: d[k] for k in ("fo_A", "fo_B", "fo_boxes", "cg_flagged", "cg_boxes")}
        rng = np.random.default_rng(C.SEED); gr = np.array(sorted({int(g["frame"]) for g in gi})); b = {"e2e_A": [], "e2e_B": [], "fa_rate": []}
        for _ in range(1000):
            q = Es.counts(s, t, [0], Counter(rng.choice(gr, len(gr)).tolist()))
            b["e2e_A"].append(q["fo_A"] / max(1, q["fo_boxes"])); b["e2e_B"].append(q["fo_B"] / max(1, q["fo_boxes"])); b["fa_rate"].append(q["fa_rate"])
        c["bootstrap_95"] = {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in b.items()}
        c["frames_in_set"] = len({f for q, f in test if q == a.target and keep(f)})
        res["sets"][nm] = c
        print(nm, json.dumps({k: v for k, v in c.items() if k != "bootstrap_95"}))
    p_out.write_text(json.dumps(res, indent=1))
    with open(out / (name(a) + "_detections.csv"), "w", newline="") as fh:       # for the figures
        wr = csv.writer(fh); wr.writerow(["frame", "x0", "y0", "x1", "y1", "conf", "label", "a_class", "best_iou", "fo_score", "flag", "cls"])
        for r, s_, k_ in zip(RT, sc, cls):
            wr.writerow([r["frame"], r["x0"], r["y0"], r["x1"], r["y1"], r["conf"], r["label"], r["a_class"], r["best_iou"], "%.6f" % s_, int(s_ >= t), k_])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["detect", "mine", "score"])
    ap.add_argument("--source", required=True); ap.add_argument("--target", required=True)
    ap.add_argument("--backbone"); ap.add_argument("--setup"); ap.add_argument("--tag", default="det1280")
    ap.add_argument("--min-conf", type=float, default=0.01)
    a = ap.parse_args()
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()
