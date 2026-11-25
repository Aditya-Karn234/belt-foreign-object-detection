"""Report figures drawn from saved results (docs/DECISIONS.md "Example figures", "Embedding figures").
    env311/bin/python code/make_figures.py architecture detector
Outputs results/figures/report/*.png (not tracked: some contain dataset frames). Colours: documented colourblind-checked
palette (blue, orange, aqua); identity is also carried by position, marker shape or direct labels.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
OUT = BASE / "results/figures/report"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / (name + ".png")); plt.close(fig); print("wrote", name)


def architecture():
    fig, ax = plt.subplots(figsize=(7.2, 2.9)); ax.set_xlim(0, 120); ax.set_ylim(0, 46); ax.axis("off")

    def box(x, y, w, h, t, fc="white", ec=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fc, ec=ec, lw=0.9, zorder=3))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.8, color=INK, zorder=4)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=INK, zorder=2, shrinkA=0, shrinkB=0))
    for x, w, fc, ec, t in ((16, 28, "#eef5fd", BLUE, "Stage 1: detection\n(class-agnostic)"), (47, 72, "#fef4ee", ORANGE, "Stage 2: classification of each detection")):
        ax.add_patch(FancyBboxPatch((x, 2), w, 42, boxstyle="round,pad=0,rounding_size=1.5", fc=fc, ec=ec, lw=0.8, ls="--"))
        ax.text(x + w / 2, 42, t, ha="center", va="top", fontsize=7.4, fontweight="bold", color=INK)
    box(0.5, 18, 12, 10, "Belt\nframe")
    box(18.5, 17, 23, 12, "YOLO11s, one class\n(\u201cobject\u201d)\ninput 1280 px")
    box(50, 17, 22, 12, "Crop (10% margin),\nletterbox 224 px,\npretrained backbone")
    box(78, 22, 17, 12, "SVM-A:\nforeign object\nvs rest")
    box(78, 5, 17, 10, "SVM-B:\ncoal vs gangue")
    box(102, 22, 15.5, 12, "Foreign-\nobject\nalarm", "#fde3d5", ORANGE)
    box(102, 5, 15.5, 10, "Coal or\ngangue", "white", MUTED)
    arrow((12.5, 23), (18.5, 23)); arrow((41.5, 23), (50, 23)); arrow((72, 24), (78, 27)); arrow((95, 28), (102, 28))
    arrow((86.5, 22), (86.5, 15)); arrow((95, 10), (102, 10))
    ax.text(85.5, 18.4, "not flagged", fontsize=6.2, color=MUTED, ha="right", va="center")
    ax.text(98.5, 30.2, "flagged", fontsize=5.4, color=MUTED, ha="center", va="center")
    save(fig, "fig_architecture")


def detector():
    """Out-of-fold foreign-object recall of the class-agnostic detector, every fold, rules A and B (conf 0.001)."""
    sites = [("guobei", "Guobei"), ("wangjialing", "Wangjialing")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, (s, lab) in zip(axes, sites):
        for k in range(5):
            d = json.loads((BASE / "results/detector_eval" / ("%s_fold%d_yolo11s__fold%d_val.json" % (s, k, k))).read_text())
            r = [x for x in d["rule_b"]["ioa_0.5"] if x["conf"] == 0.001][0]
            a, b = r["A_found"] / r["fo_boxes"], r["B_caught"] / r["fo_boxes"]
            ax.plot([k - 0.13, k + 0.13], [a, b], color="#c9c9c9", lw=1.2, zorder=1)
            ax.plot(k + 0.13, b, marker="s", ms=7, color=AQUA, mec="white", mew=1, zorder=3, ls="", label="Rule B (object-level alarm)" if k == 0 else None)
            ax.plot(k - 0.13, a, marker="o", ms=7, color=BLUE, mec="white", mew=1, zorder=4, ls="", label="Rule A (IoU ≥ 0.5)" if k == 0 else None)
            ax.annotate("n=%d" % r["fo_boxes"], (k, 0.02), ha="center", fontsize=7, color=MUTED)
        ax.set_ylim(0, 1.04); ax.set_xlim(-0.5, 4.5); ax.set_xticks(range(5)); ax.set_xlabel("Held-out fold"); ax.set_title(lab, fontsize=9, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    axes[0].set_ylabel("Foreign-object recall")
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.12), fontsize=7.5, handletextpad=0.2)
    save(fig, "fig_detector_recall")

BACK = [("vit_small_patch14_dinov2.lvd142m", "DINOv2 ViT-S/14", BLUE, "-"), ("resnet50.a1_in1k", "ResNet-50", ORANGE, "--"), ("convnext_tiny.fb_in1k", "ConvNeXt-Tiny", AQUA, "-.")]


def curves():
    """Out-of-fold false-alarm rate against recall of detector-found foreign objects (both distinct-weighted),
    hierarchical set-up at each backbone's chosen setting; the 95% operating point is marked."""
    import argparse
    import numpy as np
    sys.path.insert(0, str(BASE / "code"))
    import classify as C
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    table = []
    for ax, (site, lab) in zip(axes, [("guobei", "Guobei"), ("wangjialing", "Wangjialing")]):
        for b, nm, col, ls in BACK:
            a = argparse.Namespace(tag="det1280", site=site, backbone=b, fragments=False, min_conf=0.01, mine_dir=None, emb_dir=None, score_dir=None)
            rp = C.score_path(a).with_suffix(".report.json")
            if not rp.exists():
                print("missing", rp.name); continue
            su = json.loads(rp.read_text())["setups"]["hierarchical"]
            R, _, g = C.load(a); E = C.Eval(R, g); s = np.load(C.score_path(a))["A_" + su["chosen"]]
            o = np.argsort(-s, kind="stable")
            rec = np.cumsum(E.tw[o]) / E.tw.sum()
            cg = np.where(E.cg & (E.agt >= 0), E.gw[E.agt], 0.0)
            den = E.gw[np.isin(E.gcls, ["coal", "gangue"])].sum()
            fa = np.cumsum(cg[o]) / den
            first = np.unique(rec, return_index=True)[1]
            ax.plot(rec[first], np.maximum(fa[first], 1e-5) * 100, color=col, ls=ls, lw=1.6, label=nm)
            t = su["at_chosen"]["threshold"]
            ok = int((s >= t).sum()) - 1
            assert abs(fa[ok] - su["at_chosen"]["fa_rate"]) < 1e-9, (fa[ok], su["at_chosen"]["fa_rate"])
            ax.plot(rec[ok], fa[ok] * 100, "o", ms=6.5, color=col, mec="white", mew=1, zorder=4)
            for q in (0.5, 0.7, 0.8, 0.85, 0.9, 0.95):
                i = int(np.searchsorted(rec, q - 1e-9)); table.append([site, b, q, rec[i], fa[i]])
        ax.set_yscale("log"); ax.set_ylim(0.005, 100); ax.set_xlim(0.4, 1.005); ax.axvline(0.95, color=MUTED, lw=0.7, ls=":")
        ax.set_yticks([0.01, 0.1, 1, 10, 100]); ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
        ax.set_title(lab, fontsize=9); ax.set_xlabel("Recall of detector-found foreign objects"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0); ax.minorticks_off()
    axes[0].set_ylabel("Coal and gangue flagged (%)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=7.5)
    save(fig, "fig_oof_curves")
    with open(BASE / "results/oof_recall_fa_curve.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["site", "backbone", "recall_target", "recall_reached", "fa_rate"]); w.writerows([r[:3] + ["%.6f" % r[3], "%.6f" % r[4]] for r in table])


CREDIT = "Images: DsCGF (Lv, Wang & Xu, 2024), CC BY 4.0"
COLS = {"foreign_object": "#d62828", "coal": "#e9b200", "gangue": "#1e9e57", "background": "#666666"}


def _sel():
    import re
    m = re.findall(r"FINAL SELECTION: backbone=(\S+) setup=(\S+)", (BASE / "docs/DECISIONS.md").read_text())
    return m[-1]


def maps():
    """t-SNE (perplexity 30, 1000 iterations, PCA init, seed 0) and PCA of out-of-fold crop embeddings of the selected backbone:
    every foreign_object crop plus an equal-size random sample (seed 0) of coal, gangue and background, per site and both."""
    import argparse
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    sys.path.insert(0, str(BASE / "code"))
    import classify as C
    back = _sel()[0]; P = {}
    for site in ("guobei", "wangjialing"):
        a = argparse.Namespace(tag="det1280", site=site, backbone=back, fragments=False, min_conf=0.01, mine_dir=None, emb_dir=None, score_dir=None)
        R, X, _ = C.load(a); lab = np.array([r["label"] for r in R]); rng = np.random.default_rng(0)
        n = int((lab == "foreign_object").sum()); idx = []
        for c in COLS:
            i = np.where(lab == c)[0]
            idx += (i if c == "foreign_object" else np.sort(rng.choice(i, min(n, len(i)), replace=False))).tolist()
        P[site] = (X[idx], lab[idx]); print(site, n, {c: int((lab[idx] == c).sum()) for c in COLS})
    for kind in ("tsne", "pca"):
        fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
        for ax, (sites, t) in zip(axes, ((["guobei"], "Guobei"), (["wangjialing"], "Wangjialing"), (["guobei", "wangjialing"], "Both sites"))):
            X = np.concatenate([P[q][0] for q in sites]); lab = np.concatenate([P[q][1] for q in sites]); st = np.concatenate([[q] * len(P[q][1]) for q in sites])
            Y = TSNE(2, perplexity=30, max_iter=1000, init="pca", random_state=0, n_jobs=8).fit_transform(X) if kind == "tsne" else PCA(2, random_state=0).fit_transform(X)
            o = np.random.default_rng(0).permutation(len(Y))
            if len(sites) == 1:
                for c, m in (("background", "x"), ("coal", "s"), ("gangue", "^"), ("foreign_object", "o")):
                    q = o[lab[o] == c]; ax.scatter(Y[q, 0], Y[q, 1], s=5, marker=m, c=COLS[c], lw=0.5 if m == "x" else 0, alpha=0.75, label=c.replace("_", " "))
                if sites == ["guobei"]:
                    han = ax.get_legend_handles_labels()
            else:
                for q_, m in (("guobei", "o"), ("wangjialing", "^")):
                    q = o[st[o] == q_]; ax.scatter(Y[q, 0], Y[q, 1], s=5, marker=m, lw=0, alpha=0.75, c=[COLS[c] for c in lab[q]])
                ax.set_xlabel("circle: Guobei; triangle: Wangjialing", fontsize=6.5, color=MUTED, labelpad=2)
            ax.set_title(t, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        fig.legend(*han, loc="lower center", ncol=4, frameon=False, fontsize=8, markerscale=2.2, bbox_to_anchor=(0.5, -0.07)); fig.tight_layout(w_pad=0.4)
        save(fig, "fig_" + kind)


def _test(pair):
    rows = list(csv.DictReader(open(BASE / "runs/svm/test" / (pair + "_detections.csv"))))
    mine = {(r["frame"], r["x0"], r["y0"], r["x1"], r["y1"]): r for r in csv.DictReader(open(BASE / "runs/crop_mining/test" / (pair + "_dets.csv")))}
    gts = {}
    for g in csv.DictReader(open(BASE / "runs/crop_mining/test" / (pair + "_gts.csv"))):
        gts.setdefault(g["frame"], []).append((g["gt"], g["class"], [float(v) for v in g["gt_key"].split(":")[1].split(",")]))
    for r in rows:
        m = mine[(r["frame"], r["x0"], r["y0"], r["x1"], r["y1"])]
        r.update(a_gt=m["a_gt"], b_gts=m["b_gts"], img=m["img"], box=[float(r[k]) for k in ("x0", "y0", "x1", "y1")], s=float(r["fo_score"]), fl=r["flag"] == "1")
    return rows, gts


def _pick(pair):
    """Fixed selection rules (docs/DECISIONS.md); returns {title: (frame, focus box or None)}."""
    import numpy as np
    rows, gts = _test(pair); rng = np.random.default_rng(0); out = []
    hitA = {(r["frame"], r["a_gt"]) for r in rows if r["fl"] and r["a_class"] == "foreign_object"}
    hitB = {(r["frame"], j) for r in rows if r["fl"] for j in r["b_gts"].split(";") if j}
    fo = [(f, g, b) for f in sorted(gts, key=int) for g, c, b in gts[f] if c == "foreign_object"]
    fr = sorted({f for f, _, _ in fo}, key=int)
    for f in rng.choice(fr, 2, replace=False):
        out.append(("Random frame with a foreign object", str(f), None))
    top = lambda q: max(q, key=lambda r: r["s"]) if q else None
    r = top([r for r in rows if r["fl"] and r["a_class"] == "foreign_object"]); out.append(("Highest-scoring correct alarm", r["frame"], r["box"])) if r else None
    miss = [x for x in fo if (x[0], x[1]) not in hitA and (x[0], x[1]) not in hitB]
    if miss:
        f, g, b = miss[int(rng.integers(len(miss)))]; out.append(("Missed foreign object (random of %d)" % len(miss), f, b))
    r = top([r for r in rows if r["fl"] and r["a_class"] in ("coal", "gangue")]); out.append(("Highest-scoring false alarm on %s" % r["a_class"], r["frame"], r["box"])) if r else None
    r = top([r for r in rows if r["fl"] and r["a_class"] == "" and not r["b_gts"]]); out.append(("Highest-scoring unmatched alarm", r["frame"], r["box"])) if r else None
    q = [x for x in fo if (x[0], x[1]) in hitB and (x[0], x[1]) not in hitA]
    if q:
        f, g, b = q[int(rng.integers(len(q)))]; out.append(("Caught under rule B only (random of %d)" % len(q), f, b))
    return rows, gts, out


def gallery():
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    for pair in ("guobei_on_guobei", "wangjialing_on_wangjialing", "guobei_on_wangjialing", "wangjialing_on_guobei"):
        if not (BASE / "runs/svm/test" / (pair + "_detections.csv")).exists():
            print("missing", pair); continue
        rows, gts, picks = _pick(pair); tgt = pair.split("_on_")[1]
        img = {}
        for p in (BASE / "data_yolo" / tgt / "sets/test/images").iterdir():
            img[str(int(p.stem.rsplit("_", 1)[1]))] = p
        n = len(picks); nc = 4; nr = -(-n // nc)
        fig, axes = plt.subplots(nr, nc, figsize=(7.4, 1.72 * nr)); axes = axes.ravel()
        for ax in axes[n:]:
            ax.axis("off")
        for ax, (t, f, foc) in zip(axes, picks):
            im = Image.open(img[f]).convert("RGB"); W, H = im.size
            if foc is None:
                x0, y0, x1, y1 = 0, 0, W, H
            else:
                cx, cy = (foc[0] + foc[2]) / 2, (foc[1] + foc[3]) / 2; h = min(max(max(foc[2] - foc[0], foc[3] - foc[1]) * 1.6, 0.25 * W) * 0.75, H); w = min(h / 0.75, W)
                x0 = min(max(cx - w / 2, 0), W - w); y0 = min(max(cy - h / 2, 0), H - h); x1, y1 = x0 + w, y0 + h
            view = im.crop((int(x0), int(y0), int(x1), int(y1)))
            view.thumbnail((1100, 1100)); ax.imshow(view, extent=(x0, x1, y1, y0)); ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
            hit = {r["a_gt"] for r in rows if r["frame"] == f and r["fl"]} | {j for r in rows if r["frame"] == f and r["fl"] for j in r["b_gts"].split(";") if j}
            for r in rows:
                if r["frame"] != f or float(r["conf"]) < 0.05 and not r["fl"]:
                    continue
                c = "foreign_object" if r["fl"] else r["cls"]
                if c == "background":
                    continue
                b = r["box"]; ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=COLS[c], lw=1.3 if r["fl"] else 0.6, zorder=3 if r["fl"] else 2))
            for g, c, b in gts.get(f, []):
                if c == "foreign_object" and g not in hit:
                    ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#00e5ff", lw=1.3, ls="--", zorder=4))
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t + "\nframe %s" % f, fontsize=5.8, pad=2)
        fig.text(0.01, -0.01, "Red: foreign-object alarm; yellow: coal; green: gangue; dashed cyan: missed foreign object. " + CREDIT, fontsize=5.8, color=MUTED, va="top"); fig.tight_layout(pad=0.4)
        save(fig, "fig_gallery_" + pair)


def test_curves():
    """Test: share of foreign objects the detector found that are flagged vs share of coal and gangue flagged, as the threshold moves
    (deduplicated test, all four source-target pairs); the dot is the source site's fixed threshold. Description only."""
    import numpy as np
    prim = {(r["site"], r["frame"]) for r in csv.DictReader(open(BASE / "results/split_manifest.csv")) if r["split"] == "test" and r["primary_eval"] == "1"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True); tab = []
    for ax, tgt in zip(axes, ("guobei", "wangjialing")):
        for src, col, ls in (("guobei", BLUE, "-"), ("wangjialing", ORANGE, "--")):
            pair = src + "_on_" + tgt
            R = [r for r in csv.DictReader(open(BASE / "runs/svm/test" / (pair + "_detections.csv"))) if (tgt, r["frame"]) in prim]
            J = json.loads((BASE / "runs/svm/test" / (pair + ".json")).read_text()); c = J["sets"]["deduplicated_test"]
            s = np.array([float(r["fo_score"]) for r in R]); ac = np.array([r["a_class"] for r in R])
            fo = np.sort(s[ac == "foreign_object"])[::-1]; cg = np.sort(s[np.isin(ac, ["coal", "gangue"])])[::-1]; ncg = c["cg_boxes"]
            rec = np.arange(1, len(fo) + 1) / len(fo); fa = np.searchsorted(-cg, -fo, side="right") / ncg
            ax.plot(rec, np.maximum(fa * 100, 0.02), color=col, ls=ls, lw=1.6, label="trained on " + src.capitalize())
            tab.append([src, tgt, len(fo)] + ["%.4f" % (np.searchsorted(-cg, -fo[int(np.ceil(q * len(fo))) - 1], side="right") / ncg) for q in (0.8, 0.9, 0.95, 1.0)])
            t = J["threshold"]; r_, f_ = (fo >= t).mean(), (cg >= t).sum() / ncg
            assert int((cg >= t).sum()) == c["cg_flagged"], (pair, (cg >= t).sum(), c["cg_flagged"])
            ax.plot(r_, max(f_ * 100, 0.02), "o", ms=6.5, color=col, mec="white", mew=1, zorder=4)
        ax.set_yscale("log"); ax.set_ylim(0.02, 100); ax.set_xlim(0.3, 1.03); ax.set_yticks([0.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"])
        ax.set_title("Tested on " + tgt.capitalize(), fontsize=9); ax.set_xlabel("Detector-found foreign objects flagged"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0); ax.minorticks_off()
    axes[0].set_ylabel("Coal and gangue flagged (%)"); axes[0].legend(frameon=False, loc="upper left", fontsize=7.5)
    save(fig, "fig_test_curves")
    with open(BASE / "results/final_test/test_curve.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["source", "target", "fo_found", "fa_at_80", "fa_at_90", "fa_at_95", "fa_at_100"]); w.writerows(tab)


def alarm_frames():
    """Share of test frames without a labelled foreign object that contain at least one flagged detection (secondary measure)."""
    prim = {(r["site"], r["frame"]) for r in csv.DictReader(open(BASE / "results/split_manifest.csv")) if r["split"] == "test" and r["primary_eval"] == "1"}
    with open(BASE / "results/final_test/alarm_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["source", "target", "frames_without_fo", "with_alarm", "frames_with_fo", "with_alarm_fo"])
        for src, tgt in (("guobei", "guobei"), ("wangjialing", "wangjialing"), ("guobei", "wangjialing"), ("wangjialing", "guobei")):
            pair = src + "_on_" + tgt
            fo = {g["frame"] for g in csv.DictReader(open(BASE / "runs/crop_mining/test" / (pair + "_gts.csv"))) if g["class"] == "foreign_object"}
            al = {r["frame"] for r in csv.DictReader(open(BASE / "runs/svm/test" / (pair + "_detections.csv"))) if r["flag"] == "1" and r["label"] != "unknown"}
            fr = {f for s, f in prim if s == tgt}
            row = [src, tgt, len(fr - fo), len((fr - fo) & al), len(fr & fo), len(fr & fo & al)]; w.writerow(row); print(row)


def pipeline():
    """One test frame through both stages (Wangjialing-trained, the first random gallery frame of that pair: fixed by the gallery rule)."""
    from PIL import Image
    pair = "wangjialing_on_wangjialing"; rows, gts, picks = _pick(pair); f = picks[0][1]
    p = [q for q in (BASE / "data_yolo/wangjialing/sets/test/images").iterdir() if str(int(q.stem.rsplit("_", 1)[1])) == f][0]
    im = Image.open(p).convert("RGB"); W, H = im.size
    D = sorted([r for r in rows if r["frame"] == f and (float(r["conf"]) >= 0.05 or r["fl"])], key=lambda r: -float(r["conf"]))[:6]
    n = max(1, len(D)); fig = plt.figure(figsize=(7.4, 1.9)); gs = fig.add_gridspec(n, 4, hspace=0.75, wspace=0.08, width_ratios=[1, 1, 0.75, 1])
    for k, (col, t) in enumerate(((0, "Input frame"), (1, "Stage 1: objects, no class"), (3, "Stage 2: output"))):
        ax = fig.add_subplot(gs[:, col]); ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=7.5)
        for r in D if k else []:
            c = "white" if k == 1 else COLS["foreign_object" if r["fl"] else r["cls"]]
            b = r["box"]; ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=1.3))
    for k, r in enumerate(D):
        ax = fig.add_subplot(gs[k, 2]); b = r["box"]; mx, my = 0.1 * (b[2] - b[0]), 0.1 * (b[3] - b[1])
        ax.imshow(im.crop((int(max(0, b[0] - mx)), int(max(0, b[1] - my)), int(min(W, b[2] + mx)), int(min(H, b[3] + my))))); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("%s, FO score %.2f" % ("FO alarm" if r["fl"] else r["cls"], r["s"]), fontsize=6, color=INK, pad=2)
    fig.text(0.12, -0.02, "Third column: the crops sent to the classifier. " + CREDIT, fontsize=5.8, color=MUTED)
    save(fig, "fig_pipeline")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        globals()[n]()
