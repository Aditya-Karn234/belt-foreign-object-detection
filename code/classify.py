"""Out-of-fold SVM classification of embedded detections: hierarchical (SVM-A, SVM-B) vs single multiclass SVM.
Settings: docs/DECISIONS.md "SVM pipeline and grid" (PROPOSED until the owner approves it; `fit` refuses to run on real
data until DECISIONS.md holds the line in APPROVAL below).

    env311/bin/python code/classify.py fit    --tag det1280 --site guobei --backbone resnet50.a1_in1k [--fragments]
    env311/bin/python code/classify.py report --tag det1280 --site guobei --backbone resnet50.a1_in1k [--fragments]

fit: for every held-out fold k, trains on detections of the other folds whose frame is not purged for k, and scores all
detections of fold k. Training rows:
  coal, gangue, background: one copy per copy group (lowest training frame), then at most CAP per class (seed 0)
  foreign_object: every copy, each weighted 1 / (training crops of the same distinct box); with --fragments, fragment
  crops are added as foreign_object
  unknown, excluded (and fragment without --fragments): not used
SVM-A: foreign_object vs coal + gangue + background; half the weight on foreign_object, a sixth on each other class.
SVM-B: coal vs gangue, equal class weight. Single: 4-class one-vs-one SVC, equal class weight; its foreign_object score
is the smallest of its three pairwise foreign_object margins (a one-vs-rest SVM would equal SVM-A by construction).
report: pooled out-of-fold scores; the threshold flags 95% of rule-A-matched foreign_object (each distinct box has
weight 1); false alarms, end-to-end A / B recall; settings chosen by lowest false-alarm rate; a cross-fitted estimate in
which each fold's settings and threshold come from the other four folds; copy-group bootstrap intervals.
Test is never read.
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
APPROVAL = "SVM pipeline and grid: APPROVED"
GRID = [("linear", c) for c in (0.1, 1, 10, 100)] + [("rbf", c) for c in (1, 10, 100)]   # rbf: gamma="scale"
CAP, SEED, RECALL = 10000, 0, 0.95
FO, NON = "foreign_object", ("coal", "gangue", "background")
CLASSES = ["background", "coal", "foreign_object", "gangue"]     # sklearn's (sorted) order


def load(a):
    mine, embd = Path(a.mine_dir or BASE / "runs/crop_mining" / a.tag), Path(a.emb_dir or BASE / "runs/embeddings" / a.tag)
    rows = list(csv.DictReader(open(mine / (a.site + "_dets.csv"))))
    gts = list(csv.DictReader(open(mine / (a.site + "_gts.csv"))))
    order = np.load(embd / (a.site + "_rows.npy"))
    X = np.load(embd / ("%s__%s.npy" % (a.site, a.backbone)))
    if len(X) != len(order):
        sys.exit("embeddings and row list differ in length")
    keep = np.array([float(rows[i]["conf"]) >= a.min_conf for i in order])
    return [rows[i] for i in order[keep]], X[keep], gts


def training_rows(R, k, fragments):
    """Indices, labels and distinct-box weights of the training rows for held-out fold k."""
    cand = [i for i, r in enumerate(R) if int(r["fold"]) != k and str(k) not in r["purged_for"].split(";")]
    first = {}
    for i in cand:
        g = R[i]["group"]; first[g] = min(first.get(g, 1 << 60), int(R[i]["frame"]))
    rng = np.random.default_rng(SEED)
    idx, lab, w = [], [], []
    for c in NON:
        sel = [i for i in cand if R[i]["label"] == c and int(R[i]["frame"]) == first[R[i]["group"]]]
        if len(sel) > CAP:
            sel = sorted(rng.choice(sel, CAP, replace=False).tolist())
        idx += sel; lab += [c] * len(sel); w += [1.0] * len(sel)
    fo = [i for i in cand if R[i]["label"] == FO or (fragments and R[i]["label"] == "fragment")]
    n = Counter(R[i]["gt_key"] for i in fo)
    idx += fo; lab += [FO] * len(fo); w += [1.0 / n[R[i]["gt_key"]] for i in fo]
    return np.array(idx), np.array(lab), np.array(w)


def balance(y, w, share):
    """Scale w so that class c carries share[c] of the total weight, with mean weight 1."""
    out = w.copy()
    for c, s in share.items():
        m = y == c
        out[m] *= s / w[m].sum()
    return out * len(y) / out.sum()


def fit_one(kind, k, kernel, C, X, idx, lab, w, te):
    from sklearn.svm import SVC
    t0 = time.time()
    mk = lambda: SVC(kernel=kernel, C=C, gamma="scale", cache_size=2000, decision_function_shape="ovo")
    if kind == "A":
        s = balance(lab, w, {FO: 0.5, **{c: 1 / 6 for c in NON}})
        m = mk().fit(X[idx], lab == FO, sample_weight=s)
        out = m.decision_function(X[te])
    elif kind == "B":
        q = np.isin(lab, ["coal", "gangue"])
        m = mk().fit(X[idx][q], lab[q] == "coal", sample_weight=balance(lab[q], w[q], {"coal": 0.5, "gangue": 0.5}))
        out = m.decision_function(X[te])
    else:
        m = mk().fit(X[idx], lab, sample_weight=balance(lab, w, {c: 0.25 for c in CLASSES}))
        assert list(m.classes_) == CLASSES
        out = m.decision_function(X[te])                         # N x 6, pairs in itertools.combinations order
    return (kind, kernel, C, k), out, dict(fit_s=time.time() - t0, n_train=len(idx), n_sv=int(m.n_support_.sum()))


def fit(a):
    if not a.synthetic and APPROVAL not in (BASE / "docs/DECISIONS.md").read_text():
        sys.exit("SVM grid not approved in docs/DECISIONS.md; refusing to train")
    from joblib import Parallel, delayed
    R, X, _ = load(a)
    fold = np.array([int(r["fold"]) for r in R])
    tasks = []
    for k in range(5):
        idx, lab, w = training_rows(R, k, a.fragments)
        te = np.where(fold == k)[0]
        print("fold", k, "train", dict(Counter(lab.tolist())), "distinct FO", len({R[i]["gt_key"] for i, l in zip(idx, lab) if l == FO}),
              "score", len(te), flush=True)
        tasks += [(kind, k, kernel, C, X, idx, lab, w, te) for kind in "ABM" for kernel, C in GRID]
    res = Parallel(n_jobs=int(os.environ.get("NCPUS", "2")), verbose=1)(delayed(fit_one)(*t) for t in tasks)
    S, info = {}, {}
    for (kind, kernel, C, k), out, d in res:
        nm = "%s_%s_%g" % (kind, kernel, C)
        S.setdefault(nm, np.full((len(R),) + out.shape[1:], np.nan))[fold == k] = out
        info["%s_fold%d" % (nm, k)] = d
    for v in S.values():
        assert np.isfinite(v).all()
    p = score_path(a); p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **S)
    p.with_suffix(".fit.json").write_text(json.dumps(info, indent=1))
    print("wrote", p)


def score_path(a):
    d = Path(a.score_dir) if a.score_dir else BASE / "runs/svm" / a.tag
    return d / ("%s__%s%s.npz" % (a.site, a.backbone, "__frag" if a.fragments else ""))


PAIRS = list(itertools.combinations(range(4), 2))


def multi_scores(D):
    """4-class one-vs-one margins -> (foreign_object score, non-foreign_object class: 'coal' / 'gangue' / 'background')."""
    fo = CLASSES.index(FO)
    m = [D[:, p] if i == fo else -D[:, p] for p, (i, j) in enumerate(PAIRS) if fo in (i, j)]
    votes = np.zeros((len(D), 4)); marg = np.zeros((len(D), 4))
    for p, (i, j) in enumerate(PAIRS):
        if fo in (i, j):
            continue
        votes[:, i] += D[:, p] > 0; votes[:, j] += D[:, p] <= 0
        marg[:, i] += D[:, p]; marg[:, j] -= D[:, p]
    votes[:, fo] = -1
    best = (votes + 1e-3 * np.tanh(marg)).argmax(1)
    return np.min(m, axis=0), np.array(CLASSES)[best]


class Eval:
    """Arrays for scoring detections (optionally a subset of folds / resampled copy groups through row weights)."""

    def __init__(self, R, gts):
        self.n = len(R)
        self.fold = np.array([int(r["fold"]) for r in R])
        self.group = np.array([int(r["group"]) for r in R])
        self.ac = np.array([r["a_class"] for r in R])
        self.b = np.array([bool(r["b_gts"]) for r in R])
        self.fo = self.ac == FO
        self.cg = np.isin(self.ac, ["coal", "gangue"])
        self.gfold = np.array([int(g["fold"]) for g in gts])
        self.ggroup = np.array([int(g["group"]) for g in gts])
        self.gcls = np.array([g["class"] for g in gts])
        cnt = Counter((g["fold"], g["gt_key"]) for g in gts)
        self.gw = np.array([1.0 / cnt[(g["fold"], g["gt_key"])] for g in gts])          # distinct box: weight 1 in total
        pos = {(g["frame"], g["gt"]): i for i, g in enumerate(gts)}
        self.gkey = np.array([hash((g["fold"], g["gt_key"])) for g in gts])
        self.agt = np.array([pos[(r["frame"], r["a_gt"])] if r["a_gt"] != "" else -1 for r in R])
        self.bp = [(i, pos[(r["frame"], j)]) for i, r in enumerate(R) for j in r["b_gts"].split(";") if j]
        # threshold weight of an A-matched FO: 1 / A-matched copies of the same distinct box
        c2 = Counter(self.gkey[self.agt[self.fo]].tolist())
        self.tw = np.zeros(self.n); self.tw[self.fo] = [1.0 / c2[int(v)] for v in self.gkey[self.agt[self.fo]]]
        frames = {(int(g["fold"]), g["frame"]) for g in gts} | {(int(r["fold"]), r["frame"]) for r in R}
        self.frames = Counter(f for f, _ in frames)

    def threshold(self, s, folds):
        m = self.fo & np.isin(self.fold, folds)
        o = np.argsort(-s[m], kind="stable"); c = np.cumsum(self.tw[m][o])
        i = int(np.searchsorted(c, RECALL * c[-1] - 1e-9))
        return float(s[m][o][min(i, len(o) - 1)])

    def counts(self, s, t, folds, gm=None):
        """gm: multiplicity per copy group (bootstrap), as a dict group -> count; None means 1."""
        fl = np.isin(self.fold, folds); gl = np.isin(self.gfold, folds)
        mul = np.ones(self.n) if gm is None else np.array([gm.get(g, 0) for g in self.group], float)
        gmul = np.ones(len(self.gcls)) if gm is None else np.array([gm.get(g, 0) for g in self.ggroup], float)
        flag = (s >= t) & fl
        hitA = np.zeros(len(self.gcls), bool); hitA[self.agt[flag & (self.agt >= 0)]] = True
        hitB = hitA.copy()
        for i, j in self.bp:
            if flag[i]:
                hitB[j] = True
        F = gl & (self.gcls == FO); C = gl & np.isin(self.gcls, ["coal", "gangue"])
        unm = flag & (self.agt < 0) & ~self.b
        W = gmul * self.gw
        key = self.gkey
        dist = lambda h: len(set(key[F & h & (gmul > 0)].tolist()))
        return dict(fo_boxes=float(gmul[F].sum()), fo_A=float(gmul[F & hitA].sum()), fo_B=float(gmul[F & hitB].sum()),
                    fo_distinct=len(set(key[F & (gmul > 0)].tolist())), fo_A_distinct_any=dist(hitA), fo_B_distinct_any=dist(hitB),
                    found_recall=float((mul * self.tw)[flag & self.fo].sum() / max(1e-12, (mul * self.tw)[fl & self.fo].sum())),
                    cg_boxes=float(gmul[C].sum()), cg_flagged=float(gmul[C & hitA].sum()),
                    fa_rate=float(W[C & hitA].sum() / max(1e-12, W[C].sum())),
                    fa_rate_instances=float(gmul[C & hitA].sum() / max(1e-12, gmul[C].sum())),
                    unmatched_alarms=float(mul[unm].sum()), frames=sum(self.frames[f] for f in folds))


def f1(E, flag, cls, folds):
    """Macro-F1 of coal and gangue over rule-A-matched coal/gangue/foreign_object detections (system output at the threshold)."""
    m = (E.cg | E.fo) & np.isin(E.fold, folds)
    pred = np.where(flag, FO, cls)
    w = E.gw[E.agt]
    r = []
    for c in ("coal", "gangue"):
        tp = w[m & (pred == c) & (E.ac == c)].sum(); d = w[m & (pred == c)].sum() + w[m & (E.ac == c)].sum()
        r.append(2 * tp / d if d else 0.0)
    return float(np.mean(r))


def report(a):
    R, _, gts = load(a)
    Z = np.load(score_path(a))
    E = Eval(R, gts)
    allf = [0, 1, 2, 3, 4]
    cands = {"hierarchical": {}, "single": {}}
    bcls = {}
    for kernel, C in GRID:
        nm = "%s_%g" % (kernel, C)
        bcls[nm] = np.where(Z["B_" + nm] >= 0, "coal", "gangue")
        cands["hierarchical"][nm] = (Z["A_" + nm], None)
        cands["single"][nm] = multi_scores(Z["M_" + nm])
    none = np.zeros(E.n, bool)
    best_b = max(bcls, key=lambda n: f1(E, none, bcls[n], allf))          # ties: first in GRID (simplest)
    out = dict(site=a.site, backbone=a.backbone, tag=a.tag, fragments=a.fragments, min_conf=a.min_conf, recall_target=RECALL,
               svm_b=dict(setting=best_b, macro_f1={n: f1(E, none, bcls[n], allf) for n in bcls}), setups={})
    for setup, cs in cands.items():
        res = {}
        for nm, (s, cl) in cs.items():
            t = E.threshold(s, allf)
            c = E.counts(s, t, allf); c["threshold"] = t
            c["macro_f1_cg"] = f1(E, s >= t, bcls[best_b] if cl is None else cl, allf)
            res[nm] = c
        pick = min(res, key=lambda n: res[n]["fa_rate"])                  # ties: first in GRID
        # cross-fitted: settings and threshold for fold k from the other four folds
        cf = defaultdict(float); used = []
        for k in allf:
            oth = [f for f in allf if f != k]
            q = min(cs, key=lambda n: E.counts(cs[n][0], E.threshold(cs[n][0], oth), oth)["fa_rate"])
            t = E.threshold(cs[q][0], oth); used.append([k, q, t])
            c = E.counts(cs[q][0], t, [k])
            for f in ("fo_boxes", "fo_A", "fo_B", "fo_distinct", "fo_A_distinct_any", "fo_B_distinct_any", "cg_boxes", "cg_flagged", "unmatched_alarms", "frames"):
                cf[f] += c[f]
        # copy-group bootstrap at the pooled choice, threshold fixed
        s = cs[pick][0]; t = res[pick]["threshold"]; rng = np.random.default_rng(SEED); gr = np.array(sorted(set(E.ggroup.tolist()) | set(E.group.tolist())))
        bs = defaultdict(list)
        for _ in range(a.boot):
            c = E.counts(s, t, allf, Counter(rng.choice(gr, len(gr)).tolist()))
            for f in ("fa_rate", "found_recall"):
                bs[f].append(c[f])
            bs["e2e_A"].append(c["fo_A"] / max(1, c["fo_boxes"])); bs["e2e_B"].append(c["fo_B"] / max(1, c["fo_boxes"]))
        out["setups"][setup] = dict(chosen=pick, at_chosen=res[pick], all_settings=res,
                                    per_fold={k: E.counts(s, t, [k]) for k in allf}, cross_fitted=dict(cf), cross_fitted_choices=used,
                                    bootstrap_95={f: np.percentile(v, [2.5, 97.5]).tolist() for f, v in bs.items()})
        print(setup, pick, json.dumps({k: round(v, 4) for k, v in res[pick].items()}))
    h, s = (out["setups"][n]["at_chosen"]["fa_rate"] for n in ("hierarchical", "single"))
    out["winner"] = "hierarchical" if h <= s else "single"
    p = score_path(a).with_suffix(".report.json"); p.write_text(json.dumps(out, indent=1))
    print("winner", out["winner"], "fa", h, s, "->", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "report"])
    ap.add_argument("--tag", required=True); ap.add_argument("--site", required=True); ap.add_argument("--backbone", required=True)
    ap.add_argument("--fragments", action="store_true")
    ap.add_argument("--min-conf", type=float, default=0.01)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--mine-dir"); ap.add_argument("--emb-dir"); ap.add_argument("--score-dir")
    ap.add_argument("--synthetic", action="store_true", help="unit test on synthetic embeddings (no approval needed)")
    a = ap.parse_args()
    if a.synthetic and not (a.emb_dir and a.score_dir):
        sys.exit("--synthetic needs --emb-dir and --score-dir")
    fit(a) if a.cmd == "fit" else report(a)


if __name__ == "__main__":
    main()
