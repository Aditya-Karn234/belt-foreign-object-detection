# Two-stage detection and classification of coal, gangue and foreign objects (DsCGF, cross-site)

Finds every object on a conveyor-belt image with a class-agnostic detector, then decides whether it is coal, gangue or a
foreign object from frozen image embeddings and SVMs. Two mine sites of the public DsCGF dataset, Guobei (DsCGF-1) and
Wangjialing (DsCGF-5), are used for same-site and cross-site evaluation.

This repository holds code, documentation and small result tables only. Dataset images, crops, embeddings, model weights
and job logs are not tracked.

## Method
1. **Data audit and cleaning**: copied frames, near-copies, misaligned labels, temporal buffers (`docs/DATASET.md`).
2. **Stage 1**: YOLO11s at 1280 px, one class ("object"), five contiguous folds per site plus one model on all kept data.
3. **Stage 2**: crop each detection (10% margin, letterbox to 224 px), embed with a frozen backbone, classify with a hierarchical
   pair of SVMs or one multiclass SVM.
4. **Operating point**: threshold so that 95% of detector-found foreign objects are flagged on out-of-fold data; fixed before any result.
5. **Selection**: from out-of-fold results of both sites only, written into `docs/DECISIONS.md` ("FINAL SELECTION") before the test
   sets were used. Each test set is evaluated once per training site.

Selected: DINOv2 ViT-S/14 embeddings, single four-class SVM.

## Results (deduplicated test sets)
FO = foreign object. Rule A: IoU >= 0.5. Unmatched alarms are flagged detections that match no label.

| Trained on | Tested on | FO caught (rule A) | Coal and gangue flagged | Unmatched alarms per frame |
|---|---|---|---|---|
| Wangjialing | Wangjialing | 143/155 (92.3%) | 0.40% | 0.03 |
| Guobei | Guobei | 85/106 (80.2%) | 16.75% | 1.74 |
| Wangjialing | Guobei | 98/106 (92.5%) | 0.00% | 4.25 |
| Guobei | Wangjialing | 66/155 (42.6%) | 39.4% | 3.23 |

Intervals, rule B, per-fold and out-of-fold results: `results/final_test/`, `results/oof_recall_fa_curve.csv`, `docs/PROGRESS.md`.
Main caveats: few distinct foreign objects; splits are temporal, not object-disjoint; the 95% threshold at Guobei is set by a
few hard objects of one fold; the Guobei test frames hold far fewer objects than its training frames; the Guobei test set was
used in an earlier project by the same team.

## Layout
- `code/`: all scripts; `*.sh` are PBS job scripts.
- `docs/DECISIONS.md`: every decision with its date and reason. `docs/PROGRESS.md`: log, newest first. `docs/DATASET.md`,
  `docs/HPC_NOTES.md`, `docs/REFERENCES.md`.
- `results/`: split manifest, folds, detector evaluations, audit, test results, `compute_log.csv` (every job's time and resources),
  `backbone_lock.csv` (pinned weight commits and checksums).
- `requirements.env311.lock.txt`: package versions of the training environment; `requirements.lock.txt`: of the data-check environment.

## Steps
Paths in the scripts are absolute for the cluster used; adapt them first.
1. Place DsCGF-1 and DsCGF-5 in the project folder.
2. `code/make_manifest.py` (splits), `code/make_folds.py` (folds), `code/make_yolo_data.py`.
3. `code/train_detector.sh` per site and fold, then `code/eval_detector.sh` (both rules).
4. `code/fetch_backbones.py`, `code/mine_crops.sh`, `code/embed_crops.sh` or `code/embed_crops_cpu.sh`.
5. `code/classify.sh` per site and backbone (out-of-fold fits and report).
6. Record the selection in `docs/DECISIONS.md`, then `code/final_test.sh` per training and test site. It refuses to run without
   the recorded selection and never overwrites a result.
7. `code/make_figures.py curves maps test_curves gallery` draws the figures.

## Licences and credit
DsCGF: Lv, Wang and Xu, 2024, CC BY 4.0 (DOIs 10.5281/zenodo.13268358 and 10.5281/zenodo.13255355). Ultralytics YOLO is
AGPL-3.0. DINOv2 is Apache-2.0 in its official repository; the tag of the downloaded checkpoint's configuration disagrees.
