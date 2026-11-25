# Decisions log

Each entry records the date, the decision, and the reason.

- 2026-10-16: Main study uses productive-state data only. Reason: the dataset paper describes non-production test images, and the report used productive-state data.
- 2026-10-17: Two-site design, Guobei (DsCGF-1) and Wangjialing (DsCGF-5). Erlintu (DsCGF-4) excluded for now. Reason: download limits and storage; state this as a limitation in the paper.
- 2026-10-17: Foreign-object and coal/gangue transfer tested in both directions (Guobei to Wangjialing, and Wangjialing to Guobei). Reason: avoids conclusions that depend on the source site.
- 2026-10-17: Splits used as released, which are contiguous frame blocks. Boundary buffer to be set after measuring leakage. Reason: neighbouring frames are near-duplicates.
- 2026-10-17: Segmentation stays within-site (Wangjialing) unless DsCGF-2 and -3 are downloaded. Reason: Guobei foreign-object masks are only in those archives.
- 2026-10-17: Python packages are installed only inside project environments (env and env311); /apps is not modified. Reason: administrator policy.
- 2026-10-17: Training runs only after the administrator confirms GPU assignment and exclusive placement. Reason: GPU 0 is in use by other jobs.

## 2026-10-17: Wangjialing train/val buffer at frame 720|721
- Decision: remove train frames 641-720 and val frames 721-800 from all Wangjialing experiments (80 frames per side, 160 frames total, about 13% of the 1200-frame site). Test frames 961-1200 are unchanged.
- Basis: perceptual-hash Hamming distance across the boundary stays below the same-gap train median out to k=60 (4 to 12 vs 23-26), and reaches the baseline at k=80 (22 vs 23). Source: code/boundary_decay.py and code/boundary_decay2.py.
- Visual check (thumbnails): 720|721 shows the same rod and nut, shifted slightly (near-duplicate). 700|741 (41 frames apart) shows the same plank and rod at the same angles in different positions, so the same physical objects appear on both sides. 660|781 (121 frames apart) shows a different scene.
- Limitation: objects can persist on the belt beyond 80 frames, so the split is temporal but not object-disjoint. Options if a reviewer objects: split by time segment, or by object track.
- Still open: decay check for Guobei 8350|8351 and 11928|11929 (checked only to k=5); decay check for Wangjialing 960|961 (checked only to k=5). This decision covers only 720|721.

## 2026-10-17: Guobei boundaries need no buffer (provisional)
- Decision: no buffer at Guobei train|val (8350|8351) or val|test (11928|11929). Wangjialing keeps its 80-frame buffer each side (see the 2026-10-17 Wangjialing entry).
- Basis: phash Hamming distance across each boundary, offsets k = 0 to 200 frames each side (code/boundary_decay_guobei.py, logs/guobei_decay.out). Across-boundary distances: 22-36 at train|val, 22-32 at val|test. Same-gap within-split medians: 26-32 and 23-32. No offset shows excess similarity.
- Caveat: baselines use four frame pairs per gap, so they are noisy.
- Status: provisional. Visual check of one pair per Guobei boundary still pending. The paper must state that the two sites were handled differently and why.

## 2026-10-17: Wangjialing 960|961 needs no buffer
- Decision: no buffer at Wangjialing val|test (960|961). The 80-frame buffer applies only at 720|721.
- Basis: phash Hamming distance across 960|961, offsets k = 0 to 80 (code/boundary_decay_960.py). Across-boundary distances are 18-22. Same-gap val medians are 5-13. No offset shows excess similarity.
- Observation for the paper: val frames are very similar to each other at short gaps. A random frame-level split within val would leak heavily. The project splits by time block, so this doesn't affect the splits, but it should be stated.
- Caveat: baselines use four frame pairs per gap, and the offsets stop at 80 because val and test are only 240 frames each.

## 2026-10-17: Keep pixel-based boundary decisions; state object-persistence caveat
- Decision: keep the boundary decisions as recorded (Wangjialing 720|721 buffered at 80 frames each side; Wangjialing 960|961 and both Guobei boundaries unbuffered). Guobei is no longer provisional.
- Basis: phash decay checks (logs/guobei_decay.out, code/boundary_decay_960.py, code/boundary_decay.py).
- Caveat, to be stated in the paper: the buffers remove pixel-level near-duplicates, not shared objects. A visual control within train (frames 2000|2121, 121 apart) shows the same pieces persisting, and Guobei val|test (11928|11929) shows some pieces carrying across the boundary. The split is temporal, not object-disjoint, at both sites.
- Alternative if a reviewer challenges this: split by time segment or object track (option 3). Not adopted for now.

## 2026-10-17: Permissions stated by project owner
- Pretrained weights may be downloaded on the login node into the project folder. Use TORCH_HOME under the project so weights stay in the designated space.
- Claude Code may run on the login node (agent sessions work).
- GPU jobs may be submitted. The job takes whichever GPU PBS assigns; GPU indices are not hardcoded.
- Written administrator confirmation to be filed here when received.

## 2026-10-17: GPU selection rule
- Stated by project owner: either GPU 0 or GPU 1 may be used, whichever is idle.
- Each job picks the idle GPU when it starts (utilisation below 10% and enough free memory), and sets CUDA_VISIBLE_DEVICES to it. Jobs must not share a busy GPU.
- A pick is a snapshot. Another user may start on the same GPU afterwards, so long jobs should check their GPU's utilisation periodically.

## 2026-10-17: Ignore unknown class
- Decision (stated by project owner): boxes labelled unknown are ignored in training and evaluation. They are not one of the three target classes (coal, gangue, foreign_object).
- Counts affected: Guobei train 10,728, val 4,007, test 0; Wangjialing train 273, val 12, test 17.
- Implementation to decide when the training pipeline is written: dropping the boxes from the targets lets the detector learn those objects as background. Masking their regions out of the loss avoids that. Choose one and record it here.

## 2026-10-17: Unknown regions masked out of the loss
- Decision (stated by project owner): unknown regions are masked out of the training loss, so the detector neither learns them as background nor is penalised for detecting them.
- Evaluation: unknown boxes are excluded from evaluation as well, as decided above.
- Still open: how the mask is applied in the chosen detector (ignore regions, or a per-box weight of zero). Decide when the detector is chosen.

## 2026-11-24: Classification approach: image embeddings plus SVMs
- Decision (stated by project owner): train an embedding model for object images, then classify the embeddings with SVMs. Two set-ups are compared: a hierarchical one (SVM-A: coal or gangue vs foreign_object; then SVM-B: coal vs gangue on the crops not flagged as foreign_object) and a single multiclass SVM over the three classes.
- Order of work: performance first; latency and inference-time reduction come after.
- Still open: crop source (crops cut from detection boxes via results/split_manifest.csv, or the released image_classification crops); whether cross-site transfer stays in scope; whether evaluation covers given crops only or the full pipeline including detection.

## 2026-11-24: Prefer the hierarchical SVM for safety
- Decision (stated by project owner): if the hierarchical set-up performs better, use it, for safety. A missed foreign object is the costliest error, and the hierarchical set-up has its own foreign_object threshold that can be tuned.
- Selection rule, fixed before any results:
  - Primary metric: foreign_object recall at a fixed false-alarm rate (the share of coal and gangue crops flagged as foreign_object). The false-alarm rate is to be set before training and recorded here.
  - The comparison uses validation data only. Test data is evaluated once, for the selected set-up.
  - Hierarchical is chosen if its foreign_object recall at that operating point is at least that of the single SVM. Ties go to hierarchical (proposed; owner to confirm).
  - Secondary check: coal vs gangue macro-F1 is reported for both set-ups. A large loss there would be flagged to the owner before the decision is final.
- Both set-ups are reported in the paper either way.

## 2026-11-24: GPU use and package installs permitted
- Stated by project owner: GPU jobs may be run, and Python packages may be downloaded and installed into the project environments (env311 for training; env for data checks).
- Rules that still apply: installs go only into project environments, never /apps or the shared Anaconda. Downloads happen on the login node, because compute nodes cannot resolve external hosts. GPU jobs follow the GPU selection rule (2026-10-17): pick an idle GPU at start and set CUDA_VISIBLE_DEVICES.
- Installed versions are recorded in a lock file per environment, and each install is logged in PROGRESS.md.
- Written administrator confirmation, if needed, is still to be filed here.

## 2026-11-24: Scope: cross-site, detection plus classification, end-to-end timing
- Decisions (stated by project owner):
  - Cross-site transfer stays in the paper (Guobei to Wangjialing and Wangjialing to Guobei, as decided 2026-10-17).
  - The system does detection and classification: a detector finds objects in the frame, and the embedding model plus SVM(s) classify each detected object.
  - Reported inference time covers both stages, from frame in to labelled boxes out.
- Implications (proposed; owner to confirm):
  - Training crops for the embedding model and SVMs are cut from the detection frames listed in results/split_manifest.csv (kept rows only), so the leakage buffer and split rules apply. The released image_classification crops are not used for the main results.
  - End-to-end foreign_object recall counts objects missed by the detector as misses, so it can only be as high as the detector's recall.
- Still open: detector choice; the false-alarm operating point (see 2026-11-24, hierarchical SVM entry).

## 2026-11-24: Operating point: 95% foreign_object catch rate, false alarms per object
- Decision (stated by project owner): fix the foreign_object catch rate (recall) at 95% and compare false-alarm rates. False alarms are counted per object. This replaces the primary metric in the 2026-11-24 hierarchical SVM entry (which fixed the false-alarm rate instead). The rest of that entry still applies.
- Reason: safety first. The required catch rate is set first, and its cost in false alarms is what gets compared.
- Selection rule, as updated: hierarchical vs single SVM is decided on validation data. At the threshold giving 95% foreign_object recall, the set-up with the lower per-object false-alarm rate wins. Ties go to hierarchical (proposed; owner to confirm).
- Definitions and procedure (proposed; owner to confirm):
  - Per-object false-alarm rate = (coal and gangue objects flagged as foreign_object) / (all coal and gangue objects).
  - Detector boxes that match no labelled object but are flagged as foreign_object are reported as a separate count, so the end-to-end alarm load is visible.
  - The threshold is fixed on validation data and then applied unchanged to test. Test reports the recall actually reached, which may fall below 95%, with bootstrap confidence intervals.
  - In cross-site runs the threshold comes from the source site's validation data, because target labels would not be available in deployment.
  - Also reported: the full recall vs false-alarm curve, and per-frame false alarms as a secondary figure.
- Caveat: test sets have 106 (Guobei) and 160 (Wangjialing) foreign_object boxes, so recall estimates near 95% have wide intervals.

## 2026-11-24: Class-agnostic detector; two SVMs are the planned system
- Decision (stated by project owner): the detector finds objects without labelling them (class-agnostic, a single "object" class). All classification is done by the embedding model and SVMs.
- Reason: keeps the two stages separate, so detection and classification can be measured and timed on their own and together.
- Training targets: coal, gangue and foreign_object boxes are merged into one "object" class. Unknown regions stay masked out of the loss and excluded from evaluation (2026-10-17 decisions still apply). Detections that match an unknown box are ignored, not counted as errors.
- Two SVMs (hierarchical: SVM-A coal or gangue vs foreign_object, then SVM-B coal vs gangue) are the planned system, as the owner confirmed. The single multiclass SVM is trained as the comparison baseline. Under the selection rule (95% recall operating point entry), the single SVM replaces it only if it has a lower per-object false-alarm rate on validation; ties go to hierarchical.
- Still open: which class-agnostic detector (architecture and size).

## 2026-11-24: Detector family; object crops cut from detection frames
- Decision (stated by project owner, accepting Claude's recommendation): the class-agnostic detector is a small YOLO-family model. Reason: low latency, which matters because reported inference time covers detection plus classification. The exact model and size are chosen when the detector pipeline is written. Note for the paper: Ultralytics YOLO is AGPL-3.0 licensed.
- Decision (stated by project owner): crops for the embedding model and SVMs are cut from the object_detection frames, using kept rows of results/split_manifest.csv and their VOC XML boxes. The released image_classification crops are not used for the main results.
- Crop settings (proposed by Claude; owner to confirm):
  - Classes cropped: coal, gangue, foreign_object. unknown boxes are not cropped.
  - Context margin: 10% of box width and height added on each side, clipped to the image.
  - Size: long side scaled down to at most 512 px (never up). JPEG quality 95.
  - Boxes are clipped to the image. Boxes under 4 px wide or tall after clipping are skipped and counted.
  - All crops are kept, with no subsampling at crop time. Class balancing (Guobei has about 20 gangue per coal) is done at training time.
  - Every crop is listed in results/crop_index.csv (site, split, frame, object index, class, tight box, crop path), generated by code/make_crops.py. Do not edit it by hand.

## 2026-11-24: Belt edges falsely detected as foreign_object
- Observation (reported by project owner, from earlier work): many false foreign_object detections were the side of the conveyor belt. Example: Guobei frame 62, left edge (owner's marked copy: GUOBEI_objdet_CGUF_0000062.jpg in the project root).
- Why the current design is exposed: the class-agnostic detector can propose a box on the belt edge. SVM-A is trained only on coal, gangue and foreign_object crops, so it must give that box one of those labels. A long, dark strip resembles a rod or plank more than coal.
- Proposed handling (Claude; owner to confirm). Each part is reported as a separate ablation, so its effect is measurable:
  1. Background negatives (main fix): run the trained detector on the train split. Detections that match no labelled object (IoU below a threshold set before the run) become "background" crops. SVM-A is then trained as foreign_object vs everything else (coal, gangue, background). Background crops come from the train split only.
  2. Per-site belt region mask (post-filter): a fixed belt region per site, from the camera geometry. Detections whose centre lies outside it are dropped. Before adopting it, check that no labelled foreign_object box in any split falls outside the region; any that do are reported. This is a per-installation calibration step, and the paper must say so.
  3. Measurement: the separately reported count of detector boxes that match no object but are flagged foreign_object (2026-11-24 operating point entry) also gets reported by image region (edge vs belt centre), so the effect of each fix on edge false alarms is visible.
- Data check planned: the spatial distribution of labelled foreign_object boxes per site, using results/crop_index.csv once job 30307 finishes.

## 2026-11-24: Crop settings and belt-edge plan confirmed
- Confirmed by project owner: the crop settings in the 2026-11-24 entry "Detector family; object crops cut from detection frames" (10% margin, long side at most 512 px, boxes under 4 px skipped, unknown not cropped, no subsampling at crop time, results/crop_index.csv generated by code/make_crops.py). They are no longer proposed.
- Confirmed by project owner: the belt-edge plan in the 2026-11-24 entry "Belt edges falsely detected as foreign_object": (1) background negatives from detector false positives on the train split, with SVM-A trained as foreign_object vs everything else; (2) per-site belt region mask, adopted only after checking labelled foreign_object boxes against it; (3) edge vs centre reporting of unmatched foreign_object alarms. Each is a separate ablation.
- Still to be fixed before the background crops are generated: the IoU threshold for "matches no labelled object". It must be recorded here before the detector is run on train.
- Still unconfirmed: the measurement details in the 2026-11-24 operating point entry (per-object false-alarm definition, separate count of unmatched boxes, source-site thresholds in cross-site runs, ties to hierarchical).
- File moved: the owner's marked example is now docs/figures/guobei_0000062_belt_edge_marked.jpg (was GUOBEI_objdet_CGUF_0000062.jpg in the project root). A copy of a dataset frame with a hand-drawn outline; not a dataset file.

## 2026-11-24: Measurement details confirmed; owner permission sufficient; compute recorded for the report
- Confirmed by project owner: the four measurement details in the 2026-11-24 operating point entry: (1) per-object false-alarm rate = coal and gangue objects flagged as foreign_object / all coal and gangue objects; (2) unmatched detector boxes flagged as foreign_object reported as a separate count; (3) in cross-site runs the threshold comes from the source site's validation data; (4) ties go to the hierarchical (two-SVM) set-up. No longer proposed.
- Stated by project owner: the owner's permission is sufficient for GPU use, package installs and downloads into the project. Written administrator confirmation is not needed. This closes the open "administrator confirmation" items in earlier entries.
- Requirement (stated by project owner): the report must give training time and hardware resources. Therefore:
  - Every PBS job sources code/pbs_common.sh. It logs node, CPU model, allocated cores, node RAM, GPUs and their state, CUDA_VISIBLE_DEVICES, start and end time, elapsed time, and the PBS resource usage at exit.
  - Every finished job is added to results/compute_log.csv with code/compute_ledger.py (from PBS server logs; append-only). For gpu-queue jobs the GPU count is given explicitly, because the server logs do not record it.
  - Training scripts also log: GPU index and model used, per-epoch and total training time, peak GPU memory, and inference latency with its measurement conditions (batch size, precision, warm-up, number of timed runs).
  - All jobs since the start of the project (27448 onward) have been backfilled into the ledger, failed ones included.

## 2026-11-24: Deduplication of the released splits (PROPOSED; awaiting owner decision)
- Problem: the released splits contain copies across splits (DATASET.md, 2026-11-24). Without action, validation (threshold and set-up selection) and Wangjialing test would be inflated.
- Copy definition (proposed): two frames are copies if their phash distance is 2 or less, or if they share an annotated box with the same class and exact coordinates. Basis: Guobei shows a gap between 2 and 8; visual checks at 2 show copies, and at 4 or more show different scenes.
- Rule options:
  - A: drop the copy from the later split (val or test). Guobei val 3,578 to 1,995; Wangjialing val -13, test -19 (19 foreign_object boxes leave test).
  - B: drop the copy from train. Guobei train 8,350 to 4,263 (220 of 465 foreign_object boxes lost); Wangjialing train -18, val -3.
  - C (Claude's recommendation): test is never modified. Train-test pair: drop the train copy. Train-val pair: drop the val copy. Val-test pair: drop the val copy. Then collapse exact copies within val and test to one (lowest frame number). Result: Guobei train 8,350 (465 foreign_object), val 1,425 (170), test 900 (106). Wangjialing train 625 (577), val 144 (182), test 240 (160).
- Reasons for C: keeps both released test sets whole, so results stay comparable with other work on DsCGF; costs train little; val shrinks but keeps 170 and 182 foreign_object boxes for setting the 95% threshold.
- Within-train copies are kept (no leakage; they only reweight training). Counts of unique training frames are reported.
- Implementation if approved: code/make_manifest.py gains a status dropped_duplicate, computed from results/frame_hashes.csv, results/frame_nearest.csv and results/crop_index.csv; crops are filtered by frame, not re-cut.

## 2026-11-24: Deduplication rule C adopted
- Decision (project owner, choosing Claude's recommended option C from the proposal above): test is never modified. A train frame that copies a test frame is dropped. A val frame that copies a train or test frame is dropped. Exact copies within val and within test are collapsed to the lowest frame number. Within-train copies are kept.
- Copy definition as proposed: phash distance 2 or less, or a shared annotated box (coal, gangue or foreign_object) with the same class and exact coordinates. Only kept frames count as partners (frames in dropped_buffer are not used, so they cannot leak).
- Implementation: code/find_duplicates.py writes results/duplicate_frames.csv (each dropped frame with its reason and partner). code/make_manifest.py marks those frames dropped_duplicate. dropped_buffer takes precedence where both apply. Boxes are read from the XML, not from results/crop_index.csv, so the result does not depend on which frames are currently kept.
- Expected result (from the proposal): Guobei train 8,350, val 1,425, test 900; Wangjialing train 625, val 144, test 240. Any difference in the implemented result is reported in PROGRESS.md with its cause.
- Reason: keeps both released test sets whole, so results stay comparable with other DsCGF work; costs train little; val keeps 170 (Guobei) and 182 (Wangjialing) foreign_object boxes for setting thresholds. The paper must state the deduplication and the counts.

## 2026-11-24: Near-copies within splits; grouped cross-validation; two test reports
- Context: after rule C, near-copies (phash 2 or less, not byte-identical) remain within splits. Guobei val holds brightness-altered copies of its own frames at fixed gaps (83, 808). Distinct content is about 286 frames with 34 foreign_object boxes.
- Decisions (project owner, choosing Claude's recommended options):
  1. Val: near-copies within val are collapsed with the full copy definition (phash 2 or less, or a shared identical box). Connected groups keep the lowest frame number; the rest become dropped_duplicate (reason within_split_copy).
  2. Thresholds and model selection (95% foreign_object operating point; hierarchical vs single SVM) use grouped cross-validation over train + val for each site. Folds are contiguous time blocks. Every copy group (frames linked by the copy definition, including within-train cycles) is kept in one fold. Out-of-fold scores set the threshold. Test is evaluated once at the end. Fold count and block layout are to be fixed and recorded here before any training. This replaces "validation data only" in the 2026-11-24 operating point and hierarchical entries.
  3. Test: test files and their kept status are not changed. Main results use the deduplicated test (near-copies collapsed to the lowest frame: Guobei 898 frames, Wangjialing 235). The full released test (900 and 240) is also reported, for comparability. The manifest gains a column primary_eval (1 or 0) marking test frames in the deduplicated test; it is 1 for all non-test rows.
- Implementation: code/find_duplicates.py extended (val near-copy collapse; test near-copy flags; results/copy_groups.csv with a group id for every kept train and val frame, for the folds). code/make_manifest.py writes primary_eval.

## 2026-11-24: Drop misaligned Guobei frames; content-based label check
- Decision (project owner, choosing Claude's recommendation): the 278 Guobei train frames flagged suspect by job 30317 (3705-3982; labels belong to other images) get status dropped_misaligned. Precedence in make_manifest.py: dropped_buffer, then dropped_duplicate, then dropped_misaligned. Each scene keeps 5 correctly labelled copies in train, so no distinct content is lost. Guobei train 8,350 to 8,072 frames.
- Copy groups for the CV folds are recomputed without these frames. With them, mismatched boxes chained 140 different scenes into one 980-frame group.
- Decision (project owner, choosing Claude's recommendation): run a content-based check on frames the repeat-based check cannot reach (Guobei test, all Wangjialing; also applied to all frames). Method: for each frame, measure how well its boxes cover objects (contrast and edge strength inside each box vs a ring of belt around it), and compare with the same image scored using another frame's boxes (a null that a misaligned frame should resemble). The measure is first validated on the 278 known-misaligned vs 702 known-consistent frames. Flagged frames are shown to the owner with visual checks before any decision. Read-only.

## 2026-11-24: Cross-validation layout fixed: 5 folds, scene-balanced, with purge
- Decision (project owner, choosing Claude's recommended option): for each site separately, kept train + val frames are split into 5 folds.
  - Unit: copy group (results/copy_groups.csv). All frames of a group share one fold.
  - Order: groups sorted by their lowest frame number (first appearance). Folds are contiguous runs of that order with equal numbers of groups (boundaries at round(n*k/5)).
  - Purge when training the model for held-out fold k: Guobei drops the 120 groups on each side of fold k in group order. Wangjialing drops groups whose lowest frame lies within 80 frames before the block's first frame or after its last frame. The held-out fold itself is never trimmed. Basis: Guobei pieces persisting over 121 frames (2000|2121 visual check, 2026-10-17); Wangjialing decay to baseline at 80 frames (720|721 entry).
  - Inside each fold, everything that learns from labels is trained without the held-out fold: the detector (also used to mine background crops on the held-out fold), any fine-tuned embedding model, and both SVM set-ups. Out-of-fold scores, pooled over the 5 folds, set the 95% foreign_object threshold and decide hierarchical vs single. Final models are then trained on all kept train + val and evaluated once on test.
- Expected fold sizes (scenes / frames / distinct foreign_object boxes): Guobei 341/2,387/30, 341/2,000/10, 340/1,700/8, 341/1,705/15, 341/565/49. Wangjialing 153/164/114, 153/153/95, 154/154/167, 153/153/187, 153/153/193.
- Implementation: code/make_folds.py writes results/cv_folds.csv. Rerun it after any change to the manifest or copy groups; do not edit by hand.
- Paper: Guobei train + val hold 112 distinct foreign_object boxes (499 counted with repeats); report distinct counts.

## 2026-11-24: Detector settings fixed (before any detector training)
- Decisions (project owner approved Claude's proposal):
  1. Model: YOLO11s (Ultralytics 8.4.218), COCO-pretrained weights/yolo11s.pt (sha256 85a76fe8...02d5), trained class-agnostic (single_cls: one class "object"). YOLO11n and YOLO11m are trained later on one fold each, as points on the accuracy-latency curve.
  2. Input: whole frame, resized so the long side is 1280 px; no tiling. Basis (PROGRESS.md 2026-11-24): at 1280 the 5th-percentile box short side is 25 px for Guobei foreign_object; no box is under 8 px; at 640 it would be 13 px. Known cross-site risk, reported in the paper: objects are about 3x larger in Wangjialing pixels (median foreign_object short side 242 vs 85 px at 1280).
  3. Unknown boxes are positives for the class-agnostic detector. This supersedes "Unknown regions masked out of the loss" (2026-10-17) for the detector only. Reason: unknown boxes are physical rocks of uncertain class (visual check, Guobei train 46, Wangjialing train 167; 59% of kept Guobei train frames contain one), so they are objects; this needs no custom loss code. Unchanged: in evaluation a detection matched to an unknown box counts neither as a hit nor as a false alarm, and unknown boxes are not missed objects; unknown boxes are not cut as classification crops.
  4. Training: 100 epochs, Ultralytics default augmentation plus vertical flip (flipud 0.5; top-down camera), fliplr 0.5. Final-epoch weights are used (no best-epoch selection, because the held-out fold is reserved for out-of-fold scores). All kept frames are used, including Guobei repeats. Per site: 5 fold models (training set from results/cv_folds.csv: fold != k and k not in purged_for) and 1 final model on all kept train + val. The held-out fold may be validated during training for learning curves only.
  5. Matching rules (fixed before any detector output exists):
     - A detection matches a labelled box at IoU >= 0.5 (primary). Results are also reported at IoU >= 0.3, because thin objects (rods, wires) score low IoU.
     - Background crops for the classifiers: detections with IoU < 0.1 to every labelled box (any class, including unknown). This closes the open item on the background-crop IoU threshold.
     - Detections with best IoU in [0.1, 0.5) are excluded from classifier training (neither object nor background).
     - Detector confidence threshold: low (about 0.01, fixed from out-of-fold detector recall of foreign_object before test), so the detector misses as little as possible; false alarms are controlled by the classifiers.
- Implementation: code/make_yolo_data.py (YOLO-format labels and per-fold image lists), code/train_detector.py (training with time and GPU-memory logging). First run: Guobei fold 0, timed, to estimate the cost of the 12 YOLO11s runs.

## 2026-11-24: Open issue: thin, elongated foreign objects and IoU matching (owner to decide)
- Found on Guobei fold 0 (PROGRESS.md 2026-11-24): one diagonal rod (5 distinct boxes, 35 with repeats) is detected only as fragments, IoU 0.16-0.43 to its label box, so detector foreign_object recall is 83.3% at IoU 0.5 although the rod is detected.
- The matching rules (IoU 0.5 primary, 0.3 secondary) were fixed before any detector output and stay as recorded. Any added criterion or detector change is decided here, with the reason, before test is touched, and is reported in the paper as added after the fold-0 analysis.
- Options to be put to the owner once all folds are evaluated (to see how common this is): keep as is and report; add an object-level alarm criterion (for example, a detection classified foreign_object that overlaps a foreign_object box by enough of the detection's own area counts as an alarm for that object), reported as secondary; change detector training for elongated objects.

## 2026-11-24: Thin-object issue: matching A stays primary, object-level alarm measure B added as secondary
- Decision (project owner, choosing Claude's recommendation): the pre-registered IoU matching (A: IoU 0.5 primary, 0.3 secondary) remains the primary result. A secondary, object-level alarm measure (B) is added, reported alongside A, and disclosed in the paper as added after the fold-0 analysis (one diagonal rod detected only as fragments).
- B's exact rule is fixed before any other fold is evaluated and before test; draft put to the owner 2026-11-24 (next entry once approved).

## 2026-11-24: Rule B (object-level alarm) fixed; operating point; latency hardware
- Decisions (project owner: "approve B, option 2, L40"), fixed before any fold other than fold 0 is evaluated and before test:
- Rule B. Terms: IoU as usual; IoA(D, G) = area(D intersect G) / area(D). Detections with zero area are ignored.
  1. A labelled foreign_object box G is caught under B if some detection D classified foreign_object either (a) matches G under rule A (IoU >= 0.5, one-to-one, greedy by confidence), or (b) is unmatched under A, has IoA(D, G) >= 0.5, and is not explained by another object. D is explained by another object if, for any coal, gangue or unknown box O, IoU(D, O) >= 0.3 or IoA(D, O) >= 0.5. Unknown boxes remain excluded.
  2. B recall = foreign_object boxes caught under B / all foreign_object boxes, over all boxes and over distinct boxes, reported next to A. A detection classified foreign_object is a false alarm unless it matches a foreign_object box under (a) or (b), or matches an unknown box (ignored). Several detections on one object count as one catch and no false alarm. The coal/gangue false-alarm rate (coal + gangue boxes flagged / all coal + gangue boxes) is unchanged.
  3. Training crops: a detection satisfying (b) with IoU(D, G) in [0.1, 0.5) becomes a foreign_object crop flagged fragment. Other rules unchanged (IoU >= 0.5 takes the box class; < 0.1 background; rest excluded). Classifiers are trained with and without fragment crops; the choice is made out-of-fold only.
  4. Audit: every foreign_object credited only under B, in every fold, goes on a contact sheet for visual review (Claude; owner may check); the number judged to be on belt rather than the object is reported. 50 random fragment crops are reviewed for belt content.
  5. Sensitivity (appendix only, never used for selection): B with the IoA threshold 0.3 and 0.7.
  - Detector-only check on fold 0 (rule written first, then checked; conf >= 0.01, every detection treated as foreign_object): A 175/210, B 210/210; the guard removed no credit; 287 fragment crops.
- Operating point (option 2; replaces "95% catch rate end-to-end" in the 2026-11-24 operating-point entry): the classifier threshold is set out-of-fold so that 95% of detector-found foreign_object objects (crops matched under rule A) are flagged. End-to-end A recall, B recall and false alarms are reported at that threshold; if end-to-end recall is below 95%, the paper says so and why.
- Latency hardware: NVIDIA L40 (rachel-gpu). Timing runs need an exclusive GPU (no other compute process during the run, checked and logged) and record batch size, input size, precision, warm-up, and the split into detector, crop, embedding and SVM time.

## 2026-11-24: Correction to "Rule B fixed" (detector-only fold-0 check)
- The quick check quoted 287 fragment crops. That count wrongly included unmatched duplicate detections with IoU >= 0.5 to the rod's box, which rule B item 3 excludes (fragments need IoU in [0.1, 0.5)), and did not drop zero-area detections. Implemented in code/eval_detector.py (job 30364): 202 fragment crops at conf >= 0.01. A 175/210 and B 210/210 are unchanged. The rule itself is unchanged.

## 2026-11-24: Code repository on GitHub
- Decision (project owner): the project is pushed to a private GitHub repository. Tracked: code, docs (text only), CLAUDE.md, lock files, small helper scripts, and small result tables (split manifest, CV folds, copy groups, duplicate list, label checks, YOLO frame list, compute ledger, detector evaluation JSON). Not tracked (.gitignore): datasets and zips, crops, data_yolo, environments, weights, runs, logs, all images (every image is a dataset frame or crop), results/crop_index.csv (55 MB), frame hashes and nearest-frame tables, per-detection CSVs.
- Reason: code and the research record are versioned; data stays on the cluster. The result tables derive from DsCGF labels; check the dataset licence before making the repository public.
- Credentials: an SSH key the owner creates and registers with GitHub; no token or key is stored in the project.

## 2026-11-24: Example figures for the report and paper (two-stage detection then classification)
- Decision (project owner: "approve figures"):
  1. Pipeline figure, one frame, four panels: input; stage 1 class-agnostic detections; strip of crops sent to the classifiers with SVM-A foreign_object score and SVM-B coal/gangue label; final output (coal yellow, gangue green, foreign_object alarm red; missed labelled objects dashed).
  2. Example gallery, every frame chosen by a fixed rule, not by eye: 2 random test frames per site containing a foreign_object (recorded seed); the highest-confidence correct foreign_object alarm per site; one missed foreign_object per site; the highest-scoring false alarm per site; a belt-edge false alarm if any; one object caught only under rule B; the same categories for the cross-site models.
  3. Gallery frames come from test, with the final models, after the single test evaluation; each caption states its selection rule; failures are shown next to successes. Credit on every figure: "Images: DsCGF (Lv, Wang & Xu, 2024), CC BY 4.0" (DOIs 10.5281/zenodo.13268358, 10.5281/zenodo.13255355; DATASET.md).
  4. code/make_figures.py draws all figures from saved results (reproducible); outputs in results/figures/, not tracked in git (dataset frames). Built once the classifiers exist.
- Reason: the report needs visual examples of both stages; fixed selection rules avoid cherry-picking.

## 2026-11-24: Embedding figures
- Decision (project owner: "approve embedding figures"):
  1. 2D maps of crop embeddings: t-SNE (main) and PCA (appendix check), per site and both sites together (marker by site). Classes: coal, gangue, foreign_object, background (detector false positives, including belt edges); distinguished by colour and marker shape.
  2. Nearest-neighbour grids: a query crop and its 5-8 nearest crops in embedding space (for example a rod and its nearest belt-edge crops).
  3. If the embedding model is fine-tuned: frozen vs fine-tuned maps side by side.
- Rules: no SVM decision boundaries drawn on 2D projections; t-SNE seed, perplexity and iterations fixed before plotting and stated in the caption, with a note that t-SNE distances are not metric; points are out-of-fold crops (and test crops only after the final evaluation); sampling: all foreign_object crops plus a fixed-seed equal-size sample of coal, gangue and background; dataset credit as in the example-figure entry.
- Implementation in code/make_figures.py, after the embedding model exists.

## 2026-11-24: Embedding model plan; foreign-object audit before crop mining
- Decision (project owner: "approve embedding plan, do the audit first"):
  1. Stage 1, frozen pretrained backbones compared on equal terms (timm; weights downloaded on the login node because compute nodes have no DNS; file SHA-256 recorded in DATASET.md or a lock file): DINOv2 ViT-S/14 (vit_small_patch14_dinov2.lvd142m, 384-d, main candidate), ResNet-50 (ImageNet-1k, 2048-d, standard baseline), ConvNeXt-Tiny (ImageNet-1k, 768-d). Crops: box + 10% margin, longest side capped at 512 (as decided), letterboxed (aspect kept, padded) to 224 x 224, normalised with each model's own statistics; embedding = the model's default pooled output (DINOv2 class token, CNN global average pool), L2-normalised.
  2. Each backbone's embeddings go through the same classifier pipeline (hierarchical SVM-A/SVM-B and single multiclass SVM). Backbone, SVM settings and the with/without fragment-crops choice are selected out-of-fold only; test is never used for selection.
  3. Stage 2: the winning backbone is fine-tuned within each fold (training crops only; class-balanced sampling; supervised contrastive loss). Kept only if it beats the frozen version out-of-fold; otherwise frozen is the result. Exact fine-tuning hyperparameters and the SVM search grid are fixed in a later entry before any classifier is trained.
  4. Training an embedding network from scratch is not done: with 112 distinct Guobei foreign objects it would be weaker and slower than pretrained features.
- Reason: pretrained self-supervised features (DINOv2) are strong with linear/SVM heads and tend to transfer across domains, which the cross-site question needs; ResNet-50 is the baseline reviewers expect; ConvNeXt-Tiny is a modern CNN check. Fine-tuning on few objects risks overfitting to one site, so it must earn its place out-of-fold.
- Order: the foreign-object audit (rule B item 4, extended to every missed object, next entry) is done before crops are mined, because held-out Guobei folds 1 and 4 show misses that rule B does not recover.

## 2026-11-24: Foreign-object audit scope (validation folds only)
- Every labelled foreign_object box in every validation fold of both sites is classified at conf >= 0.001 as caught under A, caught only under B, or missed under B. Per box it records: size, aspect ratio, position in the frame, best IoU and IoA of any detection, the confidence of that detection, and whether the box is a copy of another (distinct-box key as in the evaluation).
- Contact sheets (one tile per distinct object, its label box and nearby detections drawn on the frame region): all B-only objects (rule B item 4) and all objects missed under B. 50 fragment crops drawn at random (seed 0) over all folds of both sites, for belt-content review.
- Outputs: results/fo_audit.csv (tracked) and images under results/figures/audit/ (not tracked; dataset frames). Test is not touched. The audit describes failures; it does not change the rules, thresholds or labels. Any change it motivates is a new, dated decision disclosed in the paper.

## 2026-11-25: After the foreign-object audit: fragments, rule B, larger detector input
- Decisions (project owner: "approve 1, 2, 3", on Claude's recommendations after the audit; PROGRESS.md 2026-11-25). All are dated after the audit and are disclosed as such in the paper.
  1. Fragment crops: the main training setup excludes fragment crops. A with-fragments version is trained only as a comparison and is reported as such. This replaces "the choice is made out-of-fold only" for fragments (Rule B entry, item 3, 2026-11-24). Reason: some fragment crops are unlabelled rocks lying inside a foreign_object label box (frames 5014, 5016, 10069, 10071), so they would be training-label noise.
  2. Rule B is unchanged. Paper reports raw B and the audit-corrected B side by side (5 credits judged wrong removed; 2 doubtful kept and stated). Reason: changing a rule after seeing results would weaken it.
  3. One extra detector experiment: YOLO11s at imgsz 1920 instead of 1280, Guobei folds 0-4 only. It was added after the audit showed missed thin rods. Everything else as in the approved detector settings, except batch 8 instead of 16 (at 1920, batch 16 is estimated to need about 39 GB allocated and about 51 GB reserved, above the L40's 46 GB, scaling the 17.2 / 22.9 GB measured at 1280), so batch size differs between the two arms; Ultralytics accumulates to nominal batch 64 in both. Other users' GPU contention is not controlled.
- Selection rule, written before any 1920 run starts (Claude's draft of the thresholds): adopt 1920 only if, on out-of-fold detections at conf 0.001, pooled over the five Guobei folds, (a) rule A (IoU 0.5) distinct-box foreign_object recall rises from 74/112 to at least 80/112, (b) the gain appears in at least two folds (one rod can account for several boxes), and (c) pooled distinct-box coal and gangue recall each fall by no more than 1.0 percentage point. Otherwise 1280 is kept and 1920 is reported as an attempted fix. Also reported for both: rule A instances, rule B raw, IoU 0.3, detections per frame, frames at max_det, train and predict time. Latency is secondary.
- If 1920 is adopted, Wangjialing folds and both final ("all") models would have to be retrained at 1920 before crops are mined, so both sites use one recipe; that is further compute and will be put to the owner first. Crop mining waits for this result. Test is not touched.

## 2026-11-25: Backbone files downloaded; classifier settings (PROPOSED; awaiting owner decision)
- Done (project owner: "go ahead", for downloading the backbones and writing the crop and SVM code): results/backbone_lock.csv records the HuggingFace commit and SHA-256 of each file. The plan named "ResNet-50 (ImageNet-1k)" and "ConvNeXt-Tiny (ImageNet-1k)"; the files chosen are timm's default tags resnet50.a1_in1k and convnext_tiny.fb_in1k. Licences in timm's own configuration: Apache-2.0 for DINOv2 ViT-S/14 and ResNet-50 a1; the config.json downloaded with DINOv2 says CC BY-NC 4.0, which disagrees. To be settled from the model's official source before the paper states a licence.
- PROPOSED by Claude, before any embedding or classifier exists. code/classify.py refuses to train on real data until the owner approves these in a later entry.
  1. Crops go from the decoded frame straight to the model (no JPEG round trip, unlike the JPEG 95 crop files), as at inference. Padding: ImageNet mean colour; bicubic to 224; detections under 4 px wide or tall are dropped before matching.
  2. Detector confidence threshold for classifier work: 0.01 (the value named in "Detector settings fixed"), same for training crops and evaluation; the recall lost against 0.001 is reported.
  3. Training rows: coal, gangue and background use one copy per copy group (lowest training frame), then at most 10,000 per class per fold (random, seed 0). foreign_object keeps every copy, each weighted 1 / (crops of the same distinct box). unknown and excluded detections are not used; fragments only in the with-fragments comparison. Duplicate detections (IoU >= 0.5 with the same box) count as crops of that box.
  4. SVM-A: half of the weight on foreign_object, a sixth each on coal, gangue, background. SVM-B: coal vs gangue, equal weight. Single: 4 classes (coal, gangue, foreign_object, background), equal weight, one-vs-one; foreign_object score = smallest of its three pairwise margins. Background is a fourth class because belt-edge detections must be rejectable by the single SVM too (the hierarchical set-up has them inside "rest"). One-vs-rest is not used: its foreign_object classifier would be the same model as SVM-A, so the comparison would be a tie by construction.
  5. Grid, same for A, B and single: linear C in {0.1, 1, 10, 100}; RBF C in {1, 10, 100} with gamma "scale". SVM-B setting by coal/gangue macro-F1; A and single by lowest false-alarm rate at the operating point; ties to the simpler setting.
  6. Operating point: pooled out-of-fold raw decision values; 95% of rule-A-matched foreign_object with each distinct label box given total weight 1. Primary false-alarm rate = coal + gangue boxes flagged / all coal + gangue boxes, distinct boxes given total weight 1. Instance-weighted versions are also reported.
  7. Backbone choice: lowest false-alarm rate of the hierarchical set-up, averaged over the two sites with equal weight, so both sites use one recipe.
  8. Reporting: pooled result at the chosen setting; a cross-fitted estimate (setting and threshold for each fold come from the other four), because choosing among 21 backbone-setting pairs on 112 distinct Guobei objects is optimistic; copy-group bootstrap 95% intervals (1,000 resamples, seed 0).
- Known limits to state in the paper: background crops of fold j come from a detector trained with the other folds, including the fold later held out for the classifier (standard out-of-fold stacking; affects only which background crops exist). Some background crops are unlabelled rocks (seen in a sample of crops).
- Not yet proposed: fine-tuning hyperparameters (stage 2).

## 2026-11-25: SVM settings approved
- SVM pipeline and grid: APPROVED (project owner: "approve SVM settings"), items 1-8 of the 2026-11-25 entry "Backbone files downloaded; classifier settings", unchanged, before any embedding or classifier exists.
- This replaces, for the single multiclass SVM, "over the three classes" (2026-11-24, "Classification approach"): it has a fourth class, background, and is one-vs-one. It also replaces the JPEG-95 crop files for the classifier inputs (crops go straight from the decoded frame).
- Reason: as given in the proposal (background must be rejectable by both set-ups; one-vs-rest would tie with SVM-A by construction; repeated Guobei frames must not dominate).
- Still to be fixed before stage 2: fine-tuning hyperparameters.
- DINOv2 licence settled (checked 2026-11-25): the official repository README (github.com/facebookresearch/dinov2, "License" section) states "DINOv2 code and model weights are released under the Apache License 2.0", and its LICENSE file is Apache 2.0; the timm and facebook model cards on HuggingFace say the same. The CC BY-NC 4.0 entry in the downloaded config.json disagrees with the official source. Non-commercial terms in that repository are for XRay-DINO and Cell-DINO, not used here.

## 2026-11-25: GPU selection rule relaxed for detector evaluations only
- Decision (project owner: "change rule and start running our job", in reply to the options set out by Claude): detector evaluation jobs may start on a GPU that is in use by others, if its utilisation is below 50% in all 5 samples and at least 20 GB is free. This relaxes "Jobs must not share a busy GPU" (2026-10-17) for evaluations only. Training, embedding and latency jobs keep the 10% rule; latency still needs an exclusive GPU.
- Reason: GPU 1 was at 34% with about 41.7 GB free (22:19, one snapshot) while the evaluation waited; evaluations are short. Cost: the other user's job on that GPU may run slower during it.
- Effect on results: the predict times of such evaluations are contended and are not used as latency figures. Detections are not expected to change, since weights, input size and thresholds are the same.
- Implementation: code/eval_detector.sh takes EVAL_MAX_UTIL (default 10); submitted with EVAL_MAX_UTIL=50.

## 2026-11-25: Fast plan for the report (due 2026-11-27 14:30 IST)
- Decision (project owner: "approve fast plan, word document", on Claude's proposal after the owner stated the deadline):
  1. The imgsz 1920 experiment stops after Guobei fold 0 and 1280 is kept. This replaces the recorded selection rule for 1920 (2026-11-25), which needed all five folds. The report states: stopped after fold 0 because of the deadline; no foreign_object gain on that fold; inconclusive. Job 30639 (fold 1) cancelled before it started.
  2. Crop mining therefore uses the 1280 detectors and no longer waits for 1920.
  3. Not done for the report, stated as future work: fine-tuning (stage 2), belt masks, YOLO11n / YOLO11m accuracy-latency points; the with-fragments comparison only if time allows. Latency on an exclusive L40 only if the GPU is free; otherwise timing is reported with its conditions or left out.
  4. Kept unchanged: the approved SVM settings, out-of-fold selection, test evaluated once per site with the selected system, cross-site runs both ways with the source-site threshold, audit, compute records.
  5. If time runs out, weaker backbones are cut before any test rule is touched.
  6. Claude may submit the CPU jobs and one-off GPU evaluations this plan needs without asking each time; single jobs, no held dependencies.
- Implementation change: frozen embeddings are computed on CPU (workq) so they do not wait for a GPU. Same model, same preprocessing, float32.
- Report format: Word document.
- Set-up choice across sites (fixed 2026-11-25 23:20, after the Wangjialing DINOv2 and ResNet-50 out-of-fold results were seen and before any Guobei classifier result): hierarchical vs single is decided at the chosen backbone by the false-alarm rate averaged over the two sites with equal weight, ties to hierarchical, so both sites use one recipe. The approved settings did not say whether this choice is per site.
- Report style (project owner, 2026-11-25): Word document following the IEEE-style single-column report main.pdf (owner's earlier course report): title and author block, Abstract, Index Terms, Roman-numbered sections, numbered figures and tables, IEEE references. Section order: Introduction; Problem Statement; System Architecture and Methodology; Dataset and Experimental Configuration; Implementation; Experimental Setup; Results; Analysis and Discussion (with Limitations); Conclusion; Future Scope; References. No text, data or results are reused from it.
- Report sections (project owner, 2026-11-25 23:47): follow the section structure of the owner's earlier report "REPORT (2).pdf" (front matter, then Chapters 1 Introduction, 2 Literature Review, 3 Methodology, 4 Experimental Results and Discussion, 5 Conclusion, Appendix, References). This replaces the section list in the previous entry; IEEE references and numbered figures and tables stay.
- Disclosure for the report (found 2026-11-25 in the owner's earlier report, REPORT (2).pdf): the same authors' earlier project trained other models on the released Guobei (DsCGF-1) productive-state splits and evaluated on the same 900-frame test set (1,523 coal, 1,381 gangue, 106 foreign_object). The released test set was therefore not new to the team, although no test result has been used in any decision of this project. The report must state this. That project's validation split also contained copies of training frames (DATASET.md, 2026-11-24).
- Figure settings fixed before drawing (2026-11-26, before the final selection and before test): t-SNE with perplexity 30, 1,000 iterations, PCA initialisation, seed 0; sample = every foreign_object crop plus an equal-size random sample (seed 0) of coal, gangue and background out-of-fold crops, per site. Gallery (per source-target pair): 2 random test frames with a foreign_object (seed 0); the correct alarm with the highest foreign-object score; one random missed foreign_object (missed under rules A and B); the highest-scoring false alarm on a coal or gangue object; the highest-scoring alarm matching no label (this stands in for the "belt-edge false alarm", which needs a belt annotation that does not exist); one random object caught under rule B only. Recall vs false-alarm curves: hierarchical set-up at each backbone's chosen setting, both axes distinct-weighted, 95% point marked. Reason: choices written down before the pictures exist, so they cannot be picked by eye.
- Report (project owner, 2026-11-26): the report does not mention the use of an AI assistant. Claude removed the sentence it had drafted in the acknowledgement and told the owner to check the institute's rule. Reason: owner's instruction.

## 2026-11-26: Final selection from out-of-fold results (recorded before any test evaluation)
- FINAL SELECTION: backbone=vit_small_patch14_dinov2.lvd142m setup=single
- Backbone rule (hierarchical false-alarm rate at the 95% operating point, averaged over Guobei and Wangjialing with equal weight): DINOv2 ViT-S/14 9.29% (17.49 / 1.08), ConvNeXt-Tiny 14.00% (27.04 / 0.96), ResNet-50 32.24% (63.41 / 1.06). DINOv2 is chosen.
- Set-up rule at that backbone, same average: single 7.96% (14.75 / 1.17), hierarchical 9.29%. Single is chosen. On Wangjialing alone hierarchical would have been chosen (1.08% vs 1.17%, inside the intervals); the rule fixed before any Guobei classifier result uses the average.
- Settings used on test: each source site's own out-of-fold choice for the single SVM (Guobei RBF C=100, Wangjialing RBF C=10) and that site's pooled 95% threshold, applied unchanged; for a cross-site pair both come from the source site. Detector: YOLO11s at 1280 trained on all kept train and validation frames of the source site.
- Reason: the rules were written down beforehand; nothing about them is changed by the Guobei result. Test is evaluated once for each of the four source-target pairs. If a job fails before `score` writes its output, it may be rerun; a completed score is never repeated.
- Known before test (from out-of-fold results): at the 95% operating point Guobei has a high false-alarm rate (14.75% single, DINOv2), caused mainly by a small group of rock-like or crumpled fold-0 foreign-object boxes. The 95% target is not changed.
