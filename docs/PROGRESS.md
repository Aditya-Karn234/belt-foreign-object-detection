## 2026-11-26: Report lists filled with page numbers
- Project owner chose to download LibreOffice to lay out the report. LibreOffice 26.8.3 needs a newer C library than this login node has, so 7.6.7.2 was used: official RPM tarball from downloadarchive.documentfoundation.org, SHA-256 3dee69f6...9f20 matched the published file, unpacked without root into ~/tools/lo (outside the project and /apps). Liberation Serif 2.1.5 (metric-compatible with Times New Roman) installed into ~/.local/share/fonts.
- Contents, list of figures and list of tables are now fixed entries whose page numbers come from the rendered PDF (78 headings and captions; a second render gave the same pages). 36 pages, Letter size, as in the reference reports. Heading font fixed (it fell back to a sans-serif theme font).

## 2026-11-26: Report built for submission
- Project owner: "make the report we don't have time we can edit it later ourselves". Final Word file built outside the repository (Chapters 1-5, appendix with compute records and PCA maps, 34 references, 12 images, 17 tables). Method statements checked against the code (unit-length embeddings, flips plus default Ultralytics augmentation; the sentence was corrected). Tables set to page width with repeating header rows.

## 2026-11-26: README; first full report draft
- README.md written (project owner asked for it): method, test results, layout, steps, licences. No dataset images and no author names other than the commit author.
- Report figures: fig_pipeline added (first random frame of the Wangjialing-Wangjialing gallery, frame 1144; the recorded rule did not name a frame). The nearest-neighbour grids approved on 2026-11-24 are not made (time; future work).
- First full Word draft built outside the repository from the saved result files (Chapters 1-5, appendix, references).

## 2026-11-26: Final test results (jobs 30694-30697; DINOv2, single SVM; each pair evaluated once)
- Deduplicated test (FO boxes; detector alone A/B at conf >= 0.01; end-to-end A, B; coal+gangue flagged; unmatched alarms per frame; coal/gangue macro-F1). results/final_test/*.json has full test and bootstrap intervals (frames as units, so too narrow because consecutive frames share objects).
  - Guobei -> Guobei (898 frames, 106 FO): detector 85/101; A 85 (80.2% [72, 88]), B 101 (95.3%); fa 16.75% [15.2, 18.4]; 1.74 alarms/frame; F1 0.757.
  - Wangjialing -> Wangjialing (235, 155 FO): detector 154/155; A 143 (92.3% [88, 97]), B 144; fa 0.40%; 0.03; F1 0.876.
  - Guobei -> Wangjialing (235, 155 FO): detector 66/113; A 66 (42.6% [35, 51]), B 111 (71.6%); fa 39.4%; 3.23; F1 0.416.
  - Wangjialing -> Guobei (898, 106 FO): detector 103/103; A 98 (92.5% [87, 97]), B 98; fa 0.00% (0 of 2,901); 4.25 unmatched alarms per frame; F1 0.721.
- Frames without a labelled foreign object that raise at least one alarm (results/final_test/alarm_frames.csv): G->G 594/798, W->W 1/85, G->W 84/85, W->G 786/798.
- Description only (nothing chosen from it; results/final_test/test_curve.csv): the classifiers rank well on test. Coal and gangue flagged at 95% of detector-found FO: G->G 0.00%, W->G 0.00%, G->W 1.78%, W->W 0.40%. The fixed Guobei threshold (-1.48, pulled down by the fold-0 boxes) sits beyond the last found FO on Guobei test (it flags all 85, at 16.75%), so the test problem at Guobei is the threshold, not the ranking; on Wangjialing the Guobei detector is the larger problem (66 of 155 found).
- Unmatched alarms of the W->G system are mostly large boxes on the bare belt (median area 366,666 px squared of a 4096 x 2168 frame; seen in the gallery, not measured further).
- Guobei test is not like Guobei train: about 1.5 coal and 1.5 gangue labels per test frame against 1.65 and 31 in train/val. The same-site test is therefore also a change of belt state or scene. Not known why; not corrected.
- Figures drawn: fig_test_curves, fig_gallery_* (four), fig_tsne, fig_pca. Ledger: 30694-30697 added.

## 2026-11-26: Test jobs submitted (30694-30697); embedding maps drawn
- Selection committed and pushed first (13a3f19), then: 30694 guobei on guobei (n3), 30695 wangjialing on wangjialing (n4), 30696 guobei on wangjialing (n4), 30697 wangjialing on guobei (n3); 16 cores each, CPU.
- fig_tsne and fig_pca drawn for DINOv2 (442 crops per class at Guobei; 1,096 at Wangjialing, 783 background because only that many exist) and checked by eye: most foreign-object crops lie apart from the rest at both sites, but several Guobei foreign-object groups sit among coal, gangue and background in PCA. Distances in t-SNE are not metric.

## 2026-11-26: Guobei ResNet-50 SVMs (job 30675); final selection recorded; test jobs submitted
- Job 30675 (n3, 32 cores, 1:50:38, exit 0): out-of-fold hierarchical (rbf C=100) fa 63.41%, single (rbf C=10) 44.54%; end-to-end A 304/499 both, B 372/499 and 368/499; unmatched alarms 19,956 and 16,136. At lower recall targets the same scores are far better (0.12% at 70%, 4.9% at 80%), so ResNet-50 breaks down on the same hard boxes as the other backbones rather than everywhere.
- Final selection (docs/DECISIONS.md): DINOv2, single SVM, per-site out-of-fold settings. results/oof_recall_fa_curve.csv now has all three backbones.
- Test jobs submitted (code/final_test.sh) after the selection was committed; IDs in the next entry.

## 2026-11-26: Guobei ResNet-50 embedded (job 30655); its SVMs submitted (30675.rachel)
- 304,991 crops x 2,048, 7,288 s on n3 (16 cores), exit 0, merged and checked (finite; row list equals the mined detections). SVMs submitted with 32 cores on n3 (the earlier runs used 16; only the speed differs).

## 2026-11-26: Guobei cross-fitted breakdown; report figures code
- Why the cross-fitted end-to-end A is 230/499 (DINOv2 hierarchical rbf_10, held fixed): with the threshold from the other four folds, fold 0 catches 77 of the 175 boxes the detector found (pooled threshold: 151), while folds 1-4 catch every box the detector found (24, 40, 20, 69). ConvNeXt linear_10 gives the same counts. The end-to-end misses outside fold 0 are detector misses (folds 1 and 3: 24/65 and 20/75 found).
- code/make_figures.py: `curves` drawn (results/oof_recall_fa_curve.csv; asserted equal to the report's false-alarm rate at the operating point; ResNet-50 Guobei still missing). `maps` and `gallery` written, not yet run.

## 2026-11-26: Guobei ConvNeXt-Tiny SVMs (job 30654); final-test job script
- Job 30654 (n3, 16 cores, 1:37:19, exit 0). Out-of-fold, conf >= 0.01: hierarchical (linear C=10) fa 27.04%, single (linear C=10) 25.00%; end-to-end A 304/499 both, B 363/499 both; unmatched alarms 7,960 and 6,887 over 8,357 frames; macro-F1 0.659 and 0.590. Cross-fitted (threshold and settings from the other four folds): A 230/499 both, coal+gangue instances flagged 14.4% and 14.5%. The cross-fitted DINOv2 numbers are A 230/499 both, flagged 11.3% (hierarchical) and 8.9% (single): the threshold from the other folds misses the hard boxes of fold 0, so it does not reach 95% there.
- Two-site average of hierarchical fa so far: DINOv2 9.28%, ConvNeXt 14.00%; ResNet-50 needs its Guobei run (30655 embeddings, then SVMs). The rule is unchanged.
- code/final_test.sh written; code/final_test.py `score` now also reports the detector alone (every detection at conf >= 0.01 kept) and takes the frame count from the manifest. `score` was exercised for the first time, for both set-ups, with Wangjialing out-of-fold data standing in as the target (temporary directory, not test): it ran and gave the expected near-perfect numbers, because the final model had been trained on those rows. Test has not been read.

## 2026-11-26: Guobei DINOv2 SVMs (job 30657): high false-alarm rate at the 95% operating point
- Out-of-fold, conf >= 0.01: hierarchical (rbf C=10) fa 17.49%, single (rbf C=100) 14.75%, end-to-end A 304/499 and 305/499, B 369/499 and 370/499; unmatched alarms 5,789 and 4,627 over 8,357 frames. loky printed one "worker stopped" warning; all 105 fits finished and every score is finite (asserted in code).
- Description on saved scores (hierarchical rbf_10, no rule changed): the false-alarm rate by recall of detector-found foreign_object (distinct-weighted) is 0.01% at 50%, 0.03% at 70%, 0.20% at 80%, 9.3% at 85%, 12.2% at 90%, 17.5% at 95%. Of 70 distinct detector-found foreign_object boxes, 14 (20%) score below -1.0, all in fold 0.
- Claude looked at those 14 crops: they show about four repeated items that are rock-like or crumpled-sheet-like lumps, unlike the rods in the other folds. So the 14 label boxes are far fewer physical objects, and the 95% target cannot be reached without lowering the threshold to them. Whether some are mislabelled was not established. No label, rule or threshold changed.

## 2026-11-26: Guobei DINOv2 embedded (job 30652); its SVMs submitted (30657)
- 304,991 crops, 3,528 s on n4 (16 cores), merged and checked. Guobei ConvNeXt SVMs (30654) still running; ResNet-50 embeddings (30655) running on n3.

## 2026-11-26: Correction (ResNet-50 job 30647)
- The entry below says the first frame came only after 52 min. Wrong: the log shows its first frame within the first few minutes, and no shard had reached its 500th frame when it was cancelled at about 52 min. The cause of the slowness on n5, n6 and n7 is not established. Ledger rows for 30648 and 30647 were added after that commit.

## 2026-11-26: Guobei ConvNeXt-Tiny embedded; ResNet-50 moved off node n7
- Job 30648 (n3, 32 cores): 304,991 crops at conf >= 0.01, 2,997 s, merged and checked (finite; row list equals the mined detections).
- 30647 (ResNet-50, n7) cancelled by us: about 1.5 cores of work in 40 allocated, first frame only after 52 min. Resubmitted as 30655.rachel on n3 (16 cores). Guobei ConvNeXt SVMs submitted as 30654.rachel.

## 2026-11-25: Report figures started
- code/make_figures.py: system architecture and out-of-fold detector recall per fold (rules A and B, conf 0.001, from results/detector_eval). Both drawn and checked by eye. The palette validator needs node, which is not installed; the documented pre-checked colours are used (at most three hues, plus marker shape).
- Report title approved by the owner.

## 2026-11-25: Wangjialing ConvNeXt-Tiny SVMs done (job 30651)
- Out-of-fold at the 95% operating point: hierarchical fa 0.96%, single 0.88%; end-to-end A 706/769 and 706/769. All three Wangjialing backbones are now scored; Guobei embeddings are still running.

## 2026-11-25: Guobei DINOv2 embeddings moved to a faster node; python-docx installed
- Job 30646 (node n6) cancelled by us after about 16 min: about 1 core of work in 40 allocated, cause not established (n5 and n7 jobs also slow, n3 and n4 normal). Resubmitted as 30652 (16 cores, node n4). 30647 (ResNet-50, n7) left running.
- python-docx 1.2.0 (with lxml 6.1.3) installed into env311 from the login node; lock file updated; torch and timm versions unchanged.

## 2026-11-25: Fast plan started; crops mined; Wangjialing embeddings and first SVM results
- Job 30639 (1920 fold 1 training) cancelled by us while queued; it never ran.
- Mining (conf >= 0.001, 1280 detectors): job 30642 Wangjialing, A foreign_object 747/769; job 30641 Guobei, A foreign_object 349/499 (both as recorded); 3,441 Guobei detections under 4 px dropped, 0 Wangjialing.
- CPU embeddings: Wangjialing 30643-30645 done (5,118 crops at conf >= 0.01, each backbone); Guobei 30646-30648 running.
- Wangjialing SVMs, out-of-fold, operating point 95% of detector-found foreign_object (end-to-end A 706/769 in every case): DINOv2 (30649) hierarchical fa 1.08% [0.69, 1.50], single 1.17% [0.76, 1.64]; ResNet-50 (30650) hierarchical 1.06%, single 0.92%. ConvNeXt-Tiny (30651) running. The differences are within the intervals. Coal/gangue macro-F1 0.84-0.85.

## 2026-11-25: imgsz 1920 Guobei fold 1 training submitted (job 30639)
- Project owner: "1, submit fold 1" (continue the recorded experiment after the fold 0 result). The administrator's answer about the deleted jobs has not been seen by Claude. One job, no dependencies, same settings as 30541 / the deleted 30543 (batch 8, 16 cores, 32 GB free-memory threshold, 10% utilisation rule, GPU wait up to 24 h). PBS state Q: 16 cores requested, 10 free.

## 2026-11-25: imgsz 1920 Guobei fold 0 evaluated (job 30637): no foreign_object gain on this fold
- Job 30637: exit 0, walltime 9 min 40 s, 265 s of it waiting (GPU 1 was at 4% when taken, 3 other processes on it). Predict 265.8 s for 2,387 frames, contended, not a latency figure; no frame hit max_det.
- Conf 0.001, 1280 -> 1920: rule A IoU 0.5 foreign_object 175/210 -> 175/210 (distinct 25/30 -> 25/30); IoU 0.3 182/210 -> 182/210 (26/30 -> 26/30); rule B raw 210/210 -> 210/210 (30/30). At conf 0.01: A 175 -> 168 (distinct 25 -> 24), B 210 -> 210.
- Coal distinct 890 -> 884 of 896; gangue distinct 13,733 -> 13,716 of 13,893 (A, conf 0.001). Detections per frame at conf 0.001: background 6.36 -> 6.10, ambiguous 12.81 -> 17.45. Fragment crops (rule B(b), detector-only) 317 -> 198.
- The 5 label boxes missed under A are the same at both sizes: the diagonal rod, frames 206-210 and their copies (best IoU medians 0.43/0.16/0.17/0.20/0.25 at 1280, 0.41/0.13/0.16/0.16/0.23 at 1920).
- One fold of five; the selection rule is not applied and folds 1-4 at 1920 are not trained. Evaluation JSON in results/detector_eval/.

## 2026-11-25: Evaluation job 30635 replaced by 30637 under the relaxed GPU rule
- 30635 waited about 20 min without finding a GPU under 10% use, never used a GPU, and was cancelled by us (qdel). Rule change recorded in DECISIONS.md (evaluations only). code/eval_detector.sh takes EVAL_MAX_UTIL (default 10). 30637 is the same evaluation with EVAL_MAX_UTIL=50.
- Ledger: 30635 added; its GPU-hours column is the PBS allocation, not GPU use. make_manifest.py rerun: split_manifest.csv unchanged.

## 2026-11-25: imgsz 1920 Guobei fold 0 evaluation resubmitted (job 30635)
- Project owner: "submit", after being asked to say so if the administrator had agreed. The administrator's answer itself has not been seen by Claude. Only the fold 0 evaluation (imgsz 1920) was submitted, as a single job with no dependencies (4 cores, 32 GB, GPU free-memory threshold 20,000 MB, GPU wait up to 8 h). It replaces 30542. PBS state R at 22:20, possibly waiting for an idle GPU.

## 2026-11-25: SVM settings approved by the owner; DINOv2 licence settled
- Approval recorded in DECISIONS.md; the code/classify.py guard now passes. No classifier has been trained: crops wait for the 1920 result, which waits for the administrator's answer on jobs 30542-30550. No jobs of ours are queued.
- DINOv2 licence checked at the official repository: Apache 2.0. make_manifest.py rerun after the DECISIONS change: split_manifest.csv unchanged (sha256 de1b093c8638...).

## 2026-11-25: Backbones downloaded; crop, embedding and SVM code written (login node; no jobs submitted)
- code/fetch_backbones.py: three timm backbones in weights/backbones/ (not tracked), SHA-256 in results/backbone_lock.csv; --verify OK for 6 files. All three load offline in timm 1.0.31 with 384 / 2048 / 768 outputs, ImageNet mean/std, bicubic. No HuggingFace token was used.
- code/mine_crops.py (+ .sh): indexes detections as crops. Checked on the 1280 detections (scratch output only): Wangjialing all folds A foreign_object 747/769, Guobei fold 4 74/109, as recorded; its rule-B catches and fragments are asserted equal to eval_detector.rule_b on every frame. 91 detections under 4 px dropped in Guobei fold 4, 0 in Wangjialing.
- code/embed_crops.py (+ .sh): CPU smoke test on 12 Wangjialing frames (53 crops), finite unit-norm embeddings; 12 sample crops looked at and correct. One of the two background crops drawn is a clear pale rock, unlabelled.
- code/classify.py (+ .sh): fit and report run end to end on synthetic embeddings (Wangjialing rows; synthetic vectors, so its numbers mean nothing). Scorer check: flagging every detection gives A/B 747/761 of 769 (Wangjialing) and 74/81 of 109 (Guobei fold 4, distinct 30/37 of 49), equal to the recorded evaluations. Checked: no training row from the held-out fold's copy groups or a purged frame. fit refuses to run on real data until the settings are approved.
- Not done: the GPU embedding path is untested; no real embedding or classifier exists. Crop mining still waits for the 1920 result.

## 2026-11-25: imgsz 1920 Guobei fold 0 trained; the remaining 1920 jobs were deleted by root
- Job 30541 (train Guobei fold 0, imgsz 1920, batch 8): exit 0, 100 epochs, walltime 6 h 59 min 29 s including 778 s GPU wait; train call 24,238.5 s (1280 fold 0: 7,443.9 s, not a controlled comparison because the GPU was shared with other jobs and the batch differs); peak GPU memory 20,512 MB allocated / 25,672 MB reserved. Weights last.pt. Ledger updated.
- PBS server log: at 15:29:24 on 2026-11-25 root@rachel deleted jobs 30542 (fold 0 evaluation) and 30543 (fold 1 training) while both were held on dependencies; 30544-30550 were then deleted by dependency. None of them ran. Root also deleted jobs 30456, 30458 and 30443 within the next 80 s (30444 went by dependency). The log gives no reason.
- Not resubmitted: the deletion was an administrator action, so the owner is to ask the administrator first. No 1920 evaluation exists yet and the selection rule has not been applied.

## 2026-11-25: Detector input-size experiment submitted (imgsz 1920, Guobei folds 0-4)
- Decisions recorded (fragments excluded from the main setup; rule B unchanged; 1920 experiment and its selection rule fixed before any run). code/train_detector.py run name gets an imgsz suffix when not 1280; code/train_detector.sh and code/eval_detector.sh accept free-memory, wait and IMGSZ overrides (defaults unchanged).
- Submitted as one serial chain: training 30541, 30543, 30545, 30547, 30549 (folds 0-4; batch 8; GPU free-memory threshold 32 GB; GPU wait up to 24 h), each followed by its evaluation 30542, 30544, 30546, 30548, 30550. afterok dependencies: a failure cancels the jobs after it.

## 2026-11-25: Foreign-object audit on the validation folds; corrections to the 2026-11-24 evaluation summary
- Jobs: 30467 / 30468 Wangjialing folds 3 / 4 evals (waited 3,089 s / 13,874 s for a GPU; A 179/187, B 185/187; A 188/193, B 192/193); 30472 audit smoke test (its images went to the compute node's /tmp, counts checked from the log); 30471 code/audit_fo.py; 30539 code/audit_credit.py (which detections earn each B credit). All exit 0, in the ledger.
- Totals at conf 0.001, detector-only: Guobei A 349/499 (distinct label boxes 74/112), B 436/499 (95/112); Wangjialing A 747/769, B 761/769.
- B-only objects reviewed by eye (Claude; first frame of each, 35 distinct label boxes): 28 credits are on the object; 5 are not (Guobei fold 3 frames 5014 and 5016, fold 4 frames 10069 and 10071: credited by rocks lying inside the foreign_object box that match no label; Wangjialing fold 4 frame 823: a small box at conf 0.002 on a neighbouring object); 2 are doubtful (Guobei fold 3 frame 5017, Wangjialing fold 0 frame 91). Removing the 5: Guobei B 424/499 (fold 3 65/75, fold 4 79/109), Wangjialing B 760/769.
- Several B credits exist only at very low confidence (Guobei fold 3 rod, frames 4879, 4881, 4882, 4884: 0.003-0.013).
- Missed under B, 25 distinct label boxes: 11 are covered by an oversized detection (covers >= 0.9 of the label box, IoU 0.1-0.5; mostly very low confidence), which rule B cannot credit by construction; 14 have no such detection. Guobei fold 1: one rod in 5 consecutive frames (7 copies each): 4 of 5 have an oversized box (max conf 0.003-0.17), 1 has none. Guobei fold 4: 11 of 12 have none, 1 oversized. Wangjialing: 6 oversized, 2 tiny low-contrast boxes in one frame (91).
- The Guobei non-A objects are long thin rods, sticks or cables, the same item often seen in consecutive frames, so "distinct label boxes" overstates the number of distinct physical objects. The audit does not establish why they are missed.
- 50 random fragment crops: 45 clearly show part of the object; 5 show mostly belt, rock or plain surface (gu f0 2087; wa f0 121 twice; wa f4 884; wa f4 918). Pool 1,049, not copy-deduplicated (Guobei copies over-represented).
- Corrections to earlier statements: (1) the 2026-11-24 entry and chat called Guobei fold-1 misses undetected; 4 of the 5 have an oversized low-confidence box. (2) Chat said rule B recovers all of fold 3; 10 of its 45 B-only instances are credited by rocks. (3) Chat said Wangjialing recall is 97-100% under both rules; fold 0 is A 95.3%, B 96.1%, and fold 3 A 95.7%. (4) Chat said 10 detectors; 12 were trained (5 folds + all, per site) and 10 evaluated.
- Outputs: results/fo_audit.csv, results/fo_audit_detail.csv (tracked); results/figures/audit/ (not tracked). Rules, thresholds and labels unchanged.

## 2026-11-24: All detectors trained; held-out evaluations for Guobei folds 0-4 and Wangjialing folds 0-2
- Ledger: 30346 Wangjialing "all" (1 h 44 min incl. 1 h 28 min GPU wait, exit 0); evals 30413-30416 Guobei folds 1-4 (57 min, 2 h 04 min, 1 h 42 min, 1 h 00 min; mostly waiting for an idle GPU, 3,217-7,221 s); 30417-30419 Wangjialing folds 0-2 (about 20 s each). All exit 0.
- Submitted: 30467/30468 evals for Wangjialing folds 3/4.
- Foreign-object recall on each held-out fold at conf 0.001 (instances; distinct objects in brackets). Rule A is IoU 0.5; rule B is detector-only at IoA 0.5:
  - Guobei fold 0: A 175/210 (25/30); B 210/210 (30/30).
  - Guobei fold 1: A 30/65 (5/10); B 30/65 (5/10).
  - Guobei fold 2: A 40/40 (8/8); B 40/40.
  - Guobei fold 3: A 30/75 (6/15); B 75/75 (15/15).
  - Guobei fold 4: A 74/109 (30/49); B 81/109 (37/49).
  - Wangjialing fold 0: A 121/127; B 122/127.
  - Wangjialing fold 1: A 95/95; B 95/95.
  - Wangjialing fold 2: A 164/167; B 167/167.
- Coal and gangue rule-A recall is at least 95.4% on every fold.
- Open item: Guobei fold-1 misses (35/65) and part of fold-4's are not recovered by rule B, so they are not fragment cases. They need the planned audit (contact sheet) before anything is concluded.

## 2026-11-24: All Guobei detectors and Wangjialing folds 0-2 trained; scoring regression check passed; evaluations submitted
- Ledger: 30348 Guobei "all" (4 h 13 min incl. waiting, exit 0), 30341/30342/30343 Wangjialing folds 0/1/2 (55 min, 25 min, 10 min wall incl. GPU waiting; exit 0), 30393 fold-0 eval rerun (4 min), 30412 score-only check (1 min 16 s, CPU).
- Regression check (job 30393 online scoring vs job 30412 rescoring of the saved full-precision CSV): rule A and rule B results byte-identical; rule A also identical to the original job 30337 (gangue 95,509; foreign_object 175/210 at conf 0.01). Rescoring from saved detections is exact.
- Held-out evaluations submitted (A and B, detector-only): 30413-30416 Guobei folds 1-4, 30417-30419 Wangjialing folds 0-2. Wangjialing fold 3 training (30344) at epoch 54; folds 4 and "all" queued.

## 2026-11-24: Guobei fold 3 trained; GPUs busy with other users; eval resubmitted
- Job 30340 (Guobei fold 3; GPU 1; 2 h 30 min, exit 0) added to results/compute_log.csv. Guobei folds 0-4 are all trained; Guobei "all" (30348) at epoch 88.
- Since about 16:43 neither GPU is idle under the selection rule: GPU 1 is used by another user's job (30371, about 20 GB, high utilisation) and GPU 0 by our 30348 plus other users' processes. Our waiting jobs (30341 Wangjialing fold 0, then its chain) recheck every 2 min for up to 8 h.
- Job 30365 (fold-0 eval rerun) waited 3 h 20 min without getting an idle GPU and would have hit its 4 h walltime: cancelled (qdel) and resubmitted as 30393 with walltime 12 h (code/eval_detector.sh default changed to 12 h). 30365 added to the ledger as cancelled.

## 2026-11-24: Git repository; Guobei folds 2 and 4 trained
- Git initialised (branch main) with .gitignore per DECISIONS.md "Code repository on GitHub"; remote origin = private GitHub repository belt-foreign-object-detection. SSH key ~/.ssh/id_ed25519_github created by the owner and registered on GitHub; ~/.ssh/config uses it for github.com only. Authentication test OK. Commits are made as the owner only (no co-author line). History before today is reconstructed as 10 stage commits (files at their current versions; commit times are real).
- Job 30347 (Guobei fold 4; rachel-gpu GPU 0, shared with other users' processes; 3 h 0 min 58 s, exit 0) and job 30339 (Guobei fold 2; GPU 1; 1 h 54 min, exit 0) added to results/compute_log.csv.
- Job 30365 (fold-0 prediction rerun at full precision) is waiting in gpu_pick for an idle GPU: both GPUs run our training (30340 Guobei fold 3, 30348 Guobei all). Its CPU request was lowered from 8 to 4 (qalter) because the node had 6 free cores.

## 2026-11-24: Rule B implemented; fold-0 rescored; detections stored at full precision
- DECISIONS.md: A primary + B secondary; rule B fixed; operating point option 2 (classifier threshold at 95% of detector-found foreign_object, out-of-fold); latency on the L40 with an exclusive GPU (owner: "approve B, option 2, L40"). Correction entry for the fragment-crop count (287 -> 202). make_manifest.py rerun after each change: byte-identical.
- Job 30338 (Guobei fold 1, rachel-gpu GPU 1, 1 h 43 min 50 s, exit 0; peak GPU memory 17.7 GB; in results/compute_log.csv). Not yet evaluated for foreign_object: held until rule B was fixed.
- code/eval_detector.py: rule B (detector-only: every detection treated as foreign_object, the upper bound for the classifiers), IoA 0.5 with 0.3/0.7 sensitivity, B-only credits listed for the audit, --score-only mode (rescores the saved detections CSV, no GPU) via code/score_detector.sh.
- Job 30364 (score-only, fold 0; rachel-n2, 1 core, 40 s; in results/compute_log.csv): rule B at conf 0.01: foreign_object A 175/210, B 210/210 (distinct A 25/30, B 30/30); IoA 0.3 and 0.7 also 210/210; fragment crops 202 (195 at IoA 0.7).
- Regression check failed narrowly: rescoring from the CSV gave gangue 95,510 vs 95,509 and background 2.63 vs 2.64 per frame, because the CSV stored coordinates rounded to 0.1 px. Fix: coordinates and confidence are written at full precision, and scoring uses float64 both online and when rescoring. Old files kept: results/detections/guobei_fold0_yolo11s__fold0_val.job30337_rounded.csv, results/detector_eval/guobei_fold0_yolo11s__fold0_val.job30337.json. Job 30365 reruns fold-0 prediction; then score-only must reproduce it exactly.

## 2026-11-24: Guobei fold-0 detector trained and evaluated; thin-rod failure found; remaining 11 runs queued
- Job 30333 (code/train_detector.sh; rachel-gpu, GPU 1 L40, 16 cores; 2 h 3 min; in results/compute_log.csv): 100 epochs, train 6,263 s + per-epoch validation 1,160 s; about 63 s training per epoch for 5,130 frames; peak GPU memory 17.2 GB allocated, 22.9 GB reserved. PBS resources_used.mem 117 GB (vmem 2.2 TB) against 64 GB requested, with cache=False: taken to be per-process accounting of shared memory across 14 dataloader workers; not enforced, no kill.
- Learning curve (held-out fold 0, all objects): flat from about epoch 20; recall 0.951 (ep 10) to 0.955-0.964 (ep 20-100); mAP50 alternates between about 0.974 and 0.982 between epochs. Epoch count unchanged (100): no evidence for a change, and the held-out fold is not used to select it.
- Job 30336 (eval) failed: CUDA OOM. Ultralytics 8.4 treats a list source as one batch (2,387 frames preprocessed at once, 24.6 GB, then a 64 GB request). Fixed in code/eval_detector.py (chunks of 8; checks one result per image). Job 30337 (rachel-gpu, 3 min 40 s; 196 s prediction for 2,387 frames; no frame hit max_det): results/detections/guobei_fold0_yolo11s__fold0_val.csv, results/detector_eval/guobei_fold0_yolo11s__fold0_val.json.
- Detector recall on held-out fold 0 (IoU 0.5, one-to-one): coal 6,209/6,272 (99.0%), gangue 95,509/97,251 (98.2%), foreign_object 175/210 (83.3%) at conf 0.01; foreign_object is 175/210 at every threshold from 0.001 to 0.25. IoU 0.3: foreign_object 182/210 (86.7%). Distinct boxes: foreign_object 25/30. At conf 0.01: per frame 42.7 matched, 2.0 on unknown boxes, 2.6 background (IoU < 0.1), 4.2 ambiguous detections.
- All 35 missed foreign_object boxes are one physical object: a long thin rod lying diagonally, frames 206-210 (5 distinct boxes, each frame repeated 7 times). Its axis-aligned box (about 1,750 x 830 px) is mostly belt. The detector places several boxes on segments of the rod (conf up to 0.82) with IoU 0.16-0.43 to the label box, so no detection matches. Same weakness as the thin rods and wires noted in the content check, and as the belt-edge false alarms. These fragment detections fall in the ambiguous band (0.1-0.5), so under the current rules they would be excluded from classifier training. Images: visual check of frames 206 and 208.
- Remaining 11 YOLO11s runs queued (owner: "wait for fold 0, then queue the rest"), without per-epoch validation, in two chains with depend=afterany: chain A 30338 Guobei f1 -> 30339 f2 -> 30340 f3 -> 30341-30346 Wangjialing f0-f4, all; chain B 30347 Guobei f4 -> 30348 Guobei all. 30338 claimed GPU 1; 30347 waiting for an idle GPU.

## 2026-11-24: GPU picker waits and claims; detector evaluation script
- code/gpu_pick.sh extended: if no GPU is idle, it rechecks every GPU_RETRY_S (120 s) for up to GPU_WAIT_S (training and evaluation jobs: 28,800 s) before exiting with code 3. Our jobs record their chosen GPU in logs/gpu_claims/<uuid> under a flock, so two of our jobs starting together cannot take the same GPU; claims of jobs no longer in qstat are removed as stale; a job removes its claim at exit. Login-node test with stub nvidia-smi/qstat (two idle GPUs, three jobs started together, one stale claim): stale claim removed; jobs 1 and 2 got different GPUs; job 3 waited and exited with code 3; no claims left.
- Observation from job 30333's GPU monitor: from 08:51 another user's job (30335, phn_net) ran on the same GPU 1. Epoch times did not change (74-75 s per epoch throughout). Latency measurements later need an exclusive GPU and must record co-tenancy.
- code/eval_detector.py + .sh (new): runs a run's final-epoch weights over a frame set at conf >= 0.001; writes every detection with its best IoU and the class of that box to results/detections/<run>__<set>.csv; one-to-one greedy matching per confidence threshold (0.001-0.25) at IoU 0.5 and 0.3; recall per class over all boxes and over distinct boxes (identical class + coordinates count once); detections per frame split into matched / on unknown / background (IoU < 0.1) / ambiguous. Refuses test sets. Matching checked on synthetic boxes (duplicate detection left unmatched; detection on an unknown box set aside).

## 2026-11-24: Guobei fold-0 detector job 30332 failed; fixed and resubmitted as 30333
- Job 30332 (rachel-gpu, GPU 1, 12 cores; 3 min 12 s; in results/compute_log.csv as failed) completed epoch 1 (89 s including 15 s validation; held-out fold 0: P 0.939, R 0.949, mAP50 0.974, mAP50-95 0.584) and then crashed in code/train_detector.py: in Ultralytics 8.4.218 trainer.tloss is a dict, not a tensor. Fixed (dict formatted as name=value) and tested.
- The job log showed exit code 0 despite the crash: the EXIT trap in code/gpu_pick.sh ran commands before calling _pbs_common_exit, so $? was lost. Fixed (status saved first and restored); tested with a failing stub (now reports rc=1). The ledger row for 30332 shows exit 1 (from the PBS server log).
- PBS reported resources_used.mem 359 GB (vmem 524 GB) against 96 GB requested, with cache='ram' and 10 dataloader workers. Ultralytics also warns that cache='ram' can make training non-deterministic. Changed to cache=False (frames decoded from disk every epoch; deterministic) and the job request to 16 cores, 64 GB.
- Failed run's outputs moved to runs/detector_failed/guobei_fold0_yolo11s_job30332/ (with its log job30332.out), so the run directory name is free.
- Job 30333 submitted with the fixes (same settings otherwise).

## 2026-11-24: Detector settings recorded; YOLO-format data built; Guobei fold-0 training submitted
- DECISIONS.md: "Detector settings fixed" (owner approved): YOLO11s class-agnostic, whole frame at 1280, unknown boxes as positives for the detector (supersedes 2026-10-17 masking for the detector only), 100 epochs with final-epoch weights, IoU rules (match 0.5, also 0.3; background < 0.1; 0.1-0.5 excluded). make_manifest.py rerun: byte-identical (sha256 de1b093c...c135).
- Job 30331 (code/make_yolo_data.sh, env311/bin/python code/make_yolo_data.py; rachel-n1, 2 cores, 3 min 16 s; in results/compute_log.csv). Writes data_yolo/<site>/ (labels_master, symlinked sets, fold0-4.yaml, full.yaml) and results/yolo_frames.csv (10,274 rows, sha256 c8580fbe...88c3). ALL CHECKS PASSED: XML sizes match, no unexpected labels or degenerate boxes, class totals equal results/crop_index.csv (Guobei coal 15,340, gangue 260,060, foreign_object 605; Wangjialing 1,310 / 1,608 / 929), unknown boxes Guobei 10,421, Wangjialing 301; fold sets equal results/cv_folds.csv; test frames in no training set.
- Set sizes (frames): Guobei fold train/val 5,130/2,387, 4,917/2,000, 5,419/1,700, 5,708/1,705, 7,192/565; full_train 8,357; test 900. Wangjialing 533/164, 464/153, 466/154, 543/153, 544/153; full_train 777; test 240.
- code/train_detector.py and code/train_detector.sh written (logs per-epoch train/val time and peak GPU memory to epoch_log.csv, hardware and versions to summary.json; refuses to overwrite a run; YOLO_OFFLINE=1). Ultralytics re-fires on_fit_epoch_end for its final best.pt evaluation; that call is skipped in the epoch log.
- Job 30332 submitted: Guobei fold 0, YOLO11s, --val (per-epoch validation on the held-out fold, for the learning curve only), 12 cores, 96 GB, 1 GPU.

## 2026-11-24: GPU selection helper and smoke test; object-size and unknown-box measurements
- code/gpu_pick.sh (new; sourced after code/pbs_common.sh): implements the GPU selection rule (DECISIONS.md 2026-10-17). Samples nvidia-smi 5 times 2 s apart; a GPU qualifies only if utilisation < 10% and free memory >= GPU_MIN_FREE_MB (default 20,000 MB) in every sample; sets CUDA_VISIBLE_DEVICES to the GPU UUID (CUDA_DEVICE_ORDER=PCI_BUS_ID); exits with code 3 if none is idle. A background monitor logs the chosen GPU's utilisation, memory and compute PIDs every GPU_MON_S s (default 300) to logs/gpu_monitor_<jobid>.csv. Also exports YOLO_CONFIG_DIR.
- Job 30330 (code/gpu_smoke.sh; rachel-gpu, Xeon Gold 5318N, 4 cores, 1 GPU, 42 s; in results/compute_log.csv): GPU 0 was 45% busy, so GPU 1 (L40, UUID GPU-991dde78...) was chosen. torch sees 1 device; matmul OK; yolo11s predicts on a Guobei test frame at imgsz 1280 (6.6 ms inference, first call). Peak GPU memory 776 MB. GPU 1 already held one idle process of another user (435 MB) before the job; the monitor now logs PIDs rather than a count for that reason (edited after the job; syntax-checked).
- Object sizes (kept frames, results/crop_index.csv): Guobei frames 4096x2168, Wangjialing 1440x1080. Whole frame resized to 1280 px wide: 5th-percentile box short side Guobei coal 27 px, gangue 33 px, foreign_object 25 px; Wangjialing 49 / 52 / 67 px; no box under 8 px. At 640 px, Guobei foreign_object 5th percentile 13 px. Median foreign_object short side at 1280: Guobei 85 px, Wangjialing 242 px (objects about 3x larger in Wangjialing pixels). Boxes per frame: Guobei median 30 (max 91), Wangjialing median 3 (max 14).
- Unknown boxes in kept frames: Guobei train 9,990 in 4,795 of 8,072 frames (59%), val 431 in 194 of 285, test 0; Wangjialing train 273 in 191 of 625, val 11, test 17. Visual check (Guobei train frame 46, Wangjialing train frame 167): unknown boxes are rocks like the labelled ones, of uncertain class.

## 2026-11-24: Ultralytics installed into env311; pretrained weights downloaded
- Login node, owner permission (DECISIONS.md, 2026-11-24). Command: env311/bin/python -m pip install ultralytics -c <constraints> with torch==2.6.0+cu124, torchvision==0.21.0+cu124, numpy==2.4.6, pillow==12.3.0 pinned. Pre/post pip freeze diff: no existing package changed version.
- Added (22): ultralytics 8.4.218, ultralytics-thop 2.2.5, ultralytics-platform 0.1.121, opencv-python 5.1.0.95, matplotlib 3.11.2, polars 2.1.0, psutil 7.2.2, nvidia-ml-py 13.615.71, requests 2.34.2, and their dependencies. Import check: torch 2.6.0+cu124, torchvision 0.21.0+cu124, cv2 5.1.0, ultralytics 8.4.218.
- requirements.env311.lock.txt regenerated (46 -> 68 packages), sha256 6f67c64b03190f6d64ec8b0f472c673ca860ffcf41b5dcb56ef1fe5a31df7112.
- Ultralytics config kept in the project: YOLO_CONFIG_DIR=weights/ultralytics_cfg (jobs must export it). Telemetry disabled (settings sync=False).
- Downloaded on the login node (compute nodes have no DNS), from github.com/ultralytics/assets release v8.4.0: weights/yolo11n.pt sha256 0ebbc80d...4ee1, yolo11s.pt 85a76fe8...02d5, yolo11m.pt d5ffc1a6...5b95 (COCO-pretrained). Plotting font weights/ultralytics_cfg/Ultralytics/Arial.ttf.
- Licence: Ultralytics is AGPL-3.0; to be stated in the paper.

## 2026-11-24: Cross-validation folds generated
- Command (login node, CSV only): env311/bin/python code/make_folds.py. Inputs: manifest sha256 de1b093c...c135, copy_groups sha256 a0a5af71...a97fe. Output results/cv_folds.csv: 9,134 rows (all kept train + val frames), sha256 7b656cc88573870ceedc5aa0d301295e9dfcd341073449e700762ab2a46f43bf. All built-in checks passed (each frame once, no group split across folds, none purged for its own fold, fold sizes differ by at most one group).
- Guobei (1,704 groups, 8,357 frames): held-out groups / frames / distinct foreign_object: 341/2,387/30, 341/2,000/10, 340/1,700/8, 341/1,705/15, 341/565/49. Training groups after purge: 1,243, 1,123, 1,124, 1,123, 1,243.
- Wangjialing (766 groups, 777 frames): 153/164/114, 153/153/95, 154/154/167, 153/153/187, 153/153/193. Training groups after purge: 533, 453, 455, 532, 533.
- Matches the expected sizes in DECISIONS.md (2026-11-24, CV layout); distinct foreign_object per fold cross-checked independently from results/crop_index.csv.
- Analysis behind the layout: Guobei train + val hold 112 distinct foreign_object boxes in 92 scenes (499 counted with repeats); distinct scenes come from four contiguous source sequences (frames 1-469, 3284-3423, 4264-5073, and val).

## 2026-11-24: Misaligned frames dropped; content-based label check finds no further misalignment
- Manifest regenerated with status dropped_misaligned for the 278 Guobei train frames 3705-3982 (DECISIONS.md, 2026-11-24). Exactly 278 rows changed; no row or path changed. sha256 de1b093c8638ddac22d6adae2942fcfcb731d79b08889ae54f2ed3a25d48c135.
- Kept now: Guobei train 8,072 / val 285 / test 900 (898 primary_eval); Wangjialing 625 / 152 / 240 (235 primary_eval). Kept foreign_object boxes: Guobei 465 / 34 / 106; Wangjialing 577 / 192 / 160. The dropped frames held no foreign_object boxes.
- Job 30319 (find_duplicates.py v3; rachel-n1, 37 s): copy groups recomputed without misaligned frames. duplicate_frames.csv byte-identical to v2. copy_groups.csv sha256 a0a5af71...a97fe. Guobei: 8,357 train + val frames in 1,704 groups (1,419 with more than one frame), matching the 1,704 shared box sets; the 980-frame chain is gone. No group spans train and val.
- Job 30318 (code/check_label_content.py; rachel-n2, 16 cores, 1 min 43 s). Output results/label_content.csv, results/label_content_montages/ (24). Validation on 278 known-misaligned vs 702 known-consistent frames: own-box contrast AUC 1.000 (medians 0.135 vs 0.662); margin vs null AUC 0.999; edge-based scores useless (AUC 0.31, 0.39). Threshold 0.1944 (95th percentile of misaligned) flags 0 of 702 consistent frames.
- Flagged outside the known set: Guobei train 5 (one repeat group, 4906/5716/6526/7336/8146), Guobei test 5, Wangjialing train 20, val 16, test 13. Visual review (Claude) of all 24 montages plus Guobei train 4906, with full-resolution zooms of Wangjialing test 1084 and val 857: all correctly labelled. The low scores come from faint objects (thin wire, rods, planks, nets, small rocks in mostly-belt boxes). No further frames dropped.
- Observation for the method: low-contrast foreign objects (wire, rods, nets, planks) dominate the faint end. This is the same appearance as the belt-edge false alarms reported by the owner, so belt edges and real rods are a hard pair to separate.
- Limitation for the paper: the content check detects gross misalignment (validated on dense Guobei frames). It cannot detect small box errors or missing boxes.

## 2026-11-24: Image/label misalignment scan
- Job 30317 (code/check_label_alignment.sh, env311/bin/python code/check_label_alignment.py; rachel-n1, 1 core, 10 s; in results/compute_log.csv). Output results/label_alignment.csv (980 rows, sha256 50d5096a...d29d12a). Method: frames sharing a complete box set should show the same image; images clustered by phash (distance 10 or less); minority clusters flagged suspect.
- Guobei: 1,704 shared box-set groups cover all 11,928 train and val frames; test frames (900) all have unique box sets. 140 groups show more than one image: 702 frames consistent, 278 suspect. All suspects are train, kept, in one run: frames 3705-3982 (two of the seven repeats of the 140-frame sequence in 3284-4263).
- Visual checks: frame 3706 (boxes fit image 3286, not its own image) and frame 3844 (boxes on empty belt; rocks unboxed) are misaligned; frame 4143 (consistent) fits. Each misaligned scene also appears 5 times correctly labelled elsewhere in train.
- Wangjialing: 1,198 of 1,200 frames have unique box sets, so this method cannot check Wangjialing or Guobei test. A content-based check is proposed for those.
- No manifest change yet; awaiting owner decision.

## 2026-11-24: Near-copy deduplication applied; copy groups; image/label misalignment found
- Job 30316 (code/find_duplicates.py v2; rachel-n1, 1 core, 26 s; in results/compute_log.csv). results/duplicate_frames.csv sha256 7fbfbbe2...0157ca; results/copy_groups.csv sha256 9958fd7d...ca6914. Reasons: Guobei val copy_of_train 1,583, within_split_copy 1,710; test_near_copy 2. Wangjialing train copy_of_test 15; val copy_of_test 3, copy_of_train 2, within_split_copy 3; test_near_copy 5.
- Manifest regenerated (new column primary_eval), sha256 ece84d64753f79e768fd13640875f05fce6efd743f7ef2746b799676ed5ecd6e. Kept: Guobei train 8,350 / val 285 / test 900 (898 primary_eval); Wangjialing 625 / 152 / 240 (235 primary_eval). Kept foreign_object boxes: Guobei 465 / 34 / 106; Wangjialing 577 / 192 / 160. Matches the decision (Guobei val 285 vs ~286 estimated: the estimate used phash only; the implementation also uses shared boxes).
- Copy groups (train + val kept): Guobei 8,635 frames in 1,565 groups. Every Guobei train frame is in a group of 5-7 identical frames (e.g. 1 = 470 = 939 = 1408 = 1877 = 2346 = 2815, period 469), so train holds about 1,280 distinct scenes plus the block below. The 285 single-frame groups are exactly the deduplicated val frames. No group spans train and val. Wangjialing: 777 frames, 766 groups.
- One Guobei group of 980 frames (3284-4263, contiguous) has internal phash distances up to 44. Investigation: the block is a 140-frame sequence repeated 7 times. In one repeat the images are shifted one frame relative to their annotations. Example: frame 3706 shows the scene of 3285 (phash 0, brightness-altered), but its XML has all 63 boxes of frame 3286 (identical coordinates; phash 30 to its own image). Visual check: 3706's boxes drawn on image 3706 sit on empty belt; drawn on image 3286 they fit. So some Guobei frames carry another frame's labels.
- Job 30317 (code/check_label_alignment.py) scans all frames for this: frames sharing a full box set but showing different images. Submitted; results pending.

## 2026-11-24: Deduplication rule C applied; manifest regenerated
- Job 30315 (code/find_duplicates.sh, env311/bin/python code/find_duplicates.py; rachel-n1, 1 core, 48 s; in results/compute_log.csv). Input results/frame_hashes.csv (sha256 59355d95...ccf3). Output results/duplicate_frames.csv: 2,173 rows (sha256 b4267feb...692de2b). Guobei val copy_of_train 1,583, val within_split_copy 570; Wangjialing train copy_of_test 15, val copy_of_test 3, val copy_of_train 2.
- code/make_manifest.py now marks these frames dropped_duplicate (dropped_buffer takes precedence). Rerun on the login node. Exactly 2,173 rows changed status; no row or path changed; test sets unchanged. New manifest sha256 1e8777b588a298a2592fbcc5eed4ef630d9df5561d4b23565f136c54819196b2.
- Kept frames (code/count_kept_boxes.py): Guobei train 8,350, val 1,425, test 900. Wangjialing train 625, val 155, test 240. Kept foreign_object boxes: Guobei 465 / 170 / 106; Wangjialing 577 / 195 / 160.
- Difference from the proposal: Wangjialing val 155, not 144. Verified cause: 11 kept val frames (809, 810, 816, 824, 830, 831, 843, 852, 857, 859, 896) match only train frames inside the 720|721 buffer, which are never used. The proposal's estimate wrongly counted buffer frames as partners. The implemented result follows the adopted rule (kept partners only).
- Open: near-copies within splits (phash 2 or less, not byte-identical) remain. Guobei val: 2,835 pairs, none adjacent, at fixed gaps (83, 808). Visual check: 9934 vs 10742 is the same frame with altered brightness, so val contains brightness-altered copies. Collapsing would leave 286 val frames with 34 foreign_object boxes. Guobei test: 2 pairs (would remove 2 frames, 3 gangue boxes). Wangjialing val: 3 pairs (3 frames). Wangjialing test: 6 pairs, 2 of them adjacent frames (would remove 5 frames, 5 foreign_object boxes). Awaiting owner decision.
- Crops need no re-cut; training reads crops via kept frames in the manifest.

## 2026-11-24: Near-duplicate analysis complete; deduplication proposal awaiting owner
- Job 30312 (code/near_dup_analysis.sh, env/bin/python code/near_dup_analysis.py; rachel-n1, Xeon Gold 5318N, 8 cores, 9 min 11 s; first job using code/pbs_common.sh; in results/compute_log.csv). Outputs: results/frame_hashes.csv (14,028 rows), results/frame_nearest.csv (28,056 rows), results/dup_montages/ (151 pairs). Log: logs/near_dup_analysis.out.
- phash distances are always even (each 64-bit phash has exactly 32 bits set), so the effective steps are 0, 2, 4, ...
- Guobei: val frames whose nearest train frame is at distance 0: 1,517; at 2: 66; at 4 and 6: none; at 8: 9. Clear gap. Test: nearest train or val frame at distance 6 or more. Calibration: frames over 300 apart, same split, mostly at 14 or more.
- Wangjialing: no gap. Adjacent frames range 0-30 (slow, staged belt). Test frames at distance 0 to train: 14.
- Visual checks (Claude, montages): Guobei val-train at 2 is the same frame with changed brightness. Guobei test-train at 6 and 8 are different scenes (sparse belts). Wangjialing test 995 - train 228 at 2 is the same staged scene with a plank added (partial copy: coal and gangue shared, foreign object differs). Wangjialing at 4 (4 samples), 6, 8, 10: different scenes, though some physical objects reappear.
- Object-level check (identical class and exact box coordinates across splits, from results/crop_index.csv): Guobei 1,581 val frames share boxes with train (agrees with 1,583 by phash at 2 or less); test shares none. Wangjialing: 9 test frames share boxes with train, 1 val frame.
- Annotation conflicts on byte-identical Wangjialing images (17 train/val/test pairs at distance 0, kept frames): 14 agree (matched IoU 0.91-1.00). 3 conflict: train 230 = test 1020 (box [1304,771,1410,915] gangue vs coal); train 235 = test 1046 (box [885,307,1142,602] gangue vs coal); train 231 = test 1030 (train has an extra small foreign_object box inside a larger one).
- Within-split exact copies: Guobei train 1,218 extra, val 1,343 extra, test 0; Wangjialing train 5, val 0, test 0.
- Belt-buffer cross-check: Wangjialing dropped_buffer frames 661-719 have distance-0 matches in val 721-758, which confirms the 720|721 buffer.
- Proposal recorded in DECISIONS.md (2026-11-24, deduplication); manifest not changed yet.

## 2026-11-24: Object crops extracted; all checks passed
- Job 30307 (code/make_crops.sh, env311/bin/python code/make_crops.py --workers 16; rachel-n2, 16 cores, 37 min 14 s; in results/compute_log.csv). Log: logs/make_crops.out.
- 410,109 crops written to crops/<site>/<split>/<class>/, one row each in results/crop_index.csv (sha256 8563c6437f72c3c87c61ff2426e936638b3f1e09c09480c9740d172bdf1fb05b). Crops on disk = index rows.
- Crops + skipped boxes per (site, split, class) equal the DATASET.md counts for all 18 cells. No boxes were clipped and none were under 4 px. No missing XML, size mismatches or unexpected labels.
- Settings: margin 0.1, long side at most 512, minimum box side 4, JPEG quality 95. Python 3.11.17, Pillow 12.3.0. Manifest sha256 2833a970...25d8.
- Unknown boxes skipped: Guobei train 10,728, val 4,007, test 0; Wangjialing train 273, val 12, test 17. This matches DECISIONS.md and resolves the 280 vs 273 discrepancy: DATASET.md's 280 (Wangjialing train) is before the 720|721 buffer, 273 after.
- Smoke test beforehand on 3 frames per site, with a visual check of box placement on Wangjialing frame 1.
- Crops still include frames that duplicate across splits (job 30309). They will be filtered by frame once a deduplication decision is made, not re-cut.

## 2026-11-24: Cross-split duplicate frames found in the released detection splits
- Job 30309 (code/check_frame_duplicates.sh, env/bin/python code/check_frame_duplicates.py; rachel-n1, 8 cores, 9 min 42 s). Log: logs/check_frame_duplicates.out. All 14,028 manifest frames: MD5 and phash.
- Guobei (12,828 frames): 1,704 byte-identical groups, 37 of them spanning splits. Train contains repeated sequences (frame 1 = 470 = 1877, 2 = 471 = 1878, and so on). Cross-split phash pairs at distance <= 0/2/4/6/8/10: train x val 6,652 / 7,909 / 7,952 / 7,952 / 8,079 / 9,913; train x test 0 / 0 / 0 / 5 / 23 / 153 (minimum 6); val x test 0 / 0 / 0 / 2 / 14 / 62 (minimum 6). Examples at distance 0: val 8351 = train 4301; val 9125-9161 = train 4265-4300.
- Wangjialing (1,200 frames): 19 byte-identical groups, 15 spanning splits: train 224-235 = test frames 975-1046 (12 frames), train 28 = test 992 (and train 227), train 30 = test 1023, train 222 = val 950, train 223 = val 958. Pairs at distance <= 0/2/4: train x val 97 / 581 / 1,462; train x test 15 / 16 / 51; val x test 0 / 6 / 74.
- Consequence: the released splits leak across splits. Guobei val is largely duplicated from train, which would bias threshold setting and model selection. Wangjialing test holds exact copies of train frames. The boundary-only checks of 2026-10-17 could not detect this, because the copies are far from the boundaries.
- The log printed only the first 50 groups and 200 pairs per split pair. Job 30312 (code/near_dup_analysis.sh) writes the complete per-frame nearest-neighbour table, calibration distributions and sample montages. A deduplication decision is needed before any training; none taken yet.
- Compute: jobs 27448-30309 added to results/compute_log.csv (code/compute_ledger.py). New code/pbs_common.sh records hardware and usage inside each job, first used by job 30312.

## 2026-11-24: Duplicate check of released image_classification crops
- Job 30306 (code/check_cls_duplicates.sh, workq, env/bin/python code/check_cls_duplicates.py). Log: logs/check_cls_duplicates.out. MD5 of every file in the productive-state image_classification folders of both sites.
- Guobei: 108,027 files, 98,505 distinct contents. No content shared between train, val and test; no content under two classes. Extra copies within a split: train 6,189, val 0, test 3,333. Distinct per class, val vs test: coal 975 vs 902; foreign_object 630 vs 630; gangue 19,266 vs 16,116; unknown 734 vs 624. The identical val/test counts are not caused by val/test copies, but test contains repeated files.
- Wangjialing: 4,508 files, 4,489 distinct contents. Shared train and test: 12 contents (coal and foreign_object); shared train and val: 1; extra copies within train: 6.
- Consequence: the released crops are unsuitable for evaluation (repeats inside Guobei test, cross-split copies in Wangjialing). This supports the 2026-11-24 decision to cut crops from detection frames.
- Follow-up: job 30309 (code/check_frame_duplicates.sh) checks every detection frame for byte-identical and near-identical (phash) pairs across splits. Earlier leakage checks covered only split boundaries. Pairwise distance code checked against plain Python on 4 frames before submission.
- Job 30307 (crop extraction) still running at the time of this entry.

## 2026-11-24: scikit-learn and timm installed in env311
- Permission: project owner (DECISIONS.md, 2026-11-24, GPU use and package installs permitted).
- Command (login node): env311/bin/python -m pip install -c constraints (torch==2.6.0+cu124, torchvision==0.21.0+cu124) --extra-index-url https://download.pytorch.org/whl/cu124 scikit-learn timm. Dry run first confirmed torch would not change.
- Result: torch 2.6.0+cu124, torchvision 0.21.0+cu124 (unchanged), scikit-learn 1.9.1, timm 1.0.31, numpy 2.4.6. Import check passed.
- Lock file: requirements.env311.lock.txt (pip freeze, 46 packages). requirements.lock.txt remains the lock for env.
- CUDA with the new packages not yet re-checked in a GPU job.
- CLAUDE.md updated (2026-11-24 section) to reflect the new permissions; manifest rerun, byte-identical.

## 2026-11-24: Approach changed to embeddings plus SVMs; manifest regenerated
- Decisions recorded in DECISIONS.md (2026-11-24): embedding model plus SVMs; hierarchical SVM preferred for safety if it performs at least as well, judged on validation data only.
- Command: env/bin/python code/make_manifest.py (login node, rerun after the DECISIONS.md change). 14,028 rows, counts unchanged; byte-identical to the previous manifest (cmp).
- Classification crop counts recorded in DATASET.md (2026-11-24). Guobei val and test crop counts are identical in every class; whether the files are duplicates is still to be checked in a PBS job.

## 2026-10-17: CUDA verified in GPU job
- Job 27467 (cuda_check.sh, queue gpu, ngpus=1): torch 2.6.0+cu124, CUDA 12.4, driver 555.42.02 (CUDA 12.5). torch.cuda.is_available() True; device count 2 (both NVIDIA L40).
- CUDA_VISIBLE_DEVICES was empty, so the job could see both GPUs.
- GPU 0 at 98% utilisation with about 24 GB used by two processes not from this job. GPU 1 idle.
- Training must set CUDA_VISIBLE_DEVICES explicitly. Use GPU 1 only after the administrator confirms it.

## 2026-10-17: Storage not a constraint
- Stated by the project owner: storage is not a concern. Both zips (DsCGF-1.zip, DsCGF-5.zip) are kept as the verified source copies.
- Removed from the administrator request. Cleanup is for tidiness only.

## 2026-10-17: Boundary decisions kept; caveat stated
- Kept the pixel-based boundary decisions. Guobei decision no longer provisional.
- Visual checks: Guobei 8350|8351 clean; 11928|11929 shows some pieces carrying across; within-train control 2000|2121 shows the same pieces persisting over 121 frames.
- Paper must state that splits are temporal, not object-disjoint, at both sites. Recorded in DECISIONS.md (2026-10-17).
- Still open: DATASET.md count correction; CLAUDE.md rule on using split_manifest.csv.

## 2026-10-17: Split manifest written
- Generated by code/make_manifest.py into results/split_manifest.csv (14,028 rows: site, split, frame, path, status).
- Guobei (productive-state object detection): train 8,350, val 3,578, test 900, all kept.
- Wangjialing: train 640 kept + 80 dropped, val 160 kept + 80 dropped, test 240 kept. Drops are frames 641-800 (720|721 buffer).
- Counts checked against the decisions in DECISIONS.md. The manifest is generated, so rerun the script after any change to a decision.

## 2026-10-17: Wangjialing 960|961 decay check; no buffer
- Across-boundary distances 18-22; same-gap val medians 5-13. No excess similarity at any offset up to 80.
- Decision: no buffer at 960|961. Recorded in DECISIONS.md (2026-10-17).
- Boundary decisions now complete: Wangjialing 720|721 buffered (80 frames each side); Wangjialing 960|961 and both Guobei boundaries unbuffered (Guobei provisional pending visual check).
- Still open: Guobei visual check; split manifest; DATASET.md count correction.

## 2026-10-17: Guobei decay check; buffer decision
- Guobei boundary decay (productive_state object detection, offsets 0-200): no excess similarity at either boundary. Numbers in logs/guobei_decay.out.
- Decision: no buffer for Guobei. Wangjialing keeps the 80-frame buffer each side. Recorded in DECISIONS.md (2026-10-17).
- Still open: visual check of one pair at each Guobei boundary; Wangjialing 960|961 decay check; split manifest.

## 2026-10-17: DsCGF-5 extraction completed
- First extraction of DsCGF-5.zip was incomplete: only object_detection (2,400 files) was on disk.
- The first unzip ran on the login node, which was a mistake (heavy I/O on a shared node).
- Completed with unzip -n (skips existing files). Final counts, matching the zip's file-only counts: image_classification 4,508; instance_segmentation 1,203; object_detection 2,640.
- Zip integrity: unzip -tq reports no errors.
- DsCGF-5 file count is 8,351 (4,508 + 1,203 + 2,640). The 8,382 figure from unzip -l counts directory entries. Reconcile the figure in DATASET.md.
- Wangjialing object-detection image count is 1,205, not the 1,200 expected. Cause still open; see the split check.

## 2026-10-17: Wangjialing 720|721 leakage confirmed; buffer decided
- Phash decay across 720|721 stays below same-gap train baseline out to 60 frames per side; reaches baseline at 80. Full table in DECISIONS.md (2026-10-17).
- Visual check on 720|721, 700|741, 660|781 done on thumbnails. Same objects are visible on both sides at 41 frames apart.
- Decision: 80-frame buffer each side, train 641-720 and val 721-800 removed. Guobei and 960|961 decay checks still pending.

# Project progress log

## 2026-10-17 (environment)
- PyTorch installed in env311 on the login node: torch 2.6.0+cu124, torchvision 0.21.0+cu124, from the cu124 index. Login-node package install needs administrator approval; confirm and record it.
- CUDA not yet verified. Verification runs inside a GPU job, on GPU 1 only after administrator confirmation.
- Also record the job ID of the earlier GPU check (check-gpu) from its qsub output.

Newest entries first. Record each verified step with the date, job ID, and result.

## 2026-10-17
- DsCGF-5.zip downloaded on the login node with curl (nohup, log in logs/dl-dscgf5.log). This transfer ran before administrator approval; approval is still to be confirmed.
- DsCGF-5 verified in job 27459: MD5 matches (2409027b771916e484f90dd6cedd812a), unzip -tq reports no errors, 8,351 files listed.
- Extracted WANGJIALING/object_detection img and annotation folders. Counts match the splits (720 / 240 / 240), and filenames pair one-to-one.
- Compute nodes cannot resolve zenodo.org (job 27455 failed; DNS check on rachel-n1 returned no answer). Administrator request drafted, not yet answered.
- GPU check on rachel-gpu (job ID not recorded; add it from the qsub output): 2 x NVIDIA L40 (46 GB each), driver 555.42.02, CUDA 12.5. At check time GPU 0 was busy with other users' processes (39 GB used, 100% utilization); GPU 1 was idle. CUDA_VISIBLE_DEVICES was unset inside the job.
- Python environments: env (Python 3.6.8 venv with numpy 1.19.5, pillow 8.4.0, imagehash 4.3.2) for data checks; env311 (conda, Python 3.11.17) reserved for training. PyTorch installed in env311 (see the environment entry above).

## 2026-10-17 (DsCGF-1)
- DsCGF-1.zip verified in job 27454: MD5 matches (5c2276881d59b2730e4eb7ecb982af0f), unzip -tq reports no errors, 238,415 files in the archive and on disk.
- Earlier submissions failed at startup: 27448 and 27451 (logs/ directory missing), 27453 (CRLF line endings in the script). All three fixed.

## 2026-10-16
- Project direction set: foreground-object detection and classification on DsCGF. Option A chosen (cross-site generalization).
- B.Tech report reviewed: copy-paste augmentation plus class-wise Weighted Boxes Fusion.

## Open items
- Administrator: approved storage for data and environments; whether login-node downloads are allowed; external access from compute nodes; GPU assignment and exclusive placement; package installs.
- Measure boundary leakage at the split boundaries (Guobei 8350|8351 and 11928|11929; Wangjialing 720|721 and 960|961).
- Verify CUDA in env311 inside a GPU job, after the administrator confirms GPU assignment.
- Write the split manifest used by every experiment.
