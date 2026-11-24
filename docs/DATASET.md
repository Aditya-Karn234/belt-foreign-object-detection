# Dataset facts (DsCGF)

Source: Zenodo records 13268358 (DsCGF-1), 13255355 (DsCGF-2, -4, -5), 13270674 (DsCGF-3).

## Files and checksums (MD5 from Zenodo)
| File | Size | Contents | Status |
|---|---|---|---|
| DsCGF-1.zip | 46.0 GB (Zenodo) | Guobei: image classification and object detection | Downloaded, verified |
| DsCGF-5.zip | 1.9 GB | Wangjialing: classification, detection, instance segmentation | Downloaded, verified |
| DsCGF-2.zip | 16.5 GB | Guobei: instance segmentation (part 1) | Not downloaded |
| DsCGF-3.zip | 43.9 GB | Guobei: instance segmentation (part 2) | Not downloaded |
| DsCGF-4.zip | 20.3 GB | Erlintu | Not downloaded (out of scope for now) |

Checksums: DsCGF-1 5c2276881d59b2730e4eb7ecb982af0f; DsCGF-5 2409027b771916e484f90dd6cedd812a; DsCGF-2 aeaeaf61a25e89f2c4c0381ffb479db5; DsCGF-3 1c910308cb0294ab722a5937a3eedcfc; DsCGF-4 a08718b563ff2ec29abf49862800be7a.

## Guobei (DsCGF-1), object_detection/productive_state
- Splits (VOC XML in annotation/, images in img/; test also has ground_truth/*.txt):
  - train: 8,350 files, frames 0000001-0008350
  - val: 3,578 files, frames 0008351-0011928
  - test: 900 files, frames 0011929-0012828
- Test class counts (XML): coal 1,523; gangue 1,381; foreign_object 106. No unknown objects in test.
- ground_truth/*.txt is "class xmin ymin xmax ymax" with absolute pixels. It matches the XML for all 900 test images.
- Image size 4096 x 2168. XML <path> fields point to the authors' Windows machine; ignore them.
- Also present, not used in the main study: non_productive_state/ (train, val, test).

## Wangjialing (DsCGF-5), object_detection
- Splits (images in img/, VOC XML in annotation/):
  - train: 720 files, frames 0000001-0000720
  - val: 240 files, frames 0000721-0000960
  - test: 240 files, frames 0000961-0001200
- Object counts per split (XML):

| Split | coal | gangue | foreign_object | unknown |
|---|---|---|---|---|
| train | 1,087 | 1,187 | 698 | 280 |
| val | 98 | 173 | 289 | 12 |
| test | 169 | 338 | 160 | 17 |
| total | 1,354 | 1,698 | 1,147 | 309 |

Totals match the counts in the STRATUM-Seg paper (2026).
- Also present: instance_segmentation/ (JPEGImages with 1,200 images, COCOformat JSON) and image_classification/ (train, val, test).

## 2026-10-17: DsCGF-5 file counts corrected
- File counts from the zip, directory entries excluded: image_classification 4,508; instance_segmentation 1,203; object_detection 2,640. Total 8,351.
- The 8,382 figure from unzip -l includes directory entries.
- Wangjialing object_detection images: train 720, val 240, test 240 (1,200 frames, no duplicates). The 1,205 reading came from counting ls header lines.
- XML annotation count for Wangjialing object_detection still to be confirmed.

## 2026-10-17: Wangjialing XML count confirmed
- Wangjialing object_detection: 1,200 XML annotation files, matching the 1,200 images (train 720, val 240, test 240).

## 2026-10-17: Box counts per split, after the manifest buffer
- Source: code/count_kept_boxes.py, using rows marked kept in results/split_manifest.csv.
- Guobei (productive state): train 8,350 frames, coal 14,140, gangue 256,526, foreign_object 465; val 3,578 frames, coal 3,962, gangue 127,781, foreign_object 319; test 900 frames, coal 1,523, gangue 1,381, foreign_object 106.
- Wangjialing: train 640 frames, coal 1,064, gangue 1,158, foreign_object 594; val 160 frames, coal 88, gangue 136, foreign_object 199; test 240 frames, coal 169, gangue 338, foreign_object 160.
- Buffer effect on Wangjialing: 194 foreign_object boxes removed (104 train, 90 val), about 17% of Wangjialing foreign objects.
- The unknown class is ignored (see DECISIONS.md, 2026-10-17).

## 2026-11-24: image_classification crop counts (productive state)
- Counts from directory listings (files per class folder).

| Site / split | coal | gangue | foreign_object | unknown |
|---|---|---|---|---|
| Guobei train | 2,927 | 57,799 | 1,890 | 2,201 |
| Guobei val | 975 | 19,266 | 630 | 734 |
| Guobei test | 975 | 19,266 | 630 | 734 |
| Wangjialing train | 1,087 | 1,187 | 698 | 280 |
| Wangjialing val | 98 | 173 | 289 | 12 |
| Wangjialing test | 169 | 338 | 160 | 17 |

- Wangjialing crop counts equal the object_detection box counts per split, so the crops appear to be the detection boxes. Crop filenames are numbered per class (e.g. WANGJIALING_imgcls_C_0000001.jpg), not by frame, so the 720|721 buffer in split_manifest.csv cannot be applied to them directly.
- Guobei crops do not match the object_detection splits (e.g. detection train has 256,526 gangue boxes; test has 106 foreign_object boxes vs 630 crops).
- Guobei val and test have identical counts in every class. Possible duplication; a content check (checksums, PBS job) is pending.

## 2026-11-24: Released image_classification crops contain duplicates (job 30306)
- Guobei: no content shared across splits, but repeated files within splits (train 6,189 extra copies; test 3,333). Distinct test contents per class: coal 902, foreign_object 630, gangue 16,116, unknown 624 (file counts 975, 630, 19,266, 734).
- Wangjialing: 12 byte-identical contents shared by train and test, 1 by train and val, 6 repeats within train.
- Not used for main results (DECISIONS.md, 2026-11-24). Worth stating in the paper as a caution about the released classification split.

## 2026-11-24: Duplicate frames in the released object_detection splits (job 30309)
- Guobei productive state: 1,704 byte-identical frame groups (37 across splits); repeated sequences within train (e.g. 1 = 470 = 1877). Train x val: 6,652 pairs at phash distance 0. Test: nearest train or val frame at distance 6 or more.
- Wangjialing: 15 byte-identical groups across splits (train 224-235 = 12 test frames; train 28 and 30 = test 992 and 1023; train 222 and 223 = val 950 and 958).
- Full tables pending (job 30312). The verified counts above (frames and boxes per split) count duplicates as separate frames.

## 2026-11-24: Horizontal position of labelled objects (from results/crop_index.csv)
- Box centre x as a fraction of image width, all kept frames (duplicates across splits still included).
- Guobei foreign_object (890 boxes): no centre below 0.1 or above 0.9. Centres span 0.1-0.9. One box reaches the left edge (xmin = 0), and the largest xmax is 0.859. Guobei coal and gangue: 74 and 530 centres in the outer tenths.
- Wangjialing foreign_object (953 boxes): 2 centres below 0.1 and 5 above 0.9 (0.7%). Coal 53, gangue 14 in the outer tenths.
- Consequence for the belt-region mask (DECISIONS.md, 2026-11-24): a fixed 10% band would remove 7 labelled Wangjialing foreign objects. The mask must come from measured belt-edge positions per site, and must be checked again against these boxes before use.

## 2026-11-24: Duplicate and label-conflict summary (jobs 30309, 30312)
- Guobei: 1,583 of 3,578 val frames are copies of train frames (phash 2 or less; 1,581 also share exact boxes). Val also has 1,343 extra exact copies of its own frames. Test is clean: no copies of train or val, and no internal copies. Train repeats internally (1,218 extra exact copies; cycles such as 1 = 470 = 1877 and 4264 = 5074 = 5884 = 6694).
- Wangjialing: 12 test frames are byte-identical to train frames; 17 kept cross-split pairs at phash distance 0. Train has 5 internal exact copies.
- Label noise evidence: of 17 identical-image pairs in Wangjialing, 3 carry different labels (two coal vs gangue conflicts, one missing foreign_object box). Useful for the paper as a lower bound on coal/gangue annotation noise.

## 2026-11-24: Guobei train repeats and misaligned labels
- Guobei train is built from repeats: every train frame is one of 5-7 identical frames (e.g. period 469: 1 = 470 = ... = 2815). Train holds about 1,280 distinct scenes plus a 980-frame block (3284-4263) made of a 140-frame sequence repeated 7 times.
- In that block, train frames 3705-3982 (278 frames) carry labels shifted from neighbouring frames: the XML boxes belong to a different image (job 30317; visual checks on 3706 and 3844).
- Distinct-content counts for the paper: Guobei train about 1,280 + 140 scenes, not 8,350 frames.

## 2026-11-24: Final usable splits (manifest sha256 de1b093c...c135)
| Site | Split | Kept frames | primary_eval | coal | gangue | foreign_object |
|---|---|---|---|---|---|---|
| Guobei | train | 8,072 (about 1,420 distinct scenes) | - | see count_kept_boxes.py | | 465 |
| Guobei | val | 285 | - | | | 34 |
| Guobei | test | 900 | 898 | 1,523 | 1,381 | 106 |
| Wangjialing | train | 625 | - | | | 577 |
| Wangjialing | val | 152 | - | | | 192 |
| Wangjialing | test | 240 | 235 | 169 | 338 | 160 |
- Dropped: Wangjialing buffer 160; duplicates 3,316 (Guobei val 3,293; Wangjialing train 15, val 8); misaligned 278 (Guobei train).
- Thresholds and model selection use grouped cross-validation over train + val with results/copy_groups.csv (DECISIONS.md, 2026-11-24).
- Box counts for the cells left blank above (code/count_kept_boxes.py, same manifest): Guobei train coal 13,505, gangue 246,089; Guobei val coal 312, gangue 12,590; Wangjialing train coal 1,054, gangue 1,137; Wangjialing val coal 87, gangue 133. Guobei train counts include its within-train repeats (5-7 copies per scene).

## Licence (checked 2026-11-24 on the Zenodo record pages)
- DsCGF-1 (record 13268358, DOI 10.5281/zenodo.13268358) and DsCGF-2/-4/-5 (record 13255355, DOI 10.5281/zenodo.13255355): Creative Commons Attribution 4.0 International (CC BY 4.0). Authors: Lv, Ziqi; Wang, Weidong; Xu, Zhiqiang (2024). Only condition stated: appropriate credit. Frames may be shown in the report and paper with a citation of both DOIs and the licence.
