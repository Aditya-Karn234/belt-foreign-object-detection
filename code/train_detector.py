"""Train the class-agnostic detector for one site and fold (docs/DECISIONS.md 2026-11-24, "Detector settings fixed").

    env311/bin/python code/train_detector.py --site guobei --fold 0 [--model yolo11s] [--epochs 100] [--val]
    --fold all  -> final model on all kept train + val (data_yolo/<site>/full.yaml)

Writes runs/detector/<site>_<fold>_<model>/ (Ultralytics outputs; final-epoch weights weights/last.pt are the
model used downstream, per the decision) plus:
  epoch_log.csv   epoch, train_s, val_s, epoch_s, cumulative_s, peak GPU memory allocated/reserved (MB), losses
  summary.json    hardware, software versions, settings, total time, peak memory
Must run inside a PBS GPU job after code/pbs_common.sh and code/gpu_pick.sh (CUDA_VISIBLE_DEVICES set).
"""
import argparse
import csv
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["guobei", "wangjialing"])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--model", default="yolo11s")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val", action="store_true", help="validate every epoch (learning curve only)")
    a = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        sys.exit("CUDA_VISIBLE_DEVICES not set: source code/gpu_pick.sh first")
    os.environ.setdefault("YOLO_OFFLINE", "1")

    import torch
    import ultralytics
    from ultralytics import YOLO

    data = BASE / "data_yolo" / a.site / ("full.yaml" if a.fold == "all" else "fold%s.yaml" % int(a.fold))
    name = "%s_fold%s_%s" % (a.site, a.fold, a.model) + ("" if a.imgsz == 1280 else "_%d" % a.imgsz)
    run_dir = BASE / "runs/detector" / name
    if run_dir.exists():
        sys.exit("run directory exists, refusing to overwrite: %s" % run_dir)
    workers = max(1, int(os.environ.get("NCPUS", "8")) - 2)
    settings = dict(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=workers, seed=a.seed,
                    deterministic=True, single_cls=True, flipud=0.5, fliplr=0.5, cache=False, device=0, amp=True,
                    patience=10 ** 6, val=a.val, plots=True, project=str(BASE / "runs/detector"), name=name,
                    exist_ok=False, pretrained=True, verbose=True)

    log, t = [], {}
    cum0 = time.time()

    def on_train_epoch_start(tr):
        torch.cuda.reset_peak_memory_stats()
        t["start"] = time.time()

    def on_train_epoch_end(tr):
        torch.cuda.synchronize()
        t["train_end"] = time.time()

    def on_fit_epoch_end(tr):
        now = time.time()
        if tr.epoch + 1 > a.epochs:   # Ultralytics final_eval of best.pt re-fires this; not a training epoch
            return
        tl = tr.tloss
        if isinstance(tl, dict):
            loss = ";".join("%s=%.4f" % (k, float(v)) for k, v in tl.items())
        else:
            loss = ";".join("%.4f" % x for x in (tl.tolist() if hasattr(tl, "tolist") else [float(tl)]))
        row = dict(epoch=tr.epoch + 1, train_s=round(t["train_end"] - t["start"], 2),
                   val_s=round(now - t["train_end"], 2), epoch_s=round(now - t["start"], 2),
                   cumulative_s=round(now - cum0, 1),
                   peak_alloc_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20),
                   peak_reserved_mb=round(torch.cuda.max_memory_reserved() / 2 ** 20),
                   loss=loss)
        log.append(row)
        print("EPOCH_LOG", json.dumps(row), flush=True)

    model = YOLO(str(BASE / "weights" / (a.model + ".pt")))
    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    t0 = time.time()
    model.train(**settings)
    total = time.time() - t0

    run_dir = Path(model.trainer.save_dir)
    with open(run_dir / "epoch_log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version", "--format=csv,noheader",
                          "-i", os.environ["CUDA_VISIBLE_DEVICES"]], capture_output=True, text=True).stdout.strip()
    summary = dict(
        run=name, site=a.site, fold=a.fold, model=a.model, pbs_job=os.environ.get("PBS_JOBID"), host=socket.gethostname(),
        gpu=gpu, cpu=platform.processor() or subprocess.run("lscpu | sed -n 's/^Model name: *//p'", shell=True,
                                                             capture_output=True, text=True).stdout.strip(),
        ncpus=os.environ.get("NCPUS"), dataloader_workers=workers,
        versions=dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                      cudnn=torch.backends.cudnn.version(), ultralytics=ultralytics.__version__),
        settings=settings, epochs_logged=len(log), total_train_call_s=round(total, 1),
        sum_train_s=round(sum(r["train_s"] for r in log), 1), sum_val_s=round(sum(r["val_s"] for r in log), 1),
        peak_alloc_mb=max(r["peak_alloc_mb"] for r in log), peak_reserved_mb=max(r["peak_reserved_mb"] for r in log),
        weights_used=str(run_dir / "weights/last.pt"))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
