#!/bin/bash
#PBS -N gpu-smoke
#PBS -q gpu
#PBS -l select=1:ncpus=4:ngpus=1:mem=16gb
#PBS -l walltime=00:20:00
#PBS -j oe
#PBS -o /home/jamimamul.10894/coal_gangue_detection_classification/logs/gpu_smoke.out
# Smoke test of code/gpu_pick.sh and the env311 + Ultralytics stack on the GPU node.
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
GPU_MON_S=10 source code/gpu_pick.sh
env311/bin/python - <<'EOF'
import time, torch
from ultralytics import YOLO
print("cuda available", torch.cuda.is_available(), "devices", torch.cuda.device_count(), torch.cuda.get_device_name(0))
x = torch.randn(8192, 8192, device="cuda"); torch.cuda.synchronize(); t = time.time()
for _ in range(20): y = x @ x
torch.cuda.synchronize(); print("matmul 20x 8192^2: %.3f s" % (time.time() - t))
m = YOLO("weights/yolo11s.pt")
img = "DsCGF-1/object_detection/productive_state/test/img"
import os; f = sorted(os.listdir(img))[0]
r = m.predict(os.path.join(img, f), imgsz=1280, device=0, verbose=False)
print("yolo11s predict ok on", f, "boxes", len(r[0].boxes), "speed ms", r[0].speed)
print("peak GPU memory MB %.0f" % (torch.cuda.max_memory_allocated() / 2**20))
EOF
