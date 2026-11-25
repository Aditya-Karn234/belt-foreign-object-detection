#!/bin/bash
#PBS -N eval-det
#PBS -q gpu
#PBS -l select=1:ncpus=8:ngpus=1:mem=32gb
#PBS -l walltime=12:00:00
#PBS -j oe
# Usage: qsub -o logs/eval_detector_<run>__<set>.out -v RUN=guobei_fold0_yolo11s,SET=fold0_val code/eval_detector.sh
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
GPU_MIN_FREE_MB=${EVAL_MIN_FREE_MB:-12000} GPU_WAIT_S=28800 source code/gpu_pick.sh
env311/bin/python code/eval_detector.py --run "$RUN" --set "$SET" --imgsz "${IMGSZ:-1280}"
