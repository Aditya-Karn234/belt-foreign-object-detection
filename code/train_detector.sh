#!/bin/bash
#PBS -N train-det
#PBS -q gpu
#PBS -l select=1:ncpus=16:ngpus=1:mem=64gb
#PBS -l walltime=48:00:00
#PBS -j oe
# Usage: qsub -N det-<site>-f<fold> -o logs/train_detector_<site>_<fold>_<model>.out \
#             -v SITE=guobei,FOLD=0,MODEL=yolo11s,EXTRA=--val code/train_detector.sh
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
GPU_MIN_FREE_MB=${TRAIN_MIN_FREE_MB:-24000} GPU_WAIT_S=${TRAIN_WAIT_S:-28800} source code/gpu_pick.sh
env311/bin/python code/train_detector.py --site "$SITE" --fold "$FOLD" --model "${MODEL:-yolo11s}" ${EXTRA:-}
