#!/bin/bash
#PBS -N embed-crops
#PBS -q gpu
#PBS -l select=1:ncpus=8:ngpus=1:mem=64gb
#PBS -l walltime=12:00:00
#PBS -j oe
# Usage: qsub -o logs/embed_crops_<site>_<tag>.out -v SITE=guobei,TAG=det1280 code/embed_crops.sh
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
env311/bin/python code/fetch_backbones.py --verify
GPU_MIN_FREE_MB=${EMBED_MIN_FREE_MB:-12000} GPU_WAIT_S=28800 source code/gpu_pick.sh
env311/bin/python code/embed_crops.py --tag "$TAG" --site "$SITE"
