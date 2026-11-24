#!/bin/bash
#PBS -N score-det
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=8gb
#PBS -l walltime=01:00:00
#PBS -j oe
# Rescore saved detections (rule A + rule B), no GPU.
# Usage: qsub -o logs/score_detector_<run>__<set>.out -v RUN=...,SET=... code/score_detector.sh
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
env311/bin/python code/eval_detector.py --run "$RUN" --set "$SET" --score-only
