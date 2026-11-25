#!/bin/bash
#PBS -N classify
#PBS -q workq
#PBS -l select=1:ncpus=16:mem=64gb
#PBS -l walltime=24:00:00
#PBS -j oe
# Usage: qsub -o logs/classify_<site>_<backbone>_<tag>.out -v SITE=guobei,TAG=det1280,BACKBONE=resnet50.a1_in1k,EXTRA= code/classify.sh
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
export OMP_NUM_THREADS=1
env311/bin/python code/classify.py fit --tag "$TAG" --site "$SITE" --backbone "$BACKBONE" ${EXTRA:-}
env311/bin/python code/classify.py report --tag "$TAG" --site "$SITE" --backbone "$BACKBONE" ${EXTRA:-}
