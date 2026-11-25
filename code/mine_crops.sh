#!/bin/bash
#PBS -N mine-crops
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=16gb
#PBS -l walltime=01:00:00
#PBS -j oe
# Usage: qsub -o logs/mine_crops_<site>_<tag>.out -v SITE=guobei,SUFFIX= code/mine_crops.sh   (SUFFIX=_1920 for the 1920 detectors)
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
env311/bin/python code/mine_crops.py --site "$SITE" --suffix "${SUFFIX:-}"
