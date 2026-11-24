#!/bin/bash
#PBS -N make-crops
#PBS -q workq
#PBS -l select=1:ncpus=16:mem=32gb
#PBS -l walltime=06:00:00
#PBS -j oe
#PBS -o /home/jamimamul.10894/coal_gangue_detection_classification/logs/make_crops.out
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
echo "job ${PBS_JOBID:-none} on $(hostname)"
env311/bin/python code/make_crops.py --workers 16
echo "done: $(date)"
