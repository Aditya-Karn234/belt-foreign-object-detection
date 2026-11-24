#!/bin/bash
#PBS -N cls-dupes
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=02:00:00
#PBS -j oe
#PBS -o /home/jamimamul.10894/coal_gangue_detection_classification/logs/check_cls_duplicates.out
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
echo "job ${PBS_JOBID:-none} on $(hostname)"
env/bin/python code/check_cls_duplicates.py
echo "done: $(date)"
