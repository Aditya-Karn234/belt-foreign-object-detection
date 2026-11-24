#!/bin/bash
#PBS -N frame-dupes
#PBS -q workq
#PBS -l select=1:ncpus=8:mem=16gb
#PBS -l walltime=04:00:00
#PBS -j oe
#PBS -o /home/jamimamul.10894/coal_gangue_detection_classification/logs/check_frame_duplicates.out
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
echo "job ${PBS_JOBID:-none} on $(hostname)"
env/bin/python code/check_frame_duplicates.py
echo "done: $(date)"
