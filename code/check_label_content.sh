#!/bin/bash
#PBS -N label-content
#PBS -q workq
#PBS -l select=1:ncpus=16:mem=32gb
#PBS -l walltime=03:00:00
#PBS -j oe
#PBS -o /home/jamimamul.10894/coal_gangue_detection_classification/logs/check_label_content.out
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
env311/bin/python code/check_label_content.py
