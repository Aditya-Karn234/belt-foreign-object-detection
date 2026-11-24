#!/bin/bash
#PBS -N find-dups
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=8gb
#PBS -l walltime=01:00:00
#PBS -j oe
#PBS -o /home/jamimamul.10894/coal_gangue_detection_classification/logs/find_duplicates.out
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
env311/bin/python -c "import numpy; print('numpy', numpy.__version__)"
env311/bin/python code/find_duplicates.py
