#!/bin/bash
#PBS -N final-test
#PBS -q workq
#PBS -l select=1:ncpus=16:mem=64gb
#PBS -l walltime=12:00:00
#PBS -j oe
# One source-target pair of the single test evaluation (code/final_test.py; refuses without FINAL SELECTION in DECISIONS.md).
# Usage: qsub -o logs/final_test_<source>_on_<target>.out -v SOURCE=guobei,TARGET=wangjialing,BACKBONE=<b>,SETUP=<s> code/final_test.sh
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${NCPUS:-16} MKL_NUM_THREADS=${NCPUS:-16}
env311/bin/python code/fetch_backbones.py --verify
env311/bin/python code/final_test.py detect --source "$SOURCE" --target "$TARGET"
env311/bin/python code/final_test.py mine --source "$SOURCE" --target "$TARGET"
env311/bin/python code/embed_crops.py --cpu --tag test --site "${SOURCE}_on_${TARGET}" --models "$BACKBONE" --min-conf 0.01 --batch 64
env311/bin/python code/final_test.py score --source "$SOURCE" --target "$TARGET" --backbone "$BACKBONE" --setup "$SETUP"
