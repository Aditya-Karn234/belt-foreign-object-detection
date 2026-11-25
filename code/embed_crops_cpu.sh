#!/bin/bash
#PBS -N embed-cpu
#PBS -q workq
#PBS -l select=1:ncpus=40:mem=80gb
#PBS -l walltime=12:00:00
#PBS -j oe
# Frozen embeddings on CPU: NSH processes with 4 threads each, then merged.
# Usage: qsub -o logs/embed_cpu_<site>_<model>.out -v SITE=guobei,TAG=det1280,MODEL=vit_small_patch14_dinov2.lvd142m code/embed_crops_cpu.sh
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
env311/bin/python code/fetch_backbones.py --verify
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
NSH=$(( ${NCPUS:-40} / 4 ))
pids=()
for i in $(seq 0 $((NSH-1))); do
    env311/bin/python code/embed_crops.py --cpu --tag "$TAG" --site "$SITE" --models "$MODEL" --min-conf 0.01 --batch 64 --shard $i/$NSH > logs/embed_cpu_${SITE}_${MODEL}_$i.log 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
env311/bin/python code/embed_crops.py --tag "$TAG" --site "$SITE" --models "$MODEL" --min-conf 0.01 --merge $NSH
