#!/bin/bash
#PBS -N check-gpu
#PBS -q gpu
#PBS -l select=1:ncpus=1:ngpus=1:mem=4gb
#PBS -l walltime=00:10:00
#PBS -j oe
#PBS -o /home/jamimamul.10894/coal_gangue_detection_classification/logs/check-gpu.log

echo "Host: $(hostname)  Start: $(date)"
echo "Assigned GPUs: ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi
echo "End: $(date)"
