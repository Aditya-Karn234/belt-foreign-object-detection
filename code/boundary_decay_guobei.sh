#!/bin/bash
#PBS -N guobei-decay
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=8gb
#PBS -l walltime=01:00:00
#PBS -o logs/guobei_decay.out
#PBS -j oe
cd /home/jamimamul.10894/coal_gangue_detection_classification
env/bin/python code/boundary_decay_guobei.py
echo "done: $(date)"
