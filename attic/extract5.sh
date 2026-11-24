#!/bin/bash
#PBS -N extract-dscgf5
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=02:00:00
#PBS -o logs/extract5.out
#PBS -j oe
cd /home/jamimamul.10894/coal_gangue_detection_classification
unzip -n DsCGF-5.zip -d .
echo "done: $(date)"
find WANGJIALING -type f | cut -d/ -f2 | sort | uniq -c
