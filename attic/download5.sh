#!/bin/bash
#PBS -N dl-dscgf5
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=2gb
#PBS -l walltime=04:00:00
#PBS -j oe
#PBS -o /home/jamimamul.10894/coal_gangue_detection_classification/logs/dl-dscgf5.log

cd /home/jamimamul.10894/coal_gangue_detection_classification || exit 1
command -v curl || { echo "ERROR: curl not found on this node"; exit 1; }

curl -fL -C - -o DsCGF-5.zip "https://zenodo.org/records/13255355/files/DsCGF-5.zip?download=1" || {
    echo "ERROR: download failed"; exit 1; }

md5sum DsCGF-5.zip