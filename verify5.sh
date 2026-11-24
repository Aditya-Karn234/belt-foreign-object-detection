#!/bin/bash
#PBS -N verify-dscgf5
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=2gb
#PBS -l walltime=01:00:00
#PBS -j oe
#PBS -o /home/jamimamul.10894/coal_gangue_detection_classification/logs/verify-dscgf5.log

cd /home/jamimamul.10894/coal_gangue_detection_classification || exit 1
echo "Start: $(date)"
echo "Expected: 2409027b771916e484f90dd6cedd812a"
md5sum DsCGF-5.zip
unzip -tq DsCGF-5.zip
echo "Files in archive: $(unzip -Z1 DsCGF-5.zip | grep -vc '/$')"
unzip -Z1 DsCGF-5.zip | head -40
echo "End: $(date)"
