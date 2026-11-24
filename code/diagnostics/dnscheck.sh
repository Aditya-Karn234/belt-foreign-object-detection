#!/bin/bash
#PBS -N dnscheck
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=1gb
#PBS -l walltime=00:05:00
#PBS -j oe
#PBS -o /home/jamimamul.10894/coal_gangue_detection_classification/logs/dnscheck.log
getent hosts doi.org zenodo.org || echo "no DNS answer"
hostname
