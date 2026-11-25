#!/bin/bash
#PBS -N audit-cr
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=16gb
#PBS -l walltime=00:30:00
#PBS -j oe
# Foreign-object audit on validation folds (docs/DECISIONS.md 2026-11-24). CPU only.
# Usage: qsub -o logs/audit_credit.out code/audit_credit.sh
set -euo pipefail
cd /home/jamimamul.10894/coal_gangue_detection_classification
source code/pbs_common.sh
env311/bin/python code/audit_credit.py
