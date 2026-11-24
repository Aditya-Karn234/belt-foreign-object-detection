#!/bin/bash
#PBS -N cuda-check
#PBS -q gpu
#PBS -l select=1:ncpus=4:mem=16gb:ngpus=1
#PBS -l walltime=00:20:00
#PBS -o logs/cuda_check.out
#PBS -j oe
cd /home/jamimamul.10894/coal_gangue_detection_classification
nvidia-smi
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
env311/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('available', torch.cuda.is_available(), 'count', torch.cuda.device_count()); print('device', torch.cuda.get_device_name(0))"
echo "done: $(date)"
