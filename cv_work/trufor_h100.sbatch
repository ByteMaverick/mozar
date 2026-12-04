#!/bin/bash
#SBATCH --job-name=mozar-h100
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=/data/nsf-jg/mozar/cv_work/logs/%x_%j.out

set -euo pipefail

cd /data/nsf-jg/mozar

nvidia-smi

.venv/bin/python -u cv_work/trufor_maps.py --limit 0
