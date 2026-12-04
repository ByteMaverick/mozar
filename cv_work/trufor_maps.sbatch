#!/bin/bash
#SBATCH --job-name=mozar-maps
#SBATCH --partition=nsfq
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/data/nsf-jg/mozar/cv_work/logs/%x_%j.out

set -euo pipefail

cd /data/nsf-jg/mozar

nvidia-smi

.venv/bin/python -u cv_work/trufor_maps.py --limit 0
