#!/bin/bash
#SBATCH --job-name=mozar-tag
#SBATCH --partition=nsfq
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Picture type of the pooled fresh posts (after `python collect.py fresh`). Submit from the repository root.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -u collect.py tag
