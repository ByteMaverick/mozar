#!/bin/bash
#SBATCH --job-name=mozar-embed
#SBATCH --partition=nsfq
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# DINOv2 vector for every image on disk, then each image's closest other images. Images embedded by an earlier
# run are skipped, so this can be resubmitted as more images arrive. Submit from the repository root.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -u collect.py embed
