#!/bin/bash
#SBATCH --job-name=mozar-detect
#SBATCH --partition=nsfq
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Image-only detector scores (TruFor) for every image in the dataset table. Finished images are skipped on a rerun.
# Submit from the repository root.
.venv/bin/python -u detect.py
