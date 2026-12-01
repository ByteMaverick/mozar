#!/bin/bash
#SBATCH --job-name=mozar-tune
#SBATCH --partition=nsfq
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# GEPA search for the judge's criteria, then the test-set score. One H100, no internet needed.
# Run `python gepa_tune.py split` once before submitting. Submit from the repository root.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -u gepa_tune.py optimize
.venv/bin/python -u gepa_tune.py test
