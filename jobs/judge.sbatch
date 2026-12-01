#!/bin/bash
#SBATCH --job-name=mozar-judge
#SBATCH --partition=nsfq
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --time=04:15:00
#SBATCH --output=logs/%x_%j.out
# The vision-language model on the edit candidates, on one H100. It skips pairs already answered with the current
# criteria and takes the most promising first, so it can simply be resubmitted until all are done.
# (collect.py can split the work over several GPUs with MOZAR_SHARD=i/n; our allocation is one H100.)
# The model is read from models/ (compute nodes have no internet). Submit from the repository root.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Each job stops after about four hours, so the labeling folder is refreshed between passes; the next pass continues.
MOZAR_SHARD=0/1 timeout 235m .venv/bin/python -u collect.py judge || true
