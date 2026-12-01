#!/bin/bash
#SBATCH --job-name=mozar-model
#SBATCH --partition=cpuqs
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Runs modeling.ipynb from top to bottom; the filled-in copy and the scores land in results/.
# Submit from the repository root.
.venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output-dir results --output modeling_run.ipynb modeling.ipynb
