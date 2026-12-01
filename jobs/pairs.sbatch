#!/bin/bash
#SBATCH --job-name=mozar-pairs
#SBATCH --partition=cpuqs
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
# Look-alike pairs and pixel comparison for every image on disk. CPU only. Submit from the repository root.
.venv/bin/python -u collect.py pairs diff
