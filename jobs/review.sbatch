#!/bin/bash
#SBATCH --job-name=mozar-review
#SBATCH --partition=cpuqs
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Folder for the labeling page: every pair the judge proposed that no person has labeled yet, plus a sample of
# the pairs it rejected. Resizes two pictures per pair, so it runs as a job and not on the login node.
# Submit from the repository root.
.venv/bin/python -u collect.py review
