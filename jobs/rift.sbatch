#!/bin/bash
#SBATCH --job-name=mozar-rift
#SBATCH --partition=cpuqs
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Post features in the style of RIFT (BERT title embedding, CLIP image embedding and the rest) for the posts in the
# dataset table. A CPU node is enough for a table of this size (a GPU is used if the job has one). The two models
# are read from models/. Submit from the repository root.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -u graph.py rift
