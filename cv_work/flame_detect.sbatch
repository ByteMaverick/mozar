#!/bin/bash
#SBATCH --job-name=mozar-flame
#SBATCH --partition=gpuqs,nsfq
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/nsf-jg/mozar/cv_work/logs/%x_%j.out

set -euo pipefail

ROOT=/data/nsf-jg/mozar

cd "$ROOT"

export MPLBACKEND=Agg
export OMP_NUM_THREADS=4

PYTHON="$ROOT/cv_work/flame_env/bin/python"

nvidia-smi

echo "===== FLAME SMOKE TEST ====="

"$PYTHON" -u cv_work/flame_detect.py --limit 2

"$PYTHON" - <<'PY'
import pandas as pd

df = pd.read_csv("cv_work/results/flame_scores.csv")

assert df["img"].nunique() >= 2
assert df["score"].between(0, 1).all()

print("FLAME SMOKE TEST PASSED")
PY

echo "===== FULL DATASET INFERENCE ====="

"$PYTHON" -u cv_work/flame_detect.py --limit 0

echo "===== FLAME JOB FINISHED ====="
