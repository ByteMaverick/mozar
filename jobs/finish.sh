#!/bin/bash
# From hand labels to model results, one cluster job at a time (login node). Run from the repository root once
# hand_labels.csv is in data/labels/:
#   nohup jobs/finish.sh > logs/finish.log 2>&1 &
#   fresh posts (CPU) -> their picture types (GPU) -> dataset table (CPU) -> account histories (login node, needs the
#   internet) while detector scores (GPU) and RIFT's post features (CPU) run -> graph and features (CPU) -> notebook
# Every step skips what it has already done, so this can be rerun whenever more pairs have been labeled.
PY=${PY:-.venv/bin/python}
set -e
mkdir -p logs
wait_for() { while squeue -h -j "$1" 2>/dev/null | grep -q .; do sleep 30; done; }
run() { id=$(sbatch --parsable --export=ALL "$1"); echo "$(date "+%F %T")  $1 -> job $id"; wait_for "$id"; }
cpu() { id=$(sbatch --parsable --export=ALL -p cpuqs -c 2 --mem=24G -t 04:00:00 -J "mozar-$1" -o "logs/%x_%j.out" --wrap "$2")
        echo "$(date "+%F %T")  $1 -> job $id"; wait_for "$id"; }
cpu fresh "$PY -u collect.py fresh"
run jobs/tag.sbatch
cpu index "$PY -u collect.py index"
$PY -u graph.py histories > logs/histories.log 2>&1 &
HIST=$!
run jobs/detect.sbatch
run jobs/rift.sbatch
wait "$HIST"
cpu graph "$PY -u graph.py graph features"
run jobs/model.sbatch
echo "$(date "+%F %T")  finished: see results/"; touch logs/finish_done
