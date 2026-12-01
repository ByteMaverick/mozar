#!/bin/bash
# The pipeline one job at a time, within our allocation: one H100 and 2 CPUs, never two jobs at once (login node).
#   nohup jobs/steps.sh > logs/steps.log 2>&1 &
# 1. labeling folder from what the judge has already answered
# 2. while communities are still downloading: embed the new images about once an hour
# 3. once WAIT_FOR communities are in: embed, pairs and pixel comparison, two four-hour judge passes, labeling folder
WAIT_FOR=${WAIT_FOR:-60}
WAVE_LOG=${WAVE_LOG:-logs/collect_posts.log}   # the log jobs/collect.sh writes
run() { id=$(sbatch --parsable --export=ALL "$1") || return 1; echo "$(date "+%F %T")  $1 -> job $id"
        while squeue -h -j "$id" 2>/dev/null | grep -q .; do sleep 60; done; }
arrived() { grep -c "^[A-Za-z0-9_]*: [0-9]* posts$" "$WAVE_LOG"; }
run jobs/review.sbatch
until [ "$(arrived)" -ge "$WAIT_FOR" ]; do
  echo "$(date "+%F %T")  $(arrived) communities in; embedding what has arrived"
  run jobs/embed.sbatch
  sleep 3600
done
echo "$(date "+%F %T")  $(arrived) communities in: running the full sequence"
run jobs/embed.sbatch && run jobs/pairs.sbatch && run jobs/judge.sbatch && run jobs/judge.sbatch && run jobs/review.sbatch
echo "$(date "+%F %T")  sequence finished"; touch logs/steps_done
