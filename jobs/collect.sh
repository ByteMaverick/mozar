#!/bin/bash
# Posts and images for every community in collect.py (login node; needs the internet). Run from the repository root:
#   nohup jobs/collect.sh &
# Posts are fetched six communities at a time; images for the posts fetched so far download alongside.
# Image downloads stop if the disk that holds data/images falls below MIN_FREE_GB.
MIN_FREE_GB=${MIN_FREE_GB:-1000}
PY=${PY:-.venv/bin/python}
mkdir -p logs
(
  $PY -c "import collect; n = collect.SUBREDDITS; print('\n'.join(','.join(n[i:i + 6]) for i in range(0, len(n), 6)))" |
  while read -r chunk; do
    echo "== $chunk  $(date)"
    MOZAR_SUBREDDITS="$chunk" $PY -u collect.py posts
  done
) >> logs/collect_posts.log 2>&1 &
POSTS=$!
images() {
  free=$(df --output=avail -BG data/images/ | tail -1 | tr -dc 0-9)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then
    echo "stopped: only ${free} GB free  $(date)" >> logs/collect_images.log
    return 1
  fi
  $PY -u collect.py images >> logs/collect_images.log 2>&1
}
while kill -0 "$POSTS" 2>/dev/null; do images || exit 1; sleep 120; done
images && touch logs/collect_done
