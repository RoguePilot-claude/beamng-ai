#!/bin/sh
# Run the bench on the given folders, one after another. Usage: ./run_all.sh NAME=DIR ...   (control=--control)
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
PY=/home/desktop/.cache/beamng-e2e-tmp/venv/bin/python
for a in "$@"; do
  n=${a%%=*}; d=${a#*=}
  if [ "$d" = --control ]; then set_=--control; else set_=$d; fi
  nice -n 15 taskset -c 0-2 "$PY" judge.py $set_ --name "$n" --jobs "${JOBS:-2}" > "results/$n.run.log" 2>&1
  echo "$n done"
done
