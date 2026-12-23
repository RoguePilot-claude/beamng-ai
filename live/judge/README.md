# Judge bench v2 (round 2). Fake server only.

    PY=/home/desktop/.cache/beamng-e2e-tmp/venv/bin/python
    nice -n 15 taskset -c 0-2 $PY judge.py ENTRY_DIR --jobs 2 --name S1     # results/S1.txt, .json
    $PY judge.py --base                 # the c90aa9d snapshot in base/
    $PY judge.py ENTRY_DIR --match "text" --jobs 1                          # reproduce one case
    ./run_all.sh S1=/path S2=/path      # several, one after another (JOBS=2)

333 cases, about 2 hours per entry at 2 jobs (more if many timing cases fail: each is rerun 3 times). The entry is copied to a temp folder; nothing is written into it.
connect() cap argument: tries max_speed, max_speed_kmh, speed_cap, speed_cap_kmh, cap_kmh, cap (km/h), else sets
bridge.max_speed (m/s). Override the name with BENCH_CAP_ARG.
If the connect() argument is in m/s set BENCH_CAP_UNIT=ms (default kmh). inject.py delivers signals inside finalizers (fault 21).
