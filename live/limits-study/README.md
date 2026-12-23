Speed/distance limit study for calibrate.py (Lin Swarm 4, 2026-12-23). Simulated car only.
study.py makes the recordings and fits them (81 cases), agg.py tabulates out/*.res, base.py gives the unfitted-model scale.
study.py expects ../beamng-calibrate and ../beamng-bridge next to its folder (run from a copy), and Python from
/home/desktop/.cache/beamng-e2e-tmp/venv.  Result: cap 80 km/h, 300 m per run, with the run script's targets lowered to the cap.
