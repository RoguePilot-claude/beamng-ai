# beamng-ai

A self-driving AI for BeamNG.drive, trained in its own lightweight car simulator.

BeamNG's softbody physics is too heavy to train in directly, so the AI learns in a
fast vectorised simulator first (about 18,000 steps per second on a laptop CPU, or
hundreds of times faster than one car in real time). The plan is then to move it
into BeamNG through [BeamNGpy](https://documentation.beamng.com/api/beamngpy/master/readme.html).

**Status: early work in progress. It does not drive in BeamNG yet.**

- [x] Four-wheel car model with weight transfer
- [x] Random tracks, PPO training, viewer and benchmark
- [ ] Reliable driving that stays on the road
- [ ] BeamNGpy connection and road export
- [ ] Matching the simulator to a real BeamNG car
- [ ] Driving, then fine-tuning, in BeamNG

## Setup

Developed on Windows with Python 3.12.

```
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt
```

## Use

Trained models are not included, so train one first or watch the baseline.

```
.venv\Scripts\python viewer.py --baseline             # watch the non-ML driver
.venv\Scripts\python train.py --steps 20e6 --name run1
.venv\Scripts\python viewer.py --compare              # AI (cyan) vs baseline (orange)
.venv\Scripts\python evaluate.py --model models/run1/final.zip
```

`--car fit.json` makes training, evaluation and the viewer use a car fitted to real
driving data instead of the built-in one. Broken files are refused; a file marked POOR FIT
needs `--allow-poor-fit`. Training saves `training.json` (all options, car, steering range)
next to the model, and you are warned if a model runs on a different car.

A car file may also have a `drivetrain` section: engine, turbo, converter, gears and shift points,
listed at the top of `drivetrain.py`. Without it the car has a simple power limit and no gears.
`steer_curve` and `steer_flex` describe steering that is not proportional; both are off by default.

Run the tests with `.venv\Scripts\python -m pytest tests` (needs `pip install pytest`).

Only load model files you trust: Stable-Baselines3 models can run code when loaded.

## Files

| File | What it does |
|---|---|
| `vehicle.py` | Car physics: tyres, weight transfer, brakes, steering |
| `drivetrain.py` | Optional engine, turbo, torque converter and automatic gearbox |
| `track.py` | Random tracks, and loading and saving tracks as JSON |
| `env.py` | Training environment: what the AI sees, its rewards, and crashes |
| `train.py` | PPO training with checkpoints and resume |
| `car.py` | Loading and checking fitted cars, and the record saved with each model |
| `baseline.py` | Simple road-following drivers to compare against |
| `evaluate.py` | AI vs baseline on 100 unseen tracks |
| `analyze.py` | Why a model fails: groups failures by cause |
| `viewer.py` | Top-down viewer |

The AI only sees data a normal BeamNG.drive install should be able to provide
(position, speed, heading, steering and road shape), so no camera or lidar. Each
training car gets slightly different grip, mass, power and brakes, so it learns to
handle a range of cars.

## Licence

MIT. Unofficial fan project, not affiliated with or endorsed by BeamNG GmbH.
