# VISOR reinforcement-learning experiments

This repository contains Python implementations of four reinforcement-learning
experiments:

- water-tank underflow using PPO and DDPG;
- water-tank overflow using PPO and DDPG;
- three-car platoon control using PPO; and
- microgrid load-frequency control using PPO.

The files run as normal Python scripts. Source notebooks are intentionally
excluded from the repository.

## Setup

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run an experiment

Run a script from the repository root, for example:

```bash
python experiments/water_tank_underflow.py
python experiments/water_tank_overflow.py
python experiments/platoon_ppo.py
python experiments/microgrid_lfc_ppo.py
```

The scripts train models immediately and may take several minutes. Each
experiment writes checkpoints, logs, and figures to its own folder under
`outputs/`; generated artifacts are excluded from version control.

## Repository layout

```text
experiments/  Executable reinforcement-learning experiments
```

## Reproducibility notes

- The experiments set deterministic random seeds where supported.
- PPO and DDPG training can still vary across hardware and dependency versions.
- Reward and plant-design assumptions are documented directly in the scripts.
