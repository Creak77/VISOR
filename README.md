# VISOR reinforcement-learning experiments

This repository contains reproducible Python and Jupyter implementations of
four reinforcement-learning experiments:

- water-tank underflow using PPO and DDPG;
- water-tank overflow using PPO and DDPG;
- three-car platoon control using PPO; and
- microgrid load-frequency control using PPO.

The code was converted from research notebooks into Python files using `# %%`
cell markers. The files run as normal scripts and can also be opened as
interactive cells in editors that support the percent format. Source notebooks
are intentionally excluded from the repository.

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
python experiments/platoon_rl_ppo_ddpg.py
python experiments/microgrid_lfc_ppo.py
```

These scripts preserve the notebooks' top-to-bottom workflow. They train models
immediately and may take several minutes. Model checkpoints, training logs, and
generated figures are excluded from version control by default.

## Repository layout

```text
experiments/  Executable Python versions of the notebooks
tools/        Notebook cleaning and conversion utilities
```

## Convert a local notebook

The source notebooks are kept outside Git. To clean and convert one locally:

```bash
python tools/clean_notebooks.py notebooks/water_tank_underflow.ipynb
python tools/convert_notebooks.py \
  notebooks/water_tank_underflow.ipynb \
  experiments/water_tank_underflow.py
```

The automated repository check verifies that all published Python files compile.

## Reproducibility notes

- The experiments set random seeds where the original notebooks did so.
- PPO and DDPG training can still vary across hardware and dependency versions.
- Several reward and plant-design assumptions are documented directly in the
  platoon and microgrid notebooks and generated scripts.
