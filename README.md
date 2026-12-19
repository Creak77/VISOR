<h1 align="center">VISOR</h1>

<p align="center"><strong>Simulation-Grounded Explainable Fault Prediction for Safety-Critical Industrial Systems</strong></p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#case-studies">Case studies</a> &nbsp;·&nbsp;
  <a href="#notebook-guide">Notebook guide</a> &nbsp;·&nbsp;
  <a href="#example-results">Example results</a> &nbsp;·&nbsp;
  <a href="#method-comparison">Method comparison</a> &nbsp;·&nbsp;
  <a href="#local-setup">Local setup</a>
</p>

<p align="center">
  <img src="assets/figures/graphical-abstract.png" width="100%" alt="VISOR graphical abstract: agents train in a system model, critics map fault proximity from measurements, and actors simulate possible fault trajectories on demand.">
</p>

VISOR trains a reinforcement learning agent for each fault mode. The **critic** estimates how close the system is to that fault. The **actor** simulates one way it could happen, starting from the current state.

## Quick start

Start with the [water tank](case_studies/WaterTank.ipynb) to see how two agents track underflow and overflow as the tank fills and drains. Each notebook generates its own data in simulation. No dataset or pretrained model is required.

**To run your own copy in Colab:**

1. Select a notebook name or badge below, then choose **Download raw file** on GitHub.
2. In Google Colab, choose **File → Upload notebook** and select the downloaded `.ipynb` file.
3. Choose **Runtime → Run all**. To try the simulator before training, stop after **Environment Check: Manual Rollout**.

For JupyterLab, see [Local setup](#local-setup).

## Case studies

Each badge opens the notebook file on GitHub, not a Colab session.

| Case study | Fault scenario | RL algorithm | Notebook on GitHub |
| :--- | :--- | :--- | :---: |
| [Water tank](case_studies/WaterTank.ipynb) | Underflow and overflow | PPO, DDPG | [![Water tank notebook on GitHub](assets/figures/colab-badge.svg)](case_studies/WaterTank.ipynb "Download WaterTank.ipynb on GitHub") |
| [Microgrid](case_studies/Microgrid.ipynb) | Relay trip during a false data injection attack | PPO | [![Microgrid notebook on GitHub](assets/figures/colab-badge.svg)](case_studies/Microgrid.ipynb "Download Microgrid.ipynb on GitHub") |
| [Vehicle platoon](case_studies/Platoon.ipynb) | Rear-end collision | PPO | [![Vehicle platoon notebook on GitHub](assets/figures/colab-badge.svg)](case_studies/Platoon.ipynb "Download Platoon.ipynb on GitHub") |

## Notebook guide

Run the cells in order. Use the notebook's table of contents to find the sections below.

| Section | [Water tank](case_studies/WaterTank.ipynb) | [Microgrid](case_studies/Microgrid.ipynb) | [Vehicle platoon](case_studies/Platoon.ipynb) |
| :--- | :--- | :--- | :--- |
| Environment | Tank parameters and net flow | Generator state space | Vehicle and controller parameters |
| Manual Rollout | Constant inflow or outflow | Alternating frequency reference | Acceleration and braking |
| Training | PPO and DDPG learning curves | PPO and observation statistics | PPO learning curve |
| Policy Rollout | Net flow and water level | Frequency response and spectra | Spacings and speeds |
| Fault Proximity | Level and flow heatmaps | Frequency deviation and its rate of change | Spacing heatmaps at fixed speeds |
| Calibration | Separate two-second warnings | Thresholds and false alarms | Warning thresholds and lead times |

A higher score means the fault is closer under the learned policy. It is not a probability of failure under normal operation.

## Example results

<details>
<summary><strong>Water tank</strong> · When does each warning switch on?</summary>

The tank fills and drains without reaching either boundary. At each water level, the two actors simulate what would happen next. The bottom panel shows the warning for each fault at a two-second horizon.

<p align="center"><img src="assets/figures/water-tank-warnings.png" width="680" alt="Water level, underflow and overflow scores, and the active warning over a 16-second cycle"></p>

**In the notebook:** Follow **Water Level Curves** and **Two-Second Warning Thresholds**, then check **Active Warnings** in **Filling and Draining Cycle**.

</details>

<details>
<summary><strong>Microgrid</strong> · How does fault proximity change before a relay trip?</summary>

Read the time axis from left to right, with the trip at zero seconds. Each thin line shows one simulated attack. The dark line is the mean and the shaded band spans one standard deviation on either side.

<p align="center"><img src="assets/figures/microgrid-trajectories.png" width="680" alt="Fault proximity across attack trajectories aligned at the relay trip"></p>

**In the notebook:** Compare **Normal Operation** and **Under Attack** in **Multiple Trajectories**. See **Calibration** for warning thresholds and **Detection** for false alarm rates.

</details>

<details>
<summary><strong>Vehicle platoon</strong> · How does the warning threshold depend on the requested lead time?</summary>

For each lead time, the blue curve gives the threshold at which early and late prediction rates are equal. The orange curve shows that common error rate. In this example, asking for more warning time lowers the threshold.

<p align="center"><img src="assets/figures/platoon-thresholds.png" width="560" alt="Calibrated fault proximity threshold and equal error rate versus predicted time to failure"></p>

**In the notebook:** See **Calibrated Warnings** for a single rollout, **Vehicle Safety Indicators** for the pairwise comparisons and **Evaluation Across Seeds** for the summary.

</details>

## Method comparison

<details>
<summary>Comparison of VISOR with existing explainability methods for time-series and dynamical systems.</summary>

| Method Class | Training Data Required | Handles Data Scarcity | Temporal Dynamics | Physical Grounding | Explanation Direction | Explanation Format | Environment Model | Computation per Assessment | Validation Data |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Data-driven PHM/RUL | Run-to-failure historical data | No | Yes | No | Retrospective | N/A: Not explanation method | No | Model inference | Degradation data |
| Feature Attribution (e.g., SHAP, LIME) | Labeled fault or prediction data | No | Limited | No | Retrospective | Feature importance scores | No | Model queries | Test inputs and human judgments |
| Backpropagation-based Time-Series XAI | Labeled sequential data | No | Yes | No | Retrospective | Temporal saliency maps | No | Input gradients | Real and synthetic time series |
| Perturbation-based Time-Series XAI | Labeled sequential data | No | Yes | No | Retrospective | Subsequence importance maps | No | Repeated model evaluations | Real and synthetic time series |
| Interpretable sequence models | Labeled sequences | No | Yes | No | Retrospective | Feature and temporal importance | No | Joint prediction and attribution | Labeled time series |
| Physics-informed Learning / PINNs | Observed data with governing equations | Partially | Yes | Explicit | Primarily retrospective | Residual maps/physics violations | Partial | Model evaluation | Simulated responses |
| Adaptive Stress Testing | Simulation environment | Yes | Yes | Through simulation model | Failure discovery | Failure trajectories | Yes (training) | Trajectory search | Simulated failure scenarios |
| **VISOR (this work)** | **System model with RL simulation** | **Yes** | **Yes** | **Through system dynamics *P*** | **Predictive forward rollout** | **Risk heatmaps and simulated trajectories** | **Yes (training and deployment)** | **Critic evaluation and on-demand rollout** | **Simulated trajectories** |

</details>

## Local setup

From the repository root, create a Python 3.11 environment and start JupyterLab:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyter lab
```

Open a notebook in [case_studies/](case_studies/). With the dependencies installed, skip the first installation cell and run the remaining cells in order.

## Saved files

| Notebook | Models and logs | Figures and tables |
| :--- | :--- | :--- |
| Water tank | One folder per algorithm, fault and seed in `outputs/water_tank/` | PDFs and CSV files in `outputs/water_tank/` |
| Microgrid | `ppo_microgrid_lfc.zip`, `ppo_microgrid_lfc_vecnormalize.pkl`, `ppo_logs/` | PDFs in the working directory |
| Vehicle platoon | `ppo_platoon.zip`, `ppo_logs/` | PDFs in the working directory and tables in the notebook |

The microgrid and platoon both write to `ppo_logs/`. Use separate working directories or save the logs before switching notebooks. In Colab, download any files you want to keep before disconnecting.
