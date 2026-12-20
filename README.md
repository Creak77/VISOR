<h1 align="center">VISOR</h1>

<p align="center"><strong>Simulation-Grounded Explainable Fault Prediction for Safety-Critical Industrial Systems</strong></p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#case-studies">Case studies</a> &nbsp;·&nbsp;
  <a href="#main-results">Main results</a> &nbsp;·&nbsp;
  <a href="#notebook-guide">Notebook guide</a> &nbsp;·&nbsp;
  <a href="#method-comparison">Method comparison</a> &nbsp;·&nbsp;
  <a href="#local-setup">Local setup</a>
</p>

VISOR (VIsual Simulation-Oriented fault Reachability explanation) is a framework for fault-proximity prediction and physics-grounded explanation in dynamical industrial systems.

<p align="center">
  <img src="assets/figures/graphical-abstract.png" width="100%" alt="VISOR graphical abstract: agents train in a system model, critics map fault proximity from measurements, and actors simulate possible fault trajectories on demand.">
</p>

VISOR trains a reinforcement learning agent for each fault mode. The **critic** estimates how close the system is to that fault. The **actor** simulates one way it could happen, starting from the current state.

## Quick start

Start with the [water tank](case_studies/WaterTank.ipynb), a simple environment where two agents track underflow and overflow as the tank fills and drains. Each notebook generates its own data in simulation. No dataset or pretrained model is required.

**To run your own copy in Colab:**

1. Select a case study below, then choose **Download raw file** on GitHub.
2. In Google Colab, choose **File → Upload notebook** and select the downloaded `.ipynb` file.
3. To try the environment before training, run the cells through **Environment Check: Manual Rollout**.
4. To run the complete experiment, choose **Runtime → Run all**.

For JupyterLab, see [Local setup](#local-setup).

## Case studies

| Case study | Fault scenario | RL algorithm |
| :--- | :--- | :--- |
| [Water tank](case_studies/WaterTank.ipynb) | Underflow and overflow | PPO, DDPG |
| [Microgrid](case_studies/Microgrid.ipynb) | Relay trip during a false data injection attack | PPO |
| [Vehicle platoon](case_studies/Platoon.ipynb) | Rear-end collision | PPO |

## Main results

VISOR's fault-proximity measure is derived from an RL value function and represents modeled progression toward failure under a learned fault-seeking policy.

### Water tank

The heatmaps show the normalized fault proximity over water level and net flow for the DDPG underflow and overflow agents. In each case, the estimated fault proximity increases monotonically as the system approaches the corresponding failure boundary.

<table>
  <tr>
    <th width="50%">Underflow</th>
    <th width="50%">Overflow</th>
  </tr>
  <tr>
    <td><a href="assets/figures/water-tank-underflow-heatmap.png"><img src="assets/figures/water-tank-underflow-heatmap.png" alt="Underflow proximity by water level and net flow"></a></td>
    <td><a href="assets/figures/water-tank-overflow-heatmap.png"><img src="assets/figures/water-tank-overflow-heatmap.png" alt="Overflow proximity by water level and net flow"></a></td>
  </tr>
  <tr>
    <td>Underflow proximity is highest when the water level is low and the tank is draining.</td>
    <td>Overflow proximity is highest when the water level is high and the tank is filling.</td>
  </tr>
</table>

### Microgrid

The white arrows indicate the evolution of the system state during the attack. Initially, the operating point lies near the center of the heatmap, corresponding to nominal operating conditions.

<table>
  <tr>
    <th width="100%">Fault proximity</th>
  </tr>
  <tr>
    <td align="center"><a href="assets/figures/microgrid-proximity-heatmap.png"><img src="assets/figures/microgrid-proximity-heatmap.png" width="460" alt="Attack trajectory spiraling outward across the learned fault proximity contours"></a></td>
  </tr>
  <tr>
    <td>As the attack progresses, the trajectory moves toward warmer regions of the heatmap, reflecting the increasing proximity to relay activation.</td>
  </tr>
</table>

### Vehicle platoon

In each panel, the white cross marks the instantaneous operating point of the platoon. The heatmaps show fault proximity across the two inter-vehicle spacings, with vehicle speeds fixed at their values at the indicated times.

<table>
  <tr>
    <th width="50%">Before braking · 2 s</th>
    <th width="50%">After braking begins · 10 s</th>
  </tr>
  <tr>
    <td><a href="assets/figures/platoon-heatmap-2s.png"><img src="assets/figures/platoon-heatmap-2s.png" alt="Collision proximity at 2 seconds with both spacings near 50 metres"></a></td>
    <td><a href="assets/figures/platoon-heatmap-10s.png"><img src="assets/figures/platoon-heatmap-10s.png" alt="Collision proximity at 10 seconds as the rear vehicle closes on the middle vehicle"></a></td>
  </tr>
  <tr>
    <td>During the initial acceleration phase, fault proximity increases despite the growing inter-vehicle spacing.</td>
    <td>From 10 s onward, the operating point moves into the region of highest fault proximity and remains there until impact.</td>
  </tr>
</table>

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

From the repository root, create a Python 3.11 environment, install the dependencies listed in [`requirements.txt`](requirements.txt) and start JupyterLab:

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
