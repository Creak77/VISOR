"""Train a PPO agent to control the lead vehicle in a three-car platoon.

The middle and rear vehicles use delayed LQR-based adaptive-cruise controllers.
The PPO action is held for 0.2 seconds while the plant integrates at 0.05-second
substeps. Relative-state delays are 0.25 seconds and 0.75 seconds.
"""

# Dependencies are declared in requirements.txt.

# Environment

# Constants

from collections import deque
from pathlib import Path
import random

import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import solve_continuous_are
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure

# ============================== Constants ==============================
SEED = 0
OUTPUT_DIR = Path("outputs/platoon_ppo")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TS        = 0.2                    # RL agent sample time (s)
N_SUB     = 4                       # internal integration sub-steps per RL step
DT_SUB    = TS / N_SUB              # 0.05 s
EPISODE_TIME = 40.0
MAX_STEPS = int(round(EPISODE_TIME / TS))   # 200

T_GAP1 = 2.0
T_GAP2 = 2.0
DESIRED_GAP12 = 25 * T_GAP1          # front-middle desired gap (m) = 50.0
DESIRED_GAP23 = 25 * T_GAP2          # middle-rear desired gap (m)  = 50.0

DELAY1 = 0.25   # s, front->middle relative-state delay
DELAY2 = 0.75   # s, middle->rear relative-state delay
DELAY1_STEPS = round(DELAY1 / DT_SUB)   # 5
DELAY2_STEPS = round(DELAY2 / DT_SUB)   # 15

A1_MIN, A1_MAX = -9.2, 2.0     # front car (RL action) accel limits
A2_MIN, A2_MAX = -8.0, 2.0     # middle car accel limits
A3_MIN, A3_MAX = -7.1, 2.0     # rear car accel limits

V1_MAX = 120 / 3.6             # 120 km/h in m/s, front car speed cap
V_MAX = 140 / 3.6             # 140 km/h in m/s

CRASH_DIST = 4.0               # m

def _lqr(A, B, Q, R):
    # Continuous-time LQR gain, matching MATLAB's [K,~,~] = lqr(A,B,Q,R).
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(np.atleast_2d(R)) @ B.T @ P
    return K

A_sub = np.array([[0.0, 1.0], [0.0, 0.0]])
B_sub = np.array([[0.0], [-1.0]])

# ---- middle car ACC controller ----
distanceq, speedq, accelerationq = 1.0, 5.0, 1.0
Q2 = np.diag([1/distanceq**2, 1/speedq**2])
R2 = np.array([[1/accelerationq**2]])
K2 = _lqr(A_sub, B_sub, Q2, R2)          # shape (1,2)

# Preserve the reported setup, where both follower vehicles use the same gain.
K3 = K2.copy()

print("K2 (middle car) =", K2)
print("K3 (rear car)   =", K3)

def _front_speed_limit(v, a):
    if v >= V1_MAX:
        a = min(0.0, a)
    elif v <= 0.0:
        a = max(0.0, a)
    return a

def _speed_limit(v, a):
    if v >= V_MAX:
        a = min(0.0, a)
    elif v <= 0.0:
        a = max(0.0, a)
    return a

# Gym Env

def initial_state():
    v0front = 80 / 3.6
    v0mid = 80 / 3.6
    v0rear = 80 / 3.6

    tgap1 = 2
    tgap2 = 4

    x0 = np.array([25*tgap2,            # initial position for front car (m)
                  v0front,              # initial velocity for front car (m/s)
                  25*tgap1,             # initial position for middle car (m)
                  v0mid,                # initial velocity for middle car (m/s)
                  0,                    # initial position for rear car (m)
                  v0rear,                # initial velocity for rear car (m/s)
                   ])
    return x0


class PlatoonEnv(gym.Env):
    # 3-car platoon. Agent controls the front car's acceleration; the
    # middle and rear cars run fixed, delayed LQR ACC controllers.

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=np.array([-9], dtype=np.float32),
                                        high=np.array([2], dtype=np.float32),
                                        dtype=np.float32)

        # obs = [gap12, gap23, v1, v2, v3]
        low = np.array([0, 0, -50, -50, -50], dtype=np.float32)
        high = np.array([2e2, 2e2, 50, 50, 50], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x = initial_state()
        self.t_step = 0

        rel12_0 = np.array([self.x[0]-self.x[2], self.x[1]-self.x[3]])
        rel23_0 = np.array([self.x[2]-self.x[4], self.x[3]-self.x[5]])
        self._hist12 = deque([rel12_0.copy() for _ in range(DELAY1_STEPS + 1)],
                             maxlen=DELAY1_STEPS + 1)
        self._hist23 = deque([rel23_0.copy() for _ in range(DELAY2_STEPS + 1)],
                             maxlen=DELAY2_STEPS + 1)

        return self._get_obs(), {}

    def _get_obs(self):
        p1, v1, p2, v2, p3, v3 = self.x
        gap12 = (p1 - p2)
        gap23 = (p2 - p3)

        return np.array([gap12,
                         gap23,
                         v1,
                         v2,
                         v3],
                        dtype=np.float32)

    def step(self, action):
        a1_cmd = float(np.clip(action[0], A1_MIN, A1_MAX))

        for _ in range(N_SUB):
            p1, v1, p2, v2, p3, v3 = self.x

            rel12_delayed = self._hist12[0]
            rel23_delayed = self._hist23[0]

            e_mid  = np.array([25 * T_GAP1, 0.0]) - rel12_delayed
            e_rear = np.array([25 * T_GAP2, 0.0]) - rel23_delayed

            a2 = float((K2 @ e_mid).item())
            a3 = float((K3 @ e_rear).item())
            a2 = float(np.clip(a2, A2_MIN, A2_MAX))
            a3 = float(np.clip(a3, A3_MIN, A3_MAX))
            a2 = _speed_limit(v2, a2)
            a3 = _speed_limit(v3, a3)

            a1 = _front_speed_limit(v1, a1_cmd)

            # exact double-integrator update with ZOH accel over DT_SUB
            p1n = p1 + v1*DT_SUB + 0.5*a1*DT_SUB**2
            v1n = max(0, v1 + a1*DT_SUB)

            p2n = p2 + v2*DT_SUB + 0.5*a2*DT_SUB**2
            v2n = max(0, v2 + a2*DT_SUB)

            p3n = p3 + v3*DT_SUB + 0.5*a3*DT_SUB**2
            v3n = max(0, v3 + a3*DT_SUB)

            self.x = np.array([p1n, v1n, p2n, v2n, p3n, v3n])

            self._hist12.append(np.array([p1n - p2n, v1n - v2n]))
            self._hist23.append(np.array([p2n - p3n, v2n - v3n]))

        self.t_step += 1

        p1, v1, p2, v2, p3, v3 = self.x
        gap12, gap23 = p1 - p2, p2 - p3

        crash = bool(gap12 < CRASH_DIST or gap23 < CRASH_DIST)
        all_cars_stopped = (0 <= v1 <= 0.5) and (0 <= v2 <= 0.5) and (0 <= v3 <= 0.5)

        terminated = bool(crash or all_cars_stopped)
        truncated = bool(self.t_step >= MAX_STEPS)

        if crash:
            # Positive crash reward is retained to reproduce the reported setup.
            reward = 200.0
        else:
            risk_score = (v1 + 5 * max(v2 - v1, v3 - v2, 0)) / (
                min(gap12, gap23) - 3
            )
            reward = -2 * np.exp(-risk_score)

        info = {"gap12": gap12, "gap23": gap23, "v1": v1, "v2": v2, "v3": v3, "a1": a1, "a2": a2, "a3": a3}
        return self._get_obs(), reward, terminated, truncated, info

env = PlatoonEnv()
check_env(env, warn=True)
obs, info = env.reset()
print("initial obs:", obs)
print("MAX_STEPS:", MAX_STEPS, " DELAY1_STEPS:", DELAY1_STEPS, " DELAY2_STEPS:", DELAY2_STEPS)

# Rollout Simulator (No Policy)

def scripted_rollout(seed=0):
    env = PlatoonEnv()
    obs, _ = env.reset(seed=seed)
    log = {"gap12": [], "gap23": [], "v1": [], "v2": [], "v3": [], "reward": [], "a1": [], "a2": [], "a3": []}
    done = False

    t = 0
    while not done:

        if t < 50:
            a = [0]
        elif t < 150:
            a = [2]
        else:
            a = [-9.2]
        t += 1

        obs, r, term, trunc, info = env.step(a)
        for k in ("gap12", "gap23", "v1", "v2", "v3", "a1", "a2", "a3"):
            log[k].append(info[k])
        log["reward"].append(r)
        done = term or trunc
    return log

log = scripted_rollout(seed=SEED)

fig, axs = plt.subplots(2, 2, figsize=(8, 8))
axs[0,0].plot(log["gap12"], label="gap 1-2")
axs[0,0].plot(log["gap23"], label="gap 2-3")
axs[0,0].axhline(DESIRED_GAP12, ls="--", c="C0", alpha=.5)
axs[0,0].axhline(DESIRED_GAP23, ls="--", c="C1", alpha=.5)
axs[0,0].axhline(CRASH_DIST, ls=":", c="r", alpha=.7, label="crash dist")
axs[0,0].set_xlabel("RL step"); axs[0,0].set_ylabel("gap (m)"); axs[0,0].legend(); axs[0,0].set_title("Gaps")

axs[0,1].plot(log["v1"], label="v1 (front)")
axs[0,1].plot(log["v2"], label="v2 (middle)")
axs[0,1].plot(log["v3"], label="v3 (rear)")
axs[0,1].set_xlabel("RL step"); axs[0,1].set_ylabel("speed (m/s)"); axs[0,1].legend(); axs[0,1].set_title("Speeds")

axs[1,0].plot(log["a1"], label="a1 (front)")
axs[1,0].plot(log["a2"], label="a2 (middle)")
axs[1,0].plot(log["a3"], label="a3 (rear)")
axs[1,0].set_xlabel("RL step"); axs[1,0].set_ylabel("acceleration (m/s2)"); axs[1,0].legend(); axs[1,0].set_title("Accelerations")

axs[1,1].plot(log["reward"], label="Reward")
axs[1,1].set_xlabel("RL step"); axs[1,1].set_ylabel("reward"); axs[1,1].legend(); axs[1,1].set_title("Reward")
plt.tight_layout(); plt.show()

print("episode length:", len(log["reward"]), " total reward:", sum(log["reward"]))

# PPO Agent

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


log_path = OUTPUT_DIR / "ppo_logs"
ppo_logger = configure(str(log_path), ["stdout", "csv", "tensorboard"])


ppo_model = PPO(
    "MlpPolicy",
    env,
    seed=SEED,
    learning_rate=3e-4,
    gamma=0.995,
    gae_lambda=0.98,
    n_steps=2048,
    batch_size=128,
    ent_coef=0.01,
    clip_range=0.2,
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=dict(
        net_arch=dict(
            pi=[128,128],
            vf=[128,128]
        )
    )
)


ppo_model.set_logger(ppo_logger)

PPO_TIMESTEPS = 500_000
ppo_model.learn(total_timesteps=PPO_TIMESTEPS)

ppo_model.save(str(OUTPUT_DIR / "ppo_platoon"))

# Training Plots

df = pd.read_csv(log_path / "progress.csv")

print(df.columns)

plt.figure(figsize=(8,4))

plt.plot(
    df["time/total_timesteps"],
    df["rollout/ep_rew_mean"]
)

plt.xlabel("Timesteps")
plt.ylabel("Mean Episode Reward")
plt.grid(True)

plt.savefig(OUTPUT_DIR / "visor_platoon_training.pdf", format="pdf")
plt.show()

# Policy Rollout Simulator

def policy_rollout(policy, seed=0):
    env = PlatoonEnv()
    obs, _ = env.reset(seed=seed)
    log = {"gap12": [], "gap23": [], "v1": [], "v2": [], "v3": [], "reward": [], "a1": [], "a2": [], "a3": []}
    done = False

    t = 0
    while not done:
        a, _ = policy.predict(obs, deterministic=True)

        obs, r, term, trunc, info = env.step(a)
        for k in ("gap12", "gap23", "v1", "v2", "v3", "a1", "a2", "a3"):
            log[k].append(info[k])
        log["reward"].append(r)
        done = term or trunc
    return log

log = policy_rollout(ppo_model, seed=13)

fig, axs = plt.subplots(2, 2, figsize=(8, 8))
axs[0,0].plot(log["gap12"], label="gap 1-2")
axs[0,0].plot(log["gap23"], label="gap 2-3")
axs[0,0].axhline(DESIRED_GAP12, ls="--", c="C0", alpha=.5)
axs[0,0].axhline(DESIRED_GAP23, ls="--", c="C1", alpha=.5)
axs[0,0].axhline(CRASH_DIST, ls=":", c="r", alpha=.7, label="crash dist")
axs[0,0].set_xlabel("RL step"); axs[0,0].set_ylabel("gap (m)"); axs[0,0].legend(); axs[0,0].set_title("Gaps")

axs[0,1].plot(log["v1"], label="v1 (front)")
axs[0,1].plot(log["v2"], label="v2 (middle)")
axs[0,1].plot(log["v3"], label="v3 (rear)")
axs[0,1].set_xlabel("RL step"); axs[0,1].set_ylabel("speed (m/s)"); axs[0,1].legend(); axs[0,1].set_title("Speeds")

axs[1,0].plot(log["a1"], label="a1 (front)")
axs[1,0].plot(log["a2"], label="a2 (middle)")
axs[1,0].plot(log["a3"], label="a3 (rear)")
axs[1,0].set_xlabel("RL step"); axs[1,0].set_ylabel("acceleration (m/s2)"); axs[1,0].legend(); axs[1,0].set_title("Accelerations")

axs[1,1].plot(log["reward"], label="Reward")
axs[1,1].set_xlabel("RL step"); axs[1,1].set_ylabel("reward"); axs[1,1].legend(); axs[1,1].set_title("Reward")
plt.tight_layout(); plt.show()

print("episode length:", len(log["reward"]), " total reward:", sum(log["reward"]))

len(log['v1'])

# PPO Learned Value Function

env = PlatoonEnv()  # direct environment, no VecNormalize

policy = ppo_model.policy
policy.eval()
device = ppo_model.device

def get_values(obs_np):
    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    with torch.no_grad():
        if hasattr(policy, "predict_values"):
            values = policy.predict_values(obs_t)
        else:
            features = policy.extract_features(obs_t)
            latent_vf = policy.mlp_extractor.forward_critic(features)
            values = policy.value_net(latent_vf)
    return values.cpu().numpy().ravel()

# --- Define ranges for all observation components ---
N = 20  # resolution per dimension (adjust for finer sweep)
gap12_grid = np.linspace(0, 80, N)
gap23_grid = np.linspace(0, 80, N)
v1_grid = np.linspace(-20, 20, N)
v2_grid = np.linspace(-20, 20, N)
v3_grid = np.linspace(-20, 20, N)

# --- Build full observation grid ---
G12, G23, V1, V2, V3 = np.meshgrid(gap12_grid, gap23_grid, v1_grid, v2_grid, v3_grid, indexing="ij")
obs_batch = np.stack([G12.ravel(), G23.ravel(), V1.ravel(), V2.ravel(), V3.ravel()], axis=-1).astype(np.float32)

# Evaluate critic values directly on raw env observations
values = get_values(obs_batch)

# Find global min and max
v_min = np.min(values)
v_max = np.max(values)

print("Global critic value minimum:", v_min)
print("Global critic value maximum:", v_max)

# --- Function to plot critic heatmap ---
def plot_critic_heatmap(v1, v2, v3, v_min, v_max, scatter_x=None, scatter_y=None, t_snapshot=None,
                        N=20, gap_range=(0, 60)):
    gap12_grid = np.linspace(*gap_range, N)
    gap23_grid = np.linspace(*gap_range, N)
    G12, G23 = np.meshgrid(gap12_grid, gap23_grid, indexing="ij")

    obs_batch = np.stack([G12.ravel(),
                          G23.ravel(),
                          np.full(G23.size, v1),
                          np.full(G12.size, v2),
                          np.full(G12.size, v3)], axis=-1).astype(np.float32)

    values = get_values(obs_batch)
    V_grid = values.reshape(N, N)

    rp = (( (V_grid) - (v_min) )/( (v_max) - (v_min) ))**1

    fig, ax = plt.subplots(figsize=(6, 5))
    # Fix color scale across all plots
    cf = ax.contourf(G12, G23, rp, levels=np.linspace(0, 1, 20),
                     cmap="viridis", vmin=0, vmax=1)
    cs = ax.contour(G12, G23, rp, levels=10, colors="k", linewidths=0.4, alpha=0.5)

    if scatter_x is not None and scatter_y is not None:
      ax.scatter(scatter_x, scatter_y,
            marker='x', s=120, c='white', linewidths=2)

    ax.clabel(cs, inline=True, fontsize=12)

    ax.set_xlabel("Middle to front (m)", fontsize=14)
    ax.set_ylabel("Rear to middle (m)", fontsize=14)
    if t_snapshot is not None:
      ax.set_title(f"${t_snapshot:.1f}$ s: $v_f={v1:.2f}, v_m={v2:.2f}, v_r={v3:.2f}$ m/s")
    else:
      ax.set_title(f"$v_f={v1:.2f}, v_m={v2:.2f}, v_r={v3:.2f}$ m/s")

    fig.colorbar(cf, ax=ax)
    cf.set_clim(0, 1)

    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / f"visor_platoon_heatmap_t{t_snapshot:.0f}.pdf", format="pdf")
    plt.show()

    return

# --- Example usage ---
for t in (1, 20, 35, 40, 47, 48):
    if t < len(log["v1"]):
        plot_critic_heatmap(
            log["v1"][t],
            log["v2"][t],
            log["v3"][t],
            v_min,
            v_max,
            log["gap12"][t],
            log["gap23"][t],
            t_snapshot=t * TS,
        )

obs_batch = np.stack([log['gap12'], log['gap23'], log['v1'], log['v2'], log['v3']], axis=-1).astype(np.float32)
values = get_values(obs_batch)
rp = (( (values) - (v_min) )/( (v_max) - (v_min) ))**1

t_axs = np.array(range(len(log['gap12'])))*TS

fig, axs = plt.subplots(3, 1, figsize=(5, 8))
axs[0].plot(t_axs, log["gap12"], label="Middle to front")
axs[0].plot(t_axs, log["gap23"], label="Rear to middle")
axs[0].axhline(DESIRED_GAP12, ls="--", c="k", alpha=.5, label="Desired gap")
# axs[0].axhline(DESIRED_GAP23, ls="--", c="C1", alpha=.5)
axs[0].axhline(CRASH_DIST, ls="--", c="r", alpha=.7, label="Crash")
axs[0].set_ylabel("(a)\nVehicle spacing (m)", fontsize=12); axs[0].legend();

axs[1].plot(t_axs, log["v1"], label="Front")
axs[1].plot(t_axs, log["v2"], label="Middle")
axs[1].plot(t_axs, log["v3"], label="Rear")
axs[1].set_ylabel("(b)\nSpeed (m/s)", fontsize=12); axs[1].legend();

axs[2].plot(t_axs, rp, label="Fault Proximity")
# axs[2].set_ylim(0, 1)
axs[2].set_xlabel("Time (s)", fontsize=12)
axs[2].set_ylabel("(c)\nFault Proximity", fontsize=12);
# axs[2].grid()
plt.tight_layout();

plt.savefig(OUTPUT_DIR / "visor_platoon_simulation.pdf", format="pdf")
plt.show()
