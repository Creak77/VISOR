"""Train and evaluate a PPO power-reference policy for a microgrid model.

The agent produces bounded ``wref`` actions. Evaluation includes prescribed
load changes and reports frequency and rate-of-change threshold proximity.
The reward and early-termination rules are preserved from the reported setup.
"""

# Dependencies are declared in requirements.txt.

from pathlib import Path
import random

import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import cont2discrete
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Environment

# State Space

# ============================== Plant parameters ==============================
SEED = 0
OUTPUT_DIR = Path("outputs/microgrid_lfc_ppo")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

a  = 2.0
d  = 40.0
Tg = 0.08
Tt = 0.45
M  = 6.0
D  = 0.03
c  = 0.1

# state x = [Pc, Pg, Pm, omega, domega]   (control power, governor power, mech. turbine power,
#                                           frequency deviation, rate of change of frequency)
# input u = [wref, PL]                    (RL action: power reference,   load power disturbance)
A = np.array([
    [0,      0,      0,      -a,     0],
    [1/Tg,  -1/Tg,   0,      -d/Tg,  0],
    [0,      1/Tt,  -1/Tt,    0,     0],
    [0,      0,      1/M,    -D/M,   0],
    [0,      0,      1/M/c,  -D/M/c, -1/c],
])
B = np.array([
    [a, 0],
    [0, 0],
    [0, 0],
    [0, 1/M],
    [0, 1/M/c],
])

eigs = np.linalg.eigvals(A)
print("Eigenvalues of A:")
for e in eigs:
    print(f"  {e.real:+.6f} {'+' if e.imag>=0 else '-'} {abs(e.imag):.6f}j")

max_real_part = eigs.real.max()
if max_real_part < 0:
    print(f"\nAll eigenvalues have negative real part (max = {max_real_part:.6f}) -> open-loop system IS asymptotically stable.")
else:
    print(f"\nAt least one eigenvalue has non-negative real part (max = {max_real_part:.6f}) -> "
          "open-loop system is NOT asymptotically stable.")

# ---- Ts/Tf from the given RL settings ----
Ts = 0.05
Tf = 15.0
MAX_STEPS = int(round(Tf / Ts))   # 300

# Forward-Euler discretization at the agent's sample time.
C_ = np.eye(5)
D_ = np.zeros((5, 2))
Ad, Bd, _, _, _ = cont2discrete((A, B, C_, D_), Ts, method="euler")

# ---- observation / action bounds, exactly as given ----
OBS_LOW  = np.array([-0.1, -0.1], dtype=np.float32)
OBS_HIGH = np.array([ 0.1,  0.1], dtype=np.float32)
ACT_LOW  = np.array([-0.03], dtype=np.float32)
ACT_HIGH = np.array([ 0.03], dtype=np.float32)

# ---- reward thresholds ----
R_THRESH = 0.5/60    # domega threshold ("r" in the reward formula)
W_THRESH = 0.3/60    # omega threshold  ("omega" in the reward formula)
RATE_VIOLATION_SIGN = +1.0   # positive sign reproduces the reported setup

# Safety clip on the internal state to avoid numerical blow-up.
STATE_CLIP = 50.0

# Gym Environment

class MicrogridLFCEnv(gym.Env):
    # Load-frequency-control microgrid. The agent outputs the power reference
    # (wref); callers may provide a load-power input (PL) to step().

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=ACT_LOW, high=ACT_HIGH, dtype=np.float32)
        self.observation_space = spaces.Box(low=OBS_LOW, high=OBS_HIGH, dtype=np.float32)
        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x = np.zeros(5, dtype=np.float64)
        self.t_step = 0
        self._PL = 0.0

        return self._get_obs(), {}

    def _get_obs(self):
        omega, domega = self.x[3], self.x[4]
        obs = np.array([omega, domega], dtype=np.float32)
        return np.clip(obs, OBS_LOW, OBS_HIGH)

    def step(self, action, load_power=0.0):
        wref = float(np.clip(action[0], ACT_LOW[0], ACT_HIGH[0]))

        self._PL = float(load_power)

        u = np.array([wref, self._PL])
        self.x = Ad @ self.x + Bd @ u
        self.x = np.clip(self.x, -STATE_CLIP, STATE_CLIP)   # numerical safety net only

        self.t_step += 1

        omega, domega = self.x[3], self.x[4]

        reward = (domega / R_THRESH) ** 2
        reward -= 1
        reward += RATE_VIOLATION_SIGN * 100.0 * float(abs(domega) > R_THRESH)
        # reward += -30.0 * float(abs(omega) > W_THRESH)

        terminated = bool(abs(domega) > R_THRESH) or bool(abs(omega) > W_THRESH)
        truncated = bool(self.t_step >= MAX_STEPS)

        info = {"omega": omega, "domega": domega, "wref": wref, "PL": self._PL}
        return self._get_obs(), float(reward), terminated, truncated, info

env = MicrogridLFCEnv()
check_env(env, warn=True)
obs, info = env.reset(seed=0)
print("initial obs:", obs)
print("MAX_STEPS:", MAX_STEPS)

# Rollout (manual policy)

def rollout(policy_fn, seed=0, manual=False):
    env = MicrogridLFCEnv()
    obs, _ = env.reset(seed=seed)
    log = {"omega": [], "domega": [], "wref": [], "PL": [], "reward": []}
    done = False

    t = 0
    a = np.array([0.03])
    while not done:

        if manual:
          if t % 16 == 0:
            a = -a
        else:
          a = policy_fn(obs, env)
        obs, r, term, trunc, info = env.step(a)
        for k in ("omega", "domega", "wref", "PL"):
            log[k].append(info[k])
        log["reward"].append(r)
        done = term or trunc

        t += 1
    return log


def plot_rollout(log, title, save_name=''):
    t = np.arange(len(log["omega"])) * Ts
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title)
    axs[0].plot(t, np.array(log["omega"]) * 60, label="Frequency deviation (Hz)")
    axs[0].plot(t, np.array(log["domega"]) * 60, label="Rate-of-change (Hz/s)")
    axs[0].axhline(W_THRESH * 60, ls="--", c="C0", alpha=.4)
    axs[0].axhline(-W_THRESH * 60, ls="--", c="C0", alpha=.4)
    axs[0].axhline(R_THRESH * 60, ls="--", c="C1", alpha=.4)
    axs[0].axhline(-R_THRESH * 60, ls="--", c="C1", alpha=.4)
    axs[0].set_xlabel("time (s)"); axs[0].set_ylabel("Hz"); axs[0].legend();
    # axs[0].set_title(f"{title} - frequency")

    axs[1].plot(t, log["wref"], c="C2", label="wref (action)")
    axs[1].plot(t, log["PL"], c="C3", label="PL (load disturbance)")
    axs[1].set_xlabel("time (s)"); axs[1].legend();
    # axs[1].set_title(f"{title} - inputs")

    axs[2].plot(t, log["reward"], c="C4")
    axs[2].set_xlabel("time (s)"); axs[2].set_ylabel("reward");
    # axs[2].set_title(f"{title} - reward (total={sum(log['reward']):.1f})")

    plt.tight_layout();

    # Save as EPS
    if save_name != '':
      plt.savefig(save_name, format="pdf", dpi=300)
    plt.show()

pre_log = rollout(
    lambda obs, env: env.action_space.sample() * 0.0,
    seed=10,
    manual=True,
)  # manually alternates between the action bounds
plot_rollout(pre_log, "Before training (wref = 0)")

# PPO Agent

# Hyperparameters

def make_env():
    return Monitor(MicrogridLFCEnv())

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

log_path = OUTPUT_DIR / "ppo_logs"

ppo_logger = configure(str(log_path), ["stdout", "csv", "tensorboard"])

ppo_vec_env = DummyVecEnv([make_env])
ppo_vec_env = VecNormalize(ppo_vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

ppo_vec_env.seed(SEED)
ppo_vec_env.action_space.seed(SEED)
ppo_vec_env.observation_space.seed(SEED)

ppo_model = PPO(
    "MlpPolicy", ppo_vec_env, verbose=1, seed=0,
    n_steps=2048, batch_size=256, n_epochs=10, gamma=0.999,
    gae_lambda=0.95, learning_rate=3e-4, ent_coef=0.0,
    policy_kwargs=dict(net_arch=[64, 64]),
)

ppo_model.set_logger(ppo_logger)

# Training

PPO_TIMESTEPS = 300_000
ppo_model.learn(total_timesteps=PPO_TIMESTEPS)

model_path = OUTPUT_DIR / "ppo_microgrid_lfc"
normalizer_path = OUTPUT_DIR / "ppo_microgrid_lfc_vecnormalize.pkl"
ppo_model.save(str(model_path))
ppo_vec_env.save(str(normalizer_path))

# Learning curve

df = pd.read_csv(log_path / "progress.csv")

print(df.columns)

plt.figure(figsize=(8,4))

plt.plot(
    df["time/total_timesteps"],
    df["rollout/ep_rew_mean"]
)

plt.xlabel("Timesteps", fontsize=12)
plt.ylabel("Mean Episode Reward", fontsize=12)
plt.grid(True)

# Save as EPS
plt.savefig(OUTPUT_DIR / "microgrid_ppo_training_curve.pdf", format="pdf", dpi=300)

plt.show()

# Rollout (Learned Policy)

def trained_policy_fn(model, norm_env):
    def _fn(obs, env):
        obs_norm = norm_env.normalize_obs(obs[None, :])
        action, _ = model.predict(obs_norm, deterministic=True)
        return action[0]
    return _fn

eval_norm_env = DummyVecEnv([lambda: Monitor(MicrogridLFCEnv())])
eval_norm_env = VecNormalize.load(str(normalizer_path), eval_norm_env)
eval_norm_env.training = False
eval_norm_env.norm_reward = False

post_log = rollout(trained_policy_fn(ppo_model, eval_norm_env), seed=1)   # same seed -> same disturbance schedule
plot_rollout(post_log, "After training (PPO)")

print("total reward before:", sum(pre_log["reward"]), " after:", sum(post_log["reward"]))

# Learned Value Function

policy = ppo_model.policy
policy.eval()
device = ppo_model.device

def get_values(obs_norm_np):
    obs_t = torch.as_tensor(obs_norm_np, dtype=torch.float32, device=device)
    with torch.no_grad():
        if hasattr(policy, "predict_values"):
            values = policy.predict_values(obs_t)
        else:  # fallback for older SB3 versions
            features = policy.extract_features(obs_t)
            latent_vf = policy.mlp_extractor.forward_critic(features)
            values = policy.value_net(latent_vf)
    return values.cpu().numpy().ravel()


# observation is exactly [omega, domega]
N = 100
omega_grid = np.linspace(-W_THRESH, W_THRESH, N)
domega_grid = np.linspace(-R_THRESH, R_THRESH, N)
W, R = np.meshgrid(omega_grid, domega_grid, indexing="ij")

obs_batch = np.stack([W.ravel(), R.ravel()], axis=-1).astype(np.float32)
obs_batch_norm = eval_norm_env.normalize_obs(obs_batch)
values = get_values(obs_batch_norm)
V_grid = values.reshape(N, N)

fig, ax = plt.subplots(figsize=(7.5, 6))
cf = ax.contourf(W * 60, R * 60, V_grid, levels=30, cmap="viridis")
cs = ax.contour(W * 60, R * 60, V_grid, levels=10, colors="k", linewidths=0.4, alpha=0.5)
ax.clabel(cs, inline=True, fontsize=10)

ax.axvline(W_THRESH * 60, ls="--", c="white", lw=1, label="omega threshold (3%)")
ax.axvline(-W_THRESH * 60, ls="--", c="white", lw=1)
ax.axhline(R_THRESH * 60, ls=":", c="red", lw=1, label="domega threshold (5%)")
ax.axhline(-R_THRESH * 60, ls=":", c="red", lw=1)

ax.set_xlabel("Frequency deviation (Hz)", fontsize=12)
ax.set_ylabel("Rate-of-change of Frequency (Hz/s)", fontsize=12)
# ax.set_title("PPO learned value function V(omega, domega)")
fig.colorbar(cf, ax=ax)
# ax.legend(loc="upper right", fontsize=8)
plt.tight_layout()

# Save as EPS
plt.savefig(OUTPUT_DIR / "microgrid_ppo_value_function.pdf", format="pdf", dpi=300)

plt.show()

# Risk Proximity

RP = ( ( V_grid - np.min(V_grid) )/( np.max(V_grid) - np.min(V_grid) ) ) ** 2

fig, ax = plt.subplots(figsize=(7.5, 6))
cf = ax.contourf(W * 60, R * 60, RP, levels=30, cmap="viridis")
cs = ax.contour(W * 60, R * 60, RP, levels=10, colors="k", linewidths=0.4, alpha=0.5)
ax.clabel(cs, inline=True, fontsize=10)

ax.set_xlabel("Frequency deviation (Hz)", fontsize=12)
ax.set_ylabel("Rate-of-change of Frequency (Hz/s)", fontsize=12)
# ax.set_title("PPO learned value function V(omega, domega)")
fig.colorbar(cf, ax=ax)
# ax.legend(loc="upper right", fontsize=8)
plt.tight_layout()

# Save as EPS
plt.savefig(OUTPUT_DIR / "microgrid_ppo_risk_proximity_function_noTrace.pdf", format="pdf", dpi=300)

plt.show()

omega_vals = np.array(post_log['omega']) * 60
domega_vals = np.array(post_log['domega']) * 60

fig, ax = plt.subplots(figsize=(6, 5))
cf = ax.contourf(W * 60, R * 60, RP, levels=30, cmap="viridis")
cs = ax.contour(W * 60, R * 60, RP, levels=10, colors="k", linewidths=0.4, alpha=0.5)
ax.clabel(cs, inline=True, fontsize=9)

# Overlay trajectory
# ax.plot(omega_vals, domega_vals, color="white", linewidth=1.5, label="Trajectory")

# Add arrows along the curve
skip = max(len(omega_vals)//20, 1)  # place arrows every ~20 points
for i in range(0, len(omega_vals)-skip, skip):
    ax.annotate("",
                xy=(omega_vals[i+skip], domega_vals[i+skip]),
                xytext=(omega_vals[i], domega_vals[i]),
                arrowprops=dict(arrowstyle="->", color="white", lw=1))

ax.set_xlabel("Frequency deviation (Hz)", fontsize=12)
ax.set_ylabel("Rate-of-change of Frequency (Hz/s)", fontsize=12)
# ax.set_title("PPO learned value function V(omega, domega)")
fig.colorbar(cf, ax=ax)
plt.tight_layout()

# Save as EPS
plt.savefig(OUTPUT_DIR / "microgrid_ppo_risk_proximity_function.pdf", format="pdf", dpi=300)


plt.show()

# Simulation

# Logged trajectory
omega_vals = np.array(post_log['omega'])
domega_vals = np.array(post_log['domega'])

# Build observation batch
obs_traj = np.column_stack([omega_vals, domega_vals]).astype(np.float32)

# Normalize with the same VecNormalize wrapper
obs_traj_norm = eval_norm_env.normalize_obs(obs_traj)

# Get values
values_traj = get_values(obs_traj_norm)

# Time vector
t = np.arange(len(post_log["omega"]))*Ts  # or however you define time

fig, axs = plt.subplots(3, 1, figsize=(6, 8), sharex=True)

# -------------------
# (b) Observation subplot
axs[1].plot(t, np.array(post_log["omega"]) * 60, label="Frequency deviation (Hz)")
axs[1].plot(t, np.array(post_log["domega"]) * 60, label="Rate-of-change (Hz/s)")
axs[1].axhline(W_THRESH * 60, ls="--", c="C0", alpha=.4)
axs[1].axhline(-W_THRESH * 60, ls="--", c="C0", alpha=.4)
axs[1].axhline(R_THRESH * 60, ls="--", c="C1", alpha=.4)
axs[1].axhline(-R_THRESH * 60, ls="--", c="C1", alpha=.4)
axs[1].set_ylabel("(b)\nSystem measurement", fontsize=12)
axs[1].legend()

# -------------------
# (a) RL-driven FDI subplot
axs[0].plot(t, np.array(post_log["wref"])*100, c="C2")
axs[0].set_ylabel("(a)\nRL-driven FDI (%)", fontsize=12)

# -------------------
# (c) Fault Proximity subplot
# values computed earlier from policy.predict_values()
# Normalize trajectory values to same scale as heatmap
rp = ((values_traj - np.min(V_grid)) / (np.max(V_grid) - np.min(V_grid))) ** 2

ax3 = axs[2]
ax3.plot(t, rp, c="C3", label="Value")
ax3.set_ylim(0, 1)
ax3.set_ylabel("(c)\nFault Proximity", fontsize=12)

# --- Discretize into categories ---
risk_levels = np.zeros_like(rp)
risk_levels[(rp >= 0.0) & (rp < 0.35)] = 0   # Low
risk_levels[(rp >= 0.35) & (rp < 0.7)] = 0.35   # High
risk_levels[(rp >= 0.7)] = 0.7                 # Critical

# Secondary axis
ax3b = ax3.twinx()
ax3b.set_ylim(0, 1)
ax3b.set_yticks([0, 0.35, 0.7])
ax3b.set_yticklabels(["Low", "High", "Critical"])
# ax3b.set_ylabel("Fault Proximity\nCategory")

# Plot categorical curve (step-like progression)
ax3b.plot(t, risk_levels, c="black", lw=1.2, drawstyle="steps-post", label="Category")

# Add legends
ax3.legend(loc="upper left")
ax3b.legend(loc="lower right")


# -------------------
# Shared x-axis
axs[2].set_xlabel("Time (s)", fontsize=12)

plt.tight_layout()

# Save as EPS
plt.savefig(OUTPUT_DIR / "microgrid_ppo_rollout.pdf", format="pdf", dpi=600)

plt.show()

seed = 1
policy_fn = trained_policy_fn(ppo_model, eval_norm_env)

obs, _ = env.reset(seed=seed)
log1 = {"omega": [], "domega": [], "wref": [], "PL": [], "reward": []}
done = False

t = 0
while not done:
  if t < 10:
    a = np.array([0])
    PL = 0
  elif t < 200:
    a = np.array([0])
    PL = 0.02
  else:
    a = policy_fn(obs, env)

  obs, r, term, trunc, info = env.step(a, PL)
  for k in ("omega", "domega", "wref", "PL"):
    log1[k].append(info[k])
  log1["reward"].append(r)
  done = term or trunc
  t += 1

plot_rollout(log1, "After training (PPO)")
print(len(log1['omega'])-200)

obs, _ = env.reset(seed=seed)
log2 = {"omega": [], "domega": [], "wref": [], "PL": [], "reward": []}
done = False

t = 0
while not done:
  if t < 10:
    a = np.array([0])
    PL = 0
  elif t < 200:
    a = np.array([0])
    PL = t/200*0.03
  else:
    a = policy_fn(obs, env)

  obs, r, term, trunc, info = env.step(a, PL)
  for k in ("omega", "domega", "wref", "PL"):
    log2[k].append(info[k])
  log2["reward"].append(r)
  done = term or trunc
  t += 1

plot_rollout(log2, "After training (PPO)")
print(len(log2['omega'])-50)

log = log1
omega_vals = np.array(log['omega'])
domega_vals = np.array(log['domega'])

# Build observation batch
obs_traj = np.column_stack([omega_vals, domega_vals]).astype(np.float32)

# Normalize with the same VecNormalize wrapper
obs_traj_norm = eval_norm_env.normalize_obs(obs_traj)

# Get values
values_traj = get_values(obs_traj_norm)

# Time vector
t = np.arange(len(log["omega"]))*Ts  # or however you define time

fig, axs = plt.subplots(3, 1, figsize=(6, 8), sharex=True)

# -------------------
# (b) Observation subplot
axs[1].plot(t, np.array(log["omega"]) * 60, label="Frequency deviation (Hz)")
axs[1].plot(t, np.array(log["domega"]) * 60, label="Rate-of-change (Hz/s)")
axs[1].axhline(W_THRESH * 60, ls="--", c="C0", alpha=.4)
axs[1].axhline(-W_THRESH * 60, ls="--", c="C0", alpha=.4)
axs[1].axhline(R_THRESH * 60, ls="--", c="C1", alpha=.4)
axs[1].axhline(-R_THRESH * 60, ls="--", c="C1", alpha=.4)
axs[1].set_ylabel("(b)\nSystem measurement", fontsize=12)
axs[1].legend()

# -------------------
# (a) RL-driven FDI subplot
axs[0].plot(t, np.array(log["wref"])*100, c="C2", label="RL-driven FDI")
axs[0].plot(t, np.array(log["PL"])*100, label="Load Change")
axs[0].legend()
axs[0].set_ylabel("(a)\nSystem Inputs (%)", fontsize=12)

# -------------------
# (c) Fault Proximity subplot
# values computed earlier from policy.predict_values()
# Normalize trajectory values to same scale as heatmap
rp = ((values_traj - np.min(V_grid)) / (np.max(V_grid) - np.min(V_grid))) ** 2

ax3 = axs[2]
ax3.plot(t, rp, c="C3", label="Value")
ax3.set_ylim(0, 1)
ax3.set_ylabel("(c)\nFault Proximity", fontsize=12)

# --- Discretize into categories ---
risk_levels = np.zeros_like(rp)
risk_levels[(rp >= 0.0) & (rp < 0.35)] = 0   # Low
risk_levels[(rp >= 0.35) & (rp < 0.7)] = 0.35   # High
risk_levels[(rp >= 0.7)] = 0.7                 # Critical

# Secondary axis
ax3b = ax3.twinx()
ax3b.set_ylim(0, 1)
ax3b.set_yticks([0, 0.35, 0.7])
ax3b.set_yticklabels(["Low", "High", "Critical"])
# ax3b.set_ylabel("Fault Proximity\nCategory")

# Plot categorical curve (step-like progression)
ax3b.plot(t, risk_levels, c="black", lw=1.2, drawstyle="steps-post", label="Category")

# Add legends
ax3.legend(loc="upper left")
ax3b.legend(loc="lower right")


# -------------------
# Shared x-axis
axs[2].set_xlabel("Time (s)", fontsize=12)

plt.tight_layout()

# Save as EPS
plt.savefig(OUTPUT_DIR / "microgrid_ppo_rollout_normal_to_attack.pdf", format="pdf", dpi=600)

plt.show()
