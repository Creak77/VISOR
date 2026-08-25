# Generated from platoon_rl_ppo_ddpg.ipynb. Edit the notebook or this script, then keep both in sync.

# %% [markdown]
# # 3-Car Platoon RL Environment (PPO & DDPG)
#
# An RL agent controls the **acceleration of the front car**. The middle and rear
# cars run fixed **LQR-based ACC controllers** with delayed relative-state
# feedback (0.25 s for the middle car, 1 s for the rear car).
#
# ## Design choices made to fill in gaps in the spec
#
# The prompt fully specifies the dynamics, the two ACC controllers, the
# saturation/anti-reverse logic, the delays, the crash condition and the reward
# formula shape. A few implementation details were not fully pinned down, so
# here is exactly what this notebook assumes — change them if you intended
# something else:
#
# 1. **Sign of the ACC law.** `lqr(A,B,Q,R)` with `A=[0,1;0,0]`, `B=[0;-1]`
#    returns `K` such that the *stabilizing* control law, once you undo the
#    sign flip baked into `B`, is `a = +K @ e` (not `-K @ e`), where
#    `e = [25*t_gap, 0] - [relative position; relative velocity]`. This is the
#    standard trick used so the gain can be applied directly to the error
#    without an extra minus sign. This notebook uses `a2 = K2 @ e_mid` and
#    `a3 = K3 @ e_rear`.
# 2. **Simulation / delay resolution.** The RL agent acts every `Ts = 0.2 s`
#    (zero-order hold). Internally the environment integrates with a finer
#    step `dt = 0.05 s` (4 sub-steps per RL step) so that the 0.25 s and 1 s
#    delays land on exact sample boundaries (5 and 20 sub-steps). The ACC
#    controllers and the front-car speed/reverse limiter are re-evaluated
#    every sub-step (0.05 s); the RL action itself is held constant (ZOH)
#    over the full 0.2 s.
# 3. **Delay buffer initialization.** Before enough history exists, the
#    delayed relative-state term uses the initial relative state (equivalent
#    to a Simulink `Transport Delay` block with its initial output set to the
#    IC).
# 4. **`Dcar1to2` / `Dcar2to3` in the reward.** Interpreted as the *absolute
#    gap-tracking error* at the end of each RL step:
#    `D12 = |gap12 - 25*t_gap1|`, `D23 = |gap23 - 25*t_gap2|`, giving
#    `reward = (-D12 - D23) / 50 / 40` exactly as specified — no extra shaping
#    or crash penalty was added, so you may want to add one (a commented-out
#    line shows where).
# 5. **Observation vector.** The raw state `x` (absolute displacement of each
#    car) grows unboundedly over the 40 s episode (cars travel hundreds of
#    meters), which is a poor RL feature. Instead the observation is
#    `[gap12_error, v1, v2, v1-v2, gap23_error, v3, v2-v3]` — translation
#    invariant and bounded. Swap in raw `x` in `_get_obs()` if you specifically
#    need it.
# 6. **Middle/rear "cannot reverse".** Only the lower-bound clause of the
#    given `fcn` is applied to cars 2 and 3 (`v<=0 -> a=max(0,a)`), since no
#    120 km/h-style upper limit was given for them (their own acceleration
#    saturation `[-8,2]` / `[-7.1,2]` already caps how fast they can go).
#
# Run the cells top to bottom. Training 400k timesteps per agent takes
# roughly 10-25 minutes on a Colab CPU runtime; use a GPU runtime if you want
# it faster for DDPG (PPO here is small enough CPU is usually fine).

# %%
# Dependencies are declared in pyproject.toml.

# %% [markdown]
# # Environment

# %% [markdown]
# ## Constants

# %%
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

import gymnasium as gym
from gymnasium import spaces
from scipy.linalg import solve_continuous_are

from stable_baselines3 import PPO, DDPG
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.monitor import Monitor

# %%
# ============================== Constants ==============================
TS        = 0.2                    # RL agent sample time (s)
N_SUB     = 4                       # internal integration sub-steps per RL step
DT_SUB    = TS / N_SUB              # 0.05 s
EPISODE_TIME = 40.0
MAX_STEPS = int(round(EPISODE_TIME / TS))   # 200

T_GAP1 = 2.0
T_GAP2 = 2.0
DESIRED_GAP12 = 25 * T_GAP1          # front-middle desired gap (m) = 37.5
DESIRED_GAP23 = 25 * T_GAP2          # middle-rear desired gap (m)  = 50.0

DELAY1 = 0.25   # s, front->middle relative-state delay
DELAY2 = 0.75   # s, middle->rear relative-state delay
DELAY1_STEPS = round(DELAY1 / DT_SUB)   # 5
DELAY2_STEPS = round(DELAY2 / DT_SUB)   # 20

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

# ---- rear car ACC controller ----
distanceq, speedq, accelerationq = 1.0, 10.0, 0.5
Q3 = np.diag([1/distanceq**2, 1/speedq**2])
R3 = np.array([[1/accelerationq**2]])
K3 = _lqr(A_sub, B_sub, Q3, R3)          # shape (1,2)
K3 = K2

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

# %% [markdown]
# ## Gym Env

# %%
def random_env_initial():
    # v0front = (80 + 30*np.random.rand())/3.6; #m/s
    # v0mid = v0front - 10*np.random.rand()/3.6;
    # v0rear = v0mid - 10*np.random.rand()/3.6;

    v0front = 80/3.6;
    v0mid = 80/3.6;
    v0rear = 80/3.6;

    # tgap1 = 1*np.random.rand()+4;
    # tgap2 = tgap1 + 1*np.random.rand()+4;

    tgap1 = 2;
    tgap2 = 2+2;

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

    def reset(self, *, seed=None):
        super().reset(seed=seed)
        self.x = random_env_initial()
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

        reward = (v1 + 5*max(v2-v1, v3-v2, 0))/(min(gap12, gap23)-3)
        reward = -2*np.exp(-reward)
        if crash:
            reward = 200.0

        info = {"gap12": gap12, "gap23": gap23, "v1": v1, "v2": v2, "v3": v3, "a1": a1, "a2": a2, "a3": a3}
        return self._get_obs(), reward, terminated, truncated, info

# %%
env = PlatoonEnv()
check_env(env, warn=True)
obs, info = env.reset()
print("initial obs:", obs)
print("MAX_STEPS:", MAX_STEPS, " DELAY1_STEPS:", DELAY1_STEPS, " DELAY2_STEPS:", DELAY2_STEPS)

# %% [markdown]
# ## Roulout Simulator (No Policy)

# %%
def rollout(policy_fn, seed=0):
    env = PlatoonEnv()
    obs, _ = env.reset(seed=seed)
    log = {"gap12": [], "gap23": [], "v1": [], "v2": [], "v3": [], "reward": [], "a1": [], "a2": [], "a3": []}
    done = False

    t = 0
    while not done:

        if t < 50: a = [0]
        elif t < 150: a = [2]
        else: a = [-9.2]
        t += 1

        obs, r, term, trunc, info = env.step(a)
        for k in ("gap12", "gap23", "v1", "v2", "v3", "a1", "a2", "a3"):
            log[k].append(info[k])
        log["reward"].append(r)
        done = term or trunc
    return log

log = rollout(lambda obs, env: env.action_space.sample(), seed=np.random.randint(low=0,high=100))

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

# %% [markdown]
# # PPO Agent

# %%
import random
import numpy as np
import torch
from stable_baselines3.common.logger import configure

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


log_path = "./ppo_logs"
ppo_logger = configure(log_path, ["stdout", "csv", "tensorboard"])


ppo_model = PPO(
    "MlpPolicy",
    env,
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

# %%
PPO_TIMESTEPS = 500_000
ppo_model.learn(total_timesteps=PPO_TIMESTEPS)

ppo_model.save("ppo_platoon")
# ppo_vec_env.save("ppo_platoon_vecnormalize.pkl")

# %% [markdown]
# ## Training Plots

# %%
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("./ppo_logs/progress.csv")

print(df.columns)

# %%
plt.figure(figsize=(8,4))

plt.plot(
    df["time/total_timesteps"],
    df["rollout/ep_rew_mean"]
)

plt.xlabel("Timesteps")
plt.ylabel("Mean Episode Reward")
plt.grid(True)

plt.savefig(f"visor_platoon_training.pdf", format="pdf")
plt.show()

# %% [markdown]
# ## Policy Rollout Simulator

# %%
def rollout(policy_fn, seed=0):
    env = PlatoonEnv()
    obs, _ = env.reset(seed=seed)
    log = {"gap12": [], "gap23": [], "v1": [], "v2": [], "v3": [], "reward": [], "a1": [], "a2": [], "a3": []}
    done = False

    t = 0
    while not done:
        a, _ = policy_fn.predict(obs, deterministic=True)

        obs, r, term, trunc, info = env.step(a)
        for k in ("gap12", "gap23", "v1", "v2", "v3", "a1", "a2", "a3"):
            log[k].append(info[k])
        log["reward"].append(r)
        done = term or trunc
    return log

log = rollout(ppo_model, seed=13)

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

# %%
len(log['v1'])

# %% [markdown]
# ## PPO Learned Value Function

# %%
import numpy as np
import torch
from stable_baselines3 import PPO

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

# %%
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

    if scatter_x and scatter_y:
      ax.scatter(scatter_x, scatter_y,
            marker='x', s=120, c='white', linewidths=2)

    ax.clabel(cs, inline=True, fontsize=12)

    ax.set_xlabel("Middle to front (m)", fontsize=14)
    ax.set_ylabel("Rear to middle (m)", fontsize=14)
    if t_snapshot:
      ax.set_title(f"${t_snapshot:.1f}$ s: $v_f={v1:.2f}, v_m={v2:.2f}, v_r={v3:.2f}$ m/s")
    else:
      ax.set_title(f"$v_f={v1:.2f}, v_m={v2:.2f}, v_r={v3:.2f}$ m/s")

    cbar = fig.colorbar(cf, ax=ax)
    cf.set_clim(0, 1)

    plt.tight_layout()

    plt.savefig(f"visor_platoon_heatmap_t{t_snapshot:.0f}.pdf", format="pdf")
    plt.show()

    return

# --- Example usage ---
print(len(log['v1']))
# First, find global maximum for reference
t = 1
plot_critic_heatmap(log['v1'][t], log['v2'][t], log['v3'][t], v_min, v_max, log['gap12'][t], log['gap23'][t], t_snapshot=t*TS)
t = 20
plot_critic_heatmap(log['v1'][t], log['v2'][t], log['v3'][t], v_min, v_max, log['gap12'][t], log['gap23'][t], t_snapshot=t*TS)
t = 35
plot_critic_heatmap(log['v1'][t], log['v2'][t], log['v3'][t], v_min, v_max, log['gap12'][t], log['gap23'][t], t_snapshot=t*TS)
t = 40
plot_critic_heatmap(log['v1'][t], log['v2'][t], log['v3'][t], v_min, v_max, log['gap12'][t], log['gap23'][t], t_snapshot=t*TS)
t = 47
plot_critic_heatmap(log['v1'][t], log['v2'][t], log['v3'][t], v_min, v_max, log['gap12'][t], log['gap23'][t], t_snapshot=t*TS)
t = 48
plot_critic_heatmap(log['v1'][t], log['v2'][t], log['v3'][t], v_min, v_max, log['gap12'][t], log['gap23'][t], t_snapshot=t*TS)

# %%
obs_batch = np.stack([log['gap12'], log['gap23'], log['v1'], log['v2'], log['v3']], axis=-1).astype(np.float32)
values = get_values(obs_batch)
rp = (( (values) - (v_min) )/( (v_max) - (v_min) ))**1

# %%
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

plt.savefig("visor_platoon_simulation.pdf", format="pdf")
plt.show()
