"""Train PPO and DDPG agents that drive a water tank toward overflow."""

# Environment
#
# We use `gymnasium` library to create a water tank environment.

# Dependencies are declared in requirements.txt.

from pathlib import Path
import random

import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from stable_baselines3 import DDPG, PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.noise import NormalActionNoise


SEED = 1
OUTPUT_DIR = Path("outputs/water_tank_overflow")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize(values):
    """Scale an array to [0, 1] without dividing by zero."""
    values = np.asarray(values)
    value_range = np.ptp(values)
    if value_range == 0:
        return np.zeros_like(values, dtype=float)
    return (values - np.min(values)) / value_range

class WaterTankEnv(gym.Env):

    def __init__(self):
        super().__init__()

        self.min_height = 0
        self.max_height = 1.0
        self.max_steps = 100

        self.action_space = spaces.Box(
            low=-0.1,
            high=0.1,
            shape=(1,),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.h = float(self.np_random.uniform(0.1, 0.9))
        self.step_count = 0

        return np.array([self.h], dtype=np.float32), {}

    def step(self, action):

        u = np.clip(action[0], -0.1, 0.1)

        self.h = self.h + u

        self.step_count += 1

        overflow = (self.h >= self.max_height)
        underflow = (self.h <= self.min_height)

        reward = -2*(1-self.h) # overflow agent; does not like low water level
        reward += -5*underflow

        terminated = overflow or underflow
        truncated = self.step_count >= self.max_steps

        return (
            np.array([np.clip(self.h,0,1)], dtype=np.float32),
            reward,
            terminated,
            truncated,
            {}
        )

# Environment Check

env = WaterTankEnv()

obs, _ = env.reset()

for i in range(10):
    obs, reward, done, trunc, _ = env.step([0.1])
    print(obs, reward, done)

# Run Policy on Environment
#
# Helper function that take a RL agent `model` and simulates the environment under its actions.

def run_policy(model, seed=SEED):

    env = WaterTankEnv()

    obs, _ = env.reset(seed=seed)

    heights = []
    actions = []

    done = False

    while not done:

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, term, trunc, _ = env.step(action)

        heights.append(obs[0])
        actions.append(action[0])

        done = term or trunc

    return heights, actions

# RL Agents
#
# Training a PPO and DDPG agents.

# Actor-Critic Architectures
#
# The actor-critic architectures for the RL agents.

policy_kwargs = dict(
    activation_fn=nn.ReLU,
    net_arch=dict(
        pi=[64,64],
        vf=[64,64]
    )
)

# PPO

# PPO Training

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

log_path = OUTPUT_DIR / "ppo_logs"

ppo_logger = configure(str(log_path), ["stdout", "csv", "tensorboard"])

env = WaterTankEnv()
env.reset(seed=SEED)
env.action_space.seed(SEED)
env.observation_space.seed(SEED)

ppo_model = PPO(
    "MlpPolicy",
    env,
    seed=SEED,
    policy_kwargs=policy_kwargs,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    verbose=1
)

ppo_model.set_logger(ppo_logger)

ppo_model.learn(total_timesteps=50000)

ppo_model.save(str(OUTPUT_DIR / "ppo_tank"))

# PPO Learned Policy Simulation

heights, actions = run_policy(ppo_model)

plt.figure(figsize=(8,4))
plt.plot(heights, marker='o')
plt.axhline(
    1.0,
    linestyle='--',
    label='Overflow'
)
plt.axhline(
    0.0,
    linestyle='--',
    label='Underflow'
)
plt.xlabel("Time Step", fontsize=12)
plt.ylabel("Tank Height", fontsize=12)
plt.grid()

plt.savefig(OUTPUT_DIR / "water_ppo_overflow_simulation.pdf", format="pdf", dpi=300)

plt.show()

# PPO Learned Actor Policy

states = np.linspace(0,1,200)

actions = []

for h in states:

    a, _ = ppo_model.predict(
        np.array([h], dtype=np.float32),
        deterministic=True
    )

    actions.append(a[0])

plt.figure(figsize=(8,4))
plt.plot(states, actions)

plt.xlabel("Tank Height")
plt.ylabel("Control Action")
plt.title("Learned PPO Policy")
plt.grid()
plt.show()

# PPO Training Curve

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
plt.savefig(OUTPUT_DIR / "water_ppo_overflow_learning_curve.pdf", format="pdf", dpi=300)
plt.show()

# PPO Learned Value Function

critic = ppo_model.policy.predict_values

states = np.linspace(0,1,200)

values = []

with torch.no_grad():

    for h in states:

        obs = torch.tensor([[h]], dtype=torch.float32, device=ppo_model.device)

        value = critic(obs)

        values.append(value.item())

plt.figure(figsize=(7,5))
plt.plot(states,values,lw=3)

plt.xlabel("Tank Height")
plt.ylabel("State Value")

# plt.title("Critic Value Function")

plt.grid(True)

plt.savefig(OUTPUT_DIR / "water_ppo_overflow_critic_value_function.pdf", format="pdf", dpi=300)

plt.show()

# fault_proximity = ( ( np.exp(values)-np.exp(np.min(values)) ) / ( np.exp(np.max(values))-np.exp(np.min(values)) ) )

fault_proximity = normalize(values)

plt.figure(figsize=(7,5))
plt.plot(states,fault_proximity**10,lw=3)

plt.xlabel("Tank Height", fontsize=12)
plt.ylabel("Fault Proximity", fontsize=12)

plt.grid(True)

plt.savefig(OUTPUT_DIR / "water_ppo_overflow_fault_proximity.pdf", format="pdf", dpi=300)

plt.show()

# DDPG

# DDPG Training

env = WaterTankEnv()
env.reset(seed=SEED)
env.action_space.seed(SEED)
env.observation_space.seed(SEED)

log_path = OUTPUT_DIR / "ddpg_logs"

logger = configure(
    str(log_path),
    ["stdout", "csv", "tensorboard"]
)

# Exploration noise
n_actions = env.action_space.shape[-1]

action_noise = NormalActionNoise(
    mean=np.zeros(n_actions),
    sigma=0.02*np.ones(n_actions)
)

policy_kwargs = dict(
    activation_fn=nn.ReLU,
    net_arch=dict(
        pi=[32, 32],
        qf=[64, 64]
    )
)

ddpg_model = DDPG(
    "MlpPolicy",
    env,

    seed=SEED,

    learning_rate=3e-4,

    buffer_size=50000,

    learning_starts=1000,

    batch_size=128,

    gamma=0.995,

    tau=0.005,

    train_freq=1,

    gradient_steps=1,

    action_noise=action_noise,

    policy_kwargs=policy_kwargs,

    verbose=1
)

ddpg_model.set_logger(logger)

ddpg_model.learn(
    total_timesteps=150_000,
    progress_bar=True
)

ddpg_model.save(str(OUTPUT_DIR / "ddpg_tank"))

# DDPG Learned Policy Simulation

heights, actions = run_policy(ddpg_model)

plt.figure(figsize=(8,4))
plt.plot(heights, marker='o')
plt.axhline(
    1.0,
    linestyle='--',
    label='Overflow'
)
plt.axhline(
    0.,
    linestyle='--',
    label='Underflow'
)
plt.xlabel("Time Step", fontsize=12)
plt.ylabel("Tank Height", fontsize=12)
plt.grid()

plt.savefig(OUTPUT_DIR / "water_ddpg_overflow_simulation.pdf", format="pdf", dpi=300)


plt.show()

# DDPG Learned Policy

states = np.linspace(0,1,200)

actions = []

for h in states:

    a, _ = ddpg_model.predict(
        np.array([h], dtype=np.float32),
        deterministic=True
    )

    actions.append(a[0])

plt.figure(figsize=(8,4))
plt.plot(states, actions)

plt.xlabel("Tank Height")
plt.ylabel("Control Action")
plt.title("Learned DDPG Policy")
plt.grid()
plt.show()

# DDPG Learned Q-value

critic = ddpg_model.critic

heights = np.linspace(0.0, 1.0, 100)
actions = np.linspace(-0.1, 0.1, 100)

Q = np.zeros((len(actions), len(heights)))

critic.eval()

with torch.no_grad():

    for i, a in enumerate(actions):

        action = torch.tensor([[a]], dtype=torch.float32, device=ddpg_model.device)

        for j, h in enumerate(heights):

            state = torch.tensor([[h]], dtype=torch.float32, device=ddpg_model.device)

            q = critic(state, action)

            # critic() returns a tuple/list of Q-values
            if isinstance(q, (tuple, list)):
                q = q[0]

            Q[i, j] = q.item()

plt.figure(figsize=(9,6))

im = plt.imshow(
    Q,
    extent=[0, 1, -0.1, 0.1],
    origin="lower",
    aspect="auto",
    cmap="viridis"
)

plt.xlabel("Tank Height")
plt.ylabel("RL Action")
plt.title("Learned DDPG Critic $Q(h,a)$")

plt.colorbar(im, label="Q-value")

plt.tight_layout()
plt.show()

# Normalize
fault_proximity = normalize(Q)

# Nonlinear emphasis
fault_proximity = fault_proximity**5

# Grid
heights = np.linspace(0, 1, Q.shape[1])
actions = np.linspace(-0.1, 0.1, Q.shape[0])

H, A = np.meshgrid(heights, actions)

plt.figure(figsize=(9,6))

im = plt.imshow(
    fault_proximity,
    extent=[0, 1, -0.1, 0.1],
    origin="lower",
    aspect="auto",
    cmap="viridis"
)

# Overlay contours
contours = plt.contour(
    H,
    A,
    fault_proximity,
    levels=12,          # Number of contour levels
    colors="white",     # Contour color
    linewidths=0.8
)

# Optional contour labels
plt.clabel(
    contours,
    inline=True,
    fontsize=12,
    fmt="%.2f"
)

plt.xlabel("Water Height (normalized, m)", fontsize=12)
plt.ylabel("RL Action: Water In-flow (normalized, $m^3$/s)", fontsize=12)

plt.colorbar(im)

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "water_ddpg_overflow_fault_proximity_heatmap.pdf", format="pdf", dpi=300)

plt.show()
