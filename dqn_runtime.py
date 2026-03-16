import os
import subprocess
import sys
import warnings

import ale_py
import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.utils import constant_fn
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage

# Keep SB3 code that still imports gym working with gymnasium
import gymnasium

sys.modules["gym"] = gymnasium
sys.modules["gym.spaces"] = gymnasium.spaces
sys.modules["gym.envs"] = gymnasium.envs


MODEL_DIR = os.path.join("logs", "dqn", "BreakoutNoFrameskip-v4_1")
MODEL_PATH = os.path.join(MODEL_DIR, "BreakoutNoFrameskip-v4.zip")

# Register all Atari environments from ale_py
gym.register_envs(ale_py)


def download_model():
    """Download pretrained Breakout DQN if it is missing"""
    if os.path.exists(MODEL_PATH):
        return

    subprocess.run([sys.executable, "-m", "rl_zoo3.load_from_hub", "--algo", "dqn",
                   "--env", "BreakoutNoFrameskip-v4", "-orga", "sb3", "-f", "logs/"], check=True)


def make_env(render_mode: str = "human"):
    """Create Breakout env with the same Atari wrapper used in training

    Args:
        render_mode (str): Gymnasium render mode

    Returns:
        Wrapped gym environment instance
    """
    env = gym.make("BreakoutNoFrameskip-v4", render_mode=render_mode)
    env = AtariWrapper(env)
    return env


def load_model_and_env(render_mode: str = "human"):
    """Load pretrained DQN and rebuild the wrapped vector env used in training

    Args:
        render_mode (str): Gymnasium render mode for the base env

    Returns:
        tuple: Tuple of loaded DQN model and configured vectorized environment
    """
    download_model()

    # Rebuild the wrapper stack used during training
    env = DummyVecEnv([lambda: make_env(render_mode=render_mode)])
    env = VecFrameStack(env, n_stack=4)
    env = VecTransposeImage(env)

    # Load the model with the correct custom objects and set the environment
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = DQN.load(
            MODEL_PATH,
            custom_objects={
                "observation_space": env.observation_space,
                "action_space": env.action_space,
                "optimize_memory_usage": False,
                "learning_rate": 1e-4,
                "lr_schedule": constant_fn(1e-4),
                "exploration_schedule": constant_fn(0.05),
            },
        )

    # Set the environment for the model
    model.set_env(env)
    return model, env


def obs_to_display_frame(obs: np.ndarray):
    """Convert stacked grayscale observation into an RGB frame

    Args:
        obs (np.ndarray): Observation in shape (4, 84, 84) or batched (1, 4, 84, 84)

    Returns:
        np.ndarray: RGB image with shape (84, 84, 3)
    """
    # Accept either (4, 84, 84) or (1, 4, 84, 84)
    if obs.ndim == 4:
        obs = obs[0]

    # Use only the newest frame from the stack
    latest_gray = obs[-1]
    if latest_gray.dtype != np.uint8:
        latest_gray = np.clip(latest_gray, 0, 255).astype(np.uint8)
    return np.repeat(latest_gray[..., None], 3, axis=2)
