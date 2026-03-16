# Stage 1: Generate model-input frames, actions, and renders

import csv
from pathlib import Path

import numpy as np

from dqn_runtime import load_model_and_env, obs_to_display_frame
from viz import save_image

FRAMES = 100
OUTPUT_DIR = Path("dataset")
RANDOM_SEED = 123


if __name__ == "__main__":
    # Prepare output folders
    frames_dir = OUTPUT_DIR / "frames_84"
    frames_dir.mkdir(parents=True, exist_ok=True)

    render_dir = OUTPUT_DIR / "frames_render"
    render_dir.mkdir(parents=True, exist_ok=True)

    # Build model and environment
    model, env = load_model_and_env(render_mode="rgb_array")

    # Seed for reproducibility
    env.seed(RANDOM_SEED)
    obs = env.reset()

    obs_list: list[np.ndarray] = []
    action_list: list[int] = []

    try:
        # Run model and collect frames
        for i in range(FRAMES):
            action, _ = model.predict(obs, deterministic=True)  # type: ignore
            action_int = int(action[0])

            # Save the 84x84 model input
            obs_chw = np.asarray(obs[0], dtype=np.uint8)  # type: ignore
            frame_84 = obs_to_display_frame(obs_chw)

            save_image(frames_dir / f"frame_{i:04d}.png", frame_84)

            # Save the full render for comparison in stage 3
            render = env.envs[0].render()
            if render is not None:
                save_image(render_dir / f"frame_{i:04d}.png", render)

            # Store the raw data for later stages
            obs_list.append(obs_chw)
            action_list.append(action_int)

            obs, _, _, _ = env.step(action)
    finally:
        env.close()

    # Save rollout data for later stages
    np.savez_compressed(
        OUTPUT_DIR / "rollout_data.npz",
        obs=np.stack(obs_list, axis=0),
        actions=np.asarray(action_list, dtype=np.int64),
        seed=np.asarray([RANDOM_SEED], dtype=np.int64),
    )

    # Save frame metadata as CSV
    with (OUTPUT_DIR / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "action", "seed"])
        writer.writeheader()
        for i, action in enumerate(action_list):
            writer.writerow(
                {"frame": i, "action": action, "seed": RANDOM_SEED})

    print(f"Saved {len(action_list)} frames to: {OUTPUT_DIR}")
