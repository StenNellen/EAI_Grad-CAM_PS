# Explainable AI for Breakout 
### *Grad-CAM + Perturbation*

Project to compare explanation methods on a pretrained DQN agent in Atari Breakout.

- Name: **Sten Nellen**
- Student Number: **s1151303**

## What this project does
- Loads a pretrained Breakout DQN model from Stable Baselines 3.
- Generates a dataset containing gameplay frames and action metadata.
- Lets you manually label ball and paddle bounding boxes with a simple GUI.
- Computes Grad-CAM and perturbation heatmaps.
- Evaluates both methods with hit-rate metrics and exports report images.

## Project structure
- `stage1_generate_frames.py` - generate dataset (frames + metadata)
- `stage2_label_frames.py` - manual labeling GUI
- `stage3_xai_analysis.py` - run explainers + evaluation + exports
- `dqn_runtime.py` - model/environment loading and model download
- `explainers.py` - Grad-CAM + perturbation implementations
- `evaluation.py` - hit-rate metric
- `viz.py` - plotting/overlay helpers for report images

## Requirements
This project was written in Python 3.10.4 with required packages listed in `requirements.txt`.

## Run instructions
1. Create a virtual environment and install dependencies.
2. Run the stages in order:
   ```bash
    python stage1_generate_frames.py
    python stage2_label_frames.py
    python stage3_xai_analysis.py
    ```