import cv2
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import DQN


class GradCamExplainer:
    """Grad-CAM explainer for DQN Q-value attribution maps"""

    def _get_target_convolution_layer(self, model: DQN):
        """Select the second-to-last convolution layer from the feature extractor

        Args:
            model (DQN): Loaded DQN model

        Returns:
            nn.Module: Target convolution module
        """
        # Gather all convolution layers in the feature extractor
        convolution_layers = [
            module
            for module in model.q_net.features_extractor.modules()
            if isinstance(module, nn.Conv2d)
        ]

        # Use second from the end when possible, otherwise use the last one
        idx = min(2, len(convolution_layers))
        return convolution_layers[-idx]

    def explain(self, model: DQN, obs_chw: np.ndarray, action: int):
        """Generate normalized Grad-CAM heatmap for one observation-action pair

        Args:
            model (DQN): Loaded DQN model
            obs_chw (np.ndarray): Observation stack in CHW format
            action (int): Discrete action index to explain

        Returns:
            np.ndarray: Heatmap in range [0, 1] with spatial size matching input frame

        Raises:
            RuntimeError: If activations or gradients are not captured
        """
        device = model.device
        obs_t = torch.as_tensor(obs_chw[None], device=device).float()

        conv_activations = None
        conv_gradients = None

        # Define hooks to capture activations and gradients from the target convolution layer
        def forward_hook(_, __, output):
            nonlocal conv_activations
            conv_activations = output

        def backward_hook(_, grad_input, grad_output):
            nonlocal conv_gradients
            _ = grad_input
            conv_gradients = grad_output[0]

        # Get activations and gradients from one convolution layer for this single pass
        target_layer = self._get_target_convolution_layer(model)
        handle_fwd = target_layer.register_forward_hook(forward_hook)
        handle_bwd = target_layer.register_full_backward_hook(backward_hook)

        # Compute the score for the target action and backpropagate to get gradients
        try:
            model.q_net.eval()
            model.q_net.zero_grad(set_to_none=True)
            q_values = model.q_net(obs_t)
            score = q_values[0, int(action)] - q_values[0].mean()
            score.backward()
        finally:
            handle_fwd.remove()
            handle_bwd.remove()

        if conv_activations is None or conv_gradients is None:
            raise RuntimeError(
                "Failed to capture activations/gradients for Grad-CAM.")

        # Average the gradients
        weights = conv_gradients.mean(dim=(2, 3), keepdim=True)

        # Compute the weighted sum of activations and apply ReLU
        cam = (weights * conv_activations).sum(dim=1)
        cam = torch.relu(cam)
        cam = cam[0].detach().cpu().numpy()

        # If the map is almost empty, return zeros to avoid noise from normalization
        if float(cam.max()) <= 0.0:
            return np.zeros((obs_chw.shape[-2], obs_chw.shape[-1]), dtype=np.float32)

        # Normalize to 0..1
        cam -= cam.min()
        denom = cam.max() - cam.min() + 1e-8
        cam = cam / denom

        # Resize the map to frame size
        h, w = obs_chw.shape[-2], obs_chw.shape[-1]
        cam_tensor = torch.as_tensor(cam[None, None], dtype=torch.float32)
        cam_resized = torch.nn.functional.interpolate(
            cam_tensor, size=(h, w), mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()
        cam_resized = np.clip(cam_resized, 0.0, 1.0)
        return cam_resized


class PerturbationExplainer:
    """Patch-based perturbation saliency explainer for DQN"""

    @torch.no_grad()
    def explain(self, model: DQN, obs_chw: np.ndarray, action: int):
        """Generate perturbation saliency map for one observation-action pair

        Args:
            model (DQN): Loaded DQN model
            obs_chw (np.ndarray): Observation stack in CHW format
            action (int): Discrete action index to explain

        Returns:
            np.ndarray: Heatmap in range [0, 1] with spatial size matching input frame
        """
        # Define parameters
        patch_size = 4
        stride = 2
        smooth_kernel = 5

        device = model.device
        obs_t = torch.as_tensor(obs_chw[None], device=device).float()
        model.q_net.eval()

        # Start with the original score for this action
        baseline = model.q_net(obs_t)[0, int(action)].item()

        # Prepare empty saliency and overlap maps
        _, _, h, w = obs_t.shape
        saliency = np.zeros((h, w), dtype=np.float32)
        overlap = np.zeros((h, w), dtype=np.float32)

        # Fill masked patch with mean pixel value of each channel
        mean_fill = obs_t.mean(dim=(2, 3), keepdim=True)

        # Go over the image with a sliding window and perturb each patch by replacing it with the mean pixel value
        for y in range(0, h, stride):
            y2 = min(y + patch_size, h)
            for x in range(0, w, stride):
                x2 = min(x + patch_size, w)
                perturbed = obs_t.clone()

                perturbed[:, :, y:y2, x:x2] = mean_fill

                # Compute the drop in Q-value for the target action and accumulate it in the saliency map
                q_val = model.q_net(perturbed)[0, int(action)].item()
                drop = max(0.0, baseline - q_val)
                saliency[y:y2, x:x2] += drop
                overlap[y:y2, x:x2] += 1.0

        # Average the saliency by the number of overlaps to get the mean drop per pixel, and handle near-empty maps
        saliency = saliency / np.maximum(overlap, 1e-8)

        # Smooth the map with a Gaussian filter to reduce noise from patch boundaries
        if smooth_kernel >= 3 and smooth_kernel % 2 == 1:
            saliency = cv2.GaussianBlur(
                saliency, (smooth_kernel, smooth_kernel), 0)

        # If the map is almost empty, return zeros to avoid noise from normalization
        if float(saliency.max() - saliency.min()) <= 1e-8:
            return np.zeros((h, w), dtype=np.float32)

        # Normalize to 0..1 like the Grad-CAM output
        saliency -= saliency.min()
        denom = saliency.max() - saliency.min() + 1e-8
        saliency = saliency / denom
        return np.clip(saliency, 0.0, 1.0)
