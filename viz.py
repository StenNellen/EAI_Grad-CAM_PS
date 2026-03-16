from pathlib import Path
from typing import Optional

import cv2
import numpy as np

BoundingBox = tuple[int, int, int, int]


def overlay_heatmap(frame_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45):
    """Overlay a normalized heatmap on top of an RGB frame

    Args:
        frame_rgb (np.ndarray): Base RGB frame
        heatmap (np.ndarray): Heatmap in range [0, 1]
        alpha (float): Blend factor for the heatmap overlay

    Returns:
        np.ndarray: RGB image with heatmap overlay
    """
    # Ensure the frame is in RGB format and uint8 type for OpenCV processing
    if frame_rgb.ndim == 2:
        frame_rgb = np.repeat(frame_rgb[..., None], 3, axis=2)
    if frame_rgb.dtype != np.uint8:
        frame_rgb = np.asarray(np.clip(frame_rgb, 0, 255), dtype=np.uint8)

    # Resize heatmap to match frame size if needed
    h, w = frame_rgb.shape[:2]
    if heatmap.shape != (h, w):
        heatmap = cv2.resize(heatmap.astype(np.float32),
                             (w, h), interpolation=cv2.INTER_LINEAR)

    # OpenCV Color map needs an 8-bit single-channel image
    heat_u8 = np.asarray(np.clip(heatmap, 0.0, 1.0) * 255, dtype=np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    blended = cv2.addWeighted(frame_bgr, 1.0 - alpha, heat_color, alpha, 0)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


def draw_boxes(frame_rgb: np.ndarray, boxes: dict[str, Optional[BoundingBox]]):
    """Draw ball and paddle bounding boxes on an RGB frame

    Args:
        frame_rgb (np.ndarray): Input RGB frame
        boxes (dict[str, Optional[BoundingBox]]): Optional object boxes keyed by label

    Returns:
        np.ndarray: RGB frame with drawn boxes
    """
    out = frame_rgb.copy()
    for label, color in (("ball", (0, 255, 0)), ("paddle", (255, 255, 0))):
        box = boxes.get(label)
        if box is None:
            continue
        x, y, w, h = box
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 1)
        cv2.putText(out, label, (x, max(0, y - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)
    return out


def make_panel(frame_rgb: np.ndarray, gradcam_rgb: np.ndarray, perturb_rgb: np.ndarray, boxed_rgb: np.ndarray):
    """Make a 2x2 panel image from four RGB views

    Args:
        frame_rgb (np.ndarray): Original frame view
        gradcam_rgb (np.ndarray): Grad-CAM overlay view
        perturb_rgb (np.ndarray): Perturbation overlay view
        boxed_rgb (np.ndarray): Box annotation view

    Returns:
        np.ndarray: Combined RGB panel image
    """
    # Stack the four views into a 2x2 grid for side-by-side comparison
    top = np.concatenate([frame_rgb, boxed_rgb], axis=1)
    bottom = np.concatenate([gradcam_rgb, perturb_rgb], axis=1)
    return np.concatenate([top, bottom], axis=0)


def save_image(path: Path, img_rgb: np.ndarray):
    """Save an RGB image to disk and create parent folders if needed

    Args:
        path (Path): Output image path
        img_rgb (np.ndarray): RGB image array to save
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img_bgr)
