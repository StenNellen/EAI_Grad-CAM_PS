from typing import Optional

import numpy as np

BoundingBox = tuple[int, int, int, int]


class HitRateMetric:
    """Measures how much heatmap energy falls inside labeled bounding boxes"""

    def energy_in_box(self, heatmap: np.ndarray, box: Optional[BoundingBox]):
        """Measure fraction of total heatmap energy inside one box

        Args:
            heatmap (np.ndarray): Saliency heatmap for one frame
            box (Optional[BoundingBox]): Bounding box as (x, y, w, h) or None

        Returns:
            float: Fraction of total heatmap energy inside the box
        """
        # Initialize variables
        epsilon = 1e-8
        if box is None:
            return 0.0
        x, y, w, h = box
        total_energy = float(heatmap.sum())

        # Skip division when the map is almost empty
        if total_energy <= epsilon:
            return 0.0
        in_box = float(heatmap[y:y + h, x:x + w].sum())
        return in_box / (total_energy + epsilon)

    def compute(self, heatmap: np.ndarray, boxes: dict[str, Optional[BoundingBox]]):
        """Compute ball, paddle, and combined hit rates for one frame

        Args:
            heatmap (np.ndarray): Saliency heatmap for one frame
            boxes (dict[str, Optional[BoundingBox]]): Frame label boxes keyed by object name

        Returns:
            dict[str, float]: Dictionary with ball, paddle, and combined hit rates
        """
        ball = self.energy_in_box(heatmap, boxes.get("ball"))
        paddle = self.energy_in_box(heatmap, boxes.get("paddle"))
        return {
            "ball": ball,
            "paddle": paddle,
            "combined": ball + paddle,
        }
