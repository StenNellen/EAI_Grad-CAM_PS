# Stage 3: Run explainers and evaluate against manual labels

# This stage computes Grad-CAM and perturbation saliency for each saved frame
# It scores them using hit-rate metrics and exports report-focused visualizations

import csv
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from evaluation import HitRateMetric
from dqn_runtime import load_model_and_env
from explainers import GradCamExplainer, PerturbationExplainer
from viz import draw_boxes, make_panel, overlay_heatmap, save_image

BoundingBox = tuple[int, int, int, int]

DATA_DIR = Path("dataset")
OUTPUT_DIR = Path("outputs_stage3")
EXPORT_IMAGES = 15
IMAGES_PER_GROUP = 5
HUMAN_OVERLAY_ALPHA = 0.45


def select_image_groups(rows: list[dict[str, float]], k: int):
    """Select the top-k frames for each report category

    Args:
        rows (list[dict[str, float]]): Per-frame metric rows
        k (int): Number of frames to keep per group

    Returns:
        dict[str, list[tuple[int, float]]]: Mapping from group name to ranked frame-score pairs
    """
    # Use the mean of both explainer scores for the overall rank
    overall = [
        0.5 * (float(row["grad_combined"]) + float(row["pert_combined"]))
        for row in rows
    ]

    # Select top-k best and worst frames based on overall score
    groups: dict[str, list[tuple[int, float]]] = {
        "top5_best_overall": [(idx, overall[idx]) for idx in sorted(range(len(rows)), key=lambda i: overall[i], reverse=True)[:k]],
        "top5_worst_overall": [(idx, overall[idx]) for idx in sorted(range(len(rows)), key=lambda i: overall[i], reverse=False)[:k]]}

    # Also keep frames where the two methods disagree the most
    disagreement = sorted(range(len(rows)), key=lambda i:
                          abs(float(rows[i]["pert_combined"]) - float(rows[i]["grad_combined"])), reverse=True)
    groups["top5_method_disagreement"] = [
        (idx, abs(float(rows[idx]["pert_combined"]) - float(rows[idx]["grad_combined"]))) for idx in disagreement[:k]]
    return groups


def distribution(values: list[float]):
    """Compute distribution statistics for values

    Args:
        values (list[float]): Numeric values

    Returns:
        dict[str, float]: Dictionary of summary statistics
    """
    # Return zeros for all stats if the list is empty
    if not values:
        return {
            "count": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p10": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "max": 0.0,
        }

    # Compute stats using numpy
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": float(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(arr.max()),
    }


def threshold_rates(values: list[float], thresholds: list[float]):
    """Compute fraction of values above each threshold

    Args:
        values (list[float]): Numeric values
        thresholds (list[float]): Threshold values to evaluate

    Returns:
        dict[str, float]: Mapping of threshold labels to rates
    """
    # Return zeros for all thresholds if the list is empty
    if not values:
        return {f"ge_{t:.2f}": 0.0 for t in thresholds}

    # Compute rates using numpy
    arr = np.asarray(values, dtype=np.float64)
    return {f"ge_{t:.2f}": float(np.mean(arr >= t)) for t in thresholds}


def build_extended_stats(rows: list[dict[str, float]]):
    """Build distribution and threshold stats over all metrics

    Args:
        rows (list[dict[str, float]]): Per-frame metric rows

    Returns:
        dict[str, dict[str, float]]: Extended statistics for combined and disagreement metrics
    """
    # Extract combined scores and disagreement for all frames
    grad_combined = [float(r["grad_combined"]) for r in rows]
    pert_combined = [float(r["pert_combined"]) for r in rows]
    overall = [0.5 * (g + p) for g, p in zip(grad_combined, pert_combined)]
    disagreement = [abs(p - g) for g, p in zip(grad_combined, pert_combined)]

    # Compute distribution and threshold stats for each metric
    return {
        "grad_combined_distribution": distribution(grad_combined),
        "pert_combined_distribution": distribution(pert_combined),
        "overall_distribution": distribution(overall),
        "disagreement_distribution": distribution(disagreement),
        "grad_combined_threshold_rates": threshold_rates(grad_combined, [0.01, 0.02, 0.05, 0.10]),
        "pert_combined_threshold_rates": threshold_rates(pert_combined, [0.01, 0.02, 0.05, 0.10]),
        "overall_threshold_rates": threshold_rates(overall, [0.01, 0.02, 0.05, 0.10]),
    }


def scale_boxes(boxes: dict[str, Optional[BoundingBox]], src_h: int, src_w: int, dst_h: int, dst_w: int):
    """Scale boxes from one resolution to another

    Args:
        boxes (dict[str, Optional[BoundingBox]]): Object boxes on source resolution
        src_h (int): Source image height
        src_w (int): Source image width
        dst_h (int): Destination image height
        dst_w (int): Destination image width

    Returns:
        dict[str, Optional[BoundingBox]]: Scaled boxes clipped to destination bounds
    """
    # Scale factors for width and height
    sx = dst_w / max(1, src_w)
    sy = dst_h / max(1, src_h)

    # Scale and clip each box, keeping None for missing boxes
    scaled: dict[str, Optional[BoundingBox]] = {"ball": None, "paddle": None}
    for key in ("ball", "paddle"):
        box = boxes.get(key)
        if box is None:
            continue
        x, y, w, h = box
        x2 = int(round(x * sx))
        y2 = int(round(y * sy))
        w2 = max(1, int(round(w * sx)))
        h2 = max(1, int(round(h * sy)))
        x2 = max(0, min(x2, dst_w - 1))
        y2 = max(0, min(y2, dst_h - 1))
        w2 = max(1, min(w2, dst_w - x2))
        h2 = max(1, min(h2, dst_h - y2))
        scaled[key] = (x2, y2, w2, h2)
    return scaled


def load_labels(labels_path: Path):
    """Load manual labels from CSV file

    Args:
        labels_path (Path): Path to manual labels CSV

    Returns:
        dict[int, dict[str, Optional[BoundingBox]]]: Mapping from frame index to object boxes
    """
    # Read CSV and parse boxes for each frame, keeping None for missing boxes
    labels: dict[int, dict[str, Optional[BoundingBox]]] = {}
    with labels_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame = int(row["frame"])
            labels[frame] = {
                "ball": parse_box(row, "ball"),
                "paddle": parse_box(row, "paddle"),
            }
    return labels


def parse_box(row: dict[str, str], prefix: str):
    """Extract bounding box from CSV row

    Args:
        row (dict[str, str]): CSV row values
        prefix (str): Field prefix, for example ball or paddle

    Returns:
        Optional[BoundingBox]: Parsed bounding box or None when values are empty
    """
    x = row.get(f"{prefix}_x", "")
    y = row.get(f"{prefix}_y", "")
    w = row.get(f"{prefix}_w", "")
    h = row.get(f"{prefix}_h", "")
    if x == "" or y == "" or w == "" or h == "":
        return None
    return (int(x), int(y), int(w), int(h))


def aggregate(rows: list[dict[str, float]]):
    """Compute mean metrics for the summary

    Args:
        rows (list[dict[str, float]]): Per-frame metric rows

    Returns:
        dict[str, float]: Dictionary with aggregate means
    """
    # Helper to compute mean of a specific metric key across all rows
    def mean_of(key: str):
        return float(np.mean([row[key] for row in rows]))

    # Compute mean values for important metrics to include in the summary
    return {
        "num_frames": float(len(rows)),
        "grad_ball_mean": mean_of("grad_ball"),
        "grad_paddle_mean": mean_of("grad_paddle"),
        "grad_combined_mean": mean_of("grad_combined"),
        "pert_ball_mean": mean_of("pert_ball"),
        "pert_paddle_mean": mean_of("pert_paddle"),
        "pert_combined_mean": mean_of("pert_combined"),
        "labeled_ball_rate": mean_of("has_ball"),
        "labeled_paddle_rate": mean_of("has_paddle"),
    }


if __name__ == "__main__":
    # Setup input and output paths
    labels_path = DATA_DIR / "manual_labels.csv"
    rollout_path = DATA_DIR / "rollout_data.npz"
    frames_dir = DATA_DIR / "frames_84"
    human_frames_dir = DATA_DIR / "frames_render"
    out_dir = OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load labels and rollout data
    labels = load_labels(labels_path)
    rollout = np.load(rollout_path)
    obs_all = rollout["obs"]
    rollout_actions = rollout["actions"]

    # Load pretrained model and environment
    model, env = load_model_and_env(render_mode="human")
    env.close()

    # Initialize explainers and metric
    gradcam = GradCamExplainer()
    perturb = PerturbationExplainer()
    metric = HitRateMetric()

    # Per-frame metrics and saliency maps
    rows: list[dict[str, float]] = []
    grad_maps: list[np.ndarray] = []
    pert_maps: list[np.ndarray] = []
    boxes_all: list[dict[str, Optional[BoundingBox]]] = []

    # Go over each frame
    for i in range(len(obs_all)):

        # Extract data for this frame
        obs_chw = obs_all[i]
        action_int = int(rollout_actions[i])
        box_dict = labels.get(i, {"ball": None, "paddle": None})

        # Generate explanations
        grad_hm = gradcam.explain(model, obs_chw, action_int)
        pert_hm = perturb.explain(model, obs_chw, action_int)

        # Compute hit-rate metrics for both explainers
        grad_scores = metric.compute(grad_hm, box_dict)
        pert_scores = metric.compute(pert_hm, box_dict)

        # Store maps, boxes, and metrics for this frame
        grad_maps.append(grad_hm)
        pert_maps.append(pert_hm)
        boxes_all.append(box_dict)

        rows.append(
            {
                "frame": i,
                "action": action_int,
                "grad_ball": grad_scores["ball"],
                "grad_paddle": grad_scores["paddle"],
                "grad_combined": grad_scores["combined"],
                "pert_ball": pert_scores["ball"],
                "pert_paddle": pert_scores["paddle"],
                "pert_combined": pert_scores["combined"],
                "has_ball": float(box_dict["ball"] is not None),
                "has_paddle": float(box_dict["paddle"] is not None),
            }
        )

    # Export selected report images for both 84x84 and human-rendered views
    report_dir = out_dir / "report_images"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_human_dir = out_dir / "report_images_human"
    report_human_dir.mkdir(parents=True, exist_ok=True)

    # Select top-k frames for each report group based on combined scores and method disagreement
    groups = select_image_groups(rows, IMAGES_PER_GROUP)
    manifest_rows: list[dict[str, str]] = []
    total_saved = 0
    total_saved_human = 0

    # Iterate over the groups
    for group_name, ranked in groups.items():
        group_dir = report_dir / group_name
        group_dir.mkdir(parents=True, exist_ok=True)
        human_group_dir = report_human_dir / group_name
        human_group_dir.mkdir(parents=True, exist_ok=True)

        # Go over ranked frames for this group
        for rank, (idx, score) in enumerate(ranked, start=1):
            if total_saved >= EXPORT_IMAGES:
                break

            # Load the original 84x84 frame for visualization
            frame_path = frames_dir / f"frame_{idx:04d}.png"
            frame_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            frame_rgb = cv2.cvtColor(
                frame_bgr, cv2.COLOR_BGR2RGB)  # type: ignore

            # Draw boxes and overlays for the 84x84 view
            boxed = draw_boxes(frame_rgb, boxes_all[idx])
            grad_rgb = overlay_heatmap(frame_rgb, grad_maps[idx])
            pert_rgb = overlay_heatmap(frame_rgb, pert_maps[idx])
            panel = make_panel(frame_rgb, grad_rgb, pert_rgb, boxed)

            # Save the panel image for this frame and group
            image_name = f"rank_{rank:02d}_frame_{idx:03d}.png"
            save_image(group_dir / image_name, panel)
            total_saved += 1

            # Scale boxes for human-rendered frame resolution
            human_frame_path = human_frames_dir / f"frame_{idx:04d}.png"
            human_frame_bgr = cv2.imread(
                str(human_frame_path), cv2.IMREAD_COLOR)
            human_rgb = cv2.cvtColor(
                human_frame_bgr, cv2.COLOR_BGR2RGB)  # type: ignore
            hh, hw = human_rgb.shape[:2]
            scaled_boxes = scale_boxes(
                boxes_all[idx], src_h=84, src_w=84, dst_h=hh, dst_w=hw)

            # Draw boxes and overlays for the human-rendered view
            human_boxed = draw_boxes(human_rgb, scaled_boxes)
            human_grad_rgb = overlay_heatmap(
                human_rgb, grad_maps[idx], alpha=HUMAN_OVERLAY_ALPHA)
            human_pert_rgb = overlay_heatmap(
                human_rgb, pert_maps[idx], alpha=HUMAN_OVERLAY_ALPHA)
            human_panel = make_panel(
                human_rgb, human_grad_rgb, human_pert_rgb, human_boxed)
            save_image(human_group_dir / image_name, human_panel)
            total_saved_human += 1

            # Save metadata for this frame
            row = rows[idx]
            manifest_rows.append(
                {
                    "group": group_name,
                    "rank": str(rank),
                    "frame": str(idx),
                    "score": f"{score:.8f}",
                    "grad_combined": f"{row['grad_combined']:.8f}",
                    "pert_combined": f"{row['pert_combined']:.8f}",
                    "overall_combined": f"{0.5 * (float(row['grad_combined']) + float(row['pert_combined'])):.8f}",
                    "method_disagreement": f"{abs(float(row['pert_combined']) - float(row['grad_combined'])):.8f}",
                    "grad_ball": f"{row['grad_ball']:.8f}",
                    "grad_paddle": f"{row['grad_paddle']:.8f}",
                    "pert_ball": f"{row['pert_ball']:.8f}",
                    "pert_paddle": f"{row['pert_paddle']:.8f}",
                }
            )
        if total_saved >= EXPORT_IMAGES:
            break

    # Write metrics for all frames
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Write summary and statistics
    summary = aggregate(rows)
    summary["saved_report_images"] = float(total_saved)
    summary["saved_human_report_images"] = float(total_saved_human)
    summary["report_groups_count"] = float(len(groups))
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with (out_dir / "report_groups.json").open("w", encoding="utf-8") as f:
        json.dump({"groups": list(groups.keys())}, f, indent=2)

    with (out_dir / "report_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["group", "rank", "frame", "score", "grad_combined", "pert_combined",
                      "overall_combined", "method_disagreement", "grad_ball", "grad_paddle", "pert_ball", "pert_paddle"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    extended_stats = build_extended_stats(rows)
    with (out_dir / "stats_distribution.json").open("w", encoding="utf-8") as f:
        json.dump(extended_stats, f, indent=2)

    exported_indices = sorted({int(row["frame"]) for row in manifest_rows})

    # Compare exported frames to full dataset
    exported_rows = [rows[i] for i in exported_indices]
    exported_stats = build_extended_stats(exported_rows)
    with (out_dir / "stats_exported_images.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "num_exported_unique_frames": float(len(exported_indices)),
                "stats": exported_stats,
            },
            f,
            indent=2,
        )

    print(f"Stage 3 finished. Results in: {out_dir}")
