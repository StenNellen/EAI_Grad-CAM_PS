# Stage 2: Manual GUI labeling for ball and paddle bounding boxes

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

BoundingBox = tuple[int, int, int, int]

FRAMES_DIR = Path("dataset/frames_84")
LABELS_PATH = Path("dataset/manual_labels.csv")
DISPLAY_SCALE = 8


@dataclass
class FrameLabel:
    """Stores ball and paddle bounding boxes for one frame

    Args:
        ball (Optional[BoundingBox]): Optional ball bounding box
        paddle (Optional[BoundingBox]): Optional paddle bounding box
    """
    ball: Optional[BoundingBox] = None
    paddle: Optional[BoundingBox] = None


class LabelGui:
    """Interactive OpenCV labeling GUI for frame-by-frame annotation"""

    def __init__(self, frames_dir: Path, labels_path: Path):
        """Initialize labeling session

        Args:
            frames_dir (Path): Directory containing frame images
            labels_path (Path): Output CSV path for annotations

        Raises:
            FileNotFoundError: If no frame image is found
            RuntimeError: If the first image cannot be read
        """
        self.frames_dir = frames_dir
        self.labels_path = labels_path
        self.frame_paths = sorted(frames_dir.glob("frame_*.png"))
        if not self.frame_paths:
            raise FileNotFoundError(f"No frames found in {frames_dir}")

        # Load any existing labels so work can be resumed
        self.labels: dict[int, FrameLabel] = self._load_existing_labels()
        self.idx = 0

        # Track drawing state
        self.current_mode = "ball"
        self.drag_start: Optional[tuple[int, int]] = None
        self.drag_end: Optional[tuple[int, int]] = None
        self.window = "Stage 2 - Manual Labeling"
        self.scale = DISPLAY_SCALE

        # Read the first frame to get dimensions for coordinate mapping
        first_frame = cv2.imread(str(self.frame_paths[0]), cv2.IMREAD_COLOR)
        if first_frame is None:
            raise RuntimeError(f"Could not read image: {self.frame_paths[0]}")
        self.frame_h, self.frame_w = first_frame.shape[:2]

    def _load_existing_labels(self):
        """Load existing labels so labeling can resume

        Returns:
            dict[int, FrameLabel]: Mapping from frame index to saved labels
        """
        if not self.labels_path.exists():
            return {}

        # Load existing labels
        loaded: dict[int, FrameLabel] = {}
        with self.labels_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                frame = int(row["frame"])
                label = FrameLabel()
                label.ball = self._parse_box(row, "ball")
                label.paddle = self._parse_box(row, "paddle")
                loaded[frame] = label
        return loaded

    @staticmethod
    def _parse_box(row: dict[str, str], prefix: str):
        """Parse one bounding box from a CSV row

        Args:
            row (dict[str, str]): CSV row values
            prefix (str): Field prefix, for example ball or paddle

        Returns:
            Optional[BoundingBox]: Parsed bounding box or None when fields are empty
        """
        # Get box fields and return None if any are missing or empty
        x = row.get(f"{prefix}_x", "")
        y = row.get(f"{prefix}_y", "")
        w = row.get(f"{prefix}_w", "")
        h = row.get(f"{prefix}_h", "")
        if x == "" or y == "" or w == "" or h == "":
            return None
        return (int(x), int(y), int(w), int(h))

    def _save_labels(self):
        """Save all current labels to CSV"""
        # Make sure the output folder exists
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)

        # Write all labels to CSV
        with self.labels_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                                    "frame", "ball_x", "ball_y", "ball_w", "ball_h", "paddle_x", "paddle_y", "paddle_w", "paddle_h"])
            writer.writeheader()
            for i in range(len(self.frame_paths)):
                label = self.labels.get(i, FrameLabel())
                row: dict[str, str] = {"frame": str(i)}
                row.update(self._box_to_row("ball", label.ball))
                row.update(self._box_to_row("paddle", label.paddle))
                writer.writerow(row)

    @staticmethod
    def _box_to_row(prefix: str, box: Optional[BoundingBox]):
        """Convert optional box tuple to CSV fields

        Args:
            prefix (str): Field prefix, for example ball or paddle
            box (Optional[BoundingBox]): Optional bounding box tuple

        Returns:
            dict[str, str]: Mapping of CSV fields for the provided box
        """
        if box is None:
            return {f"{prefix}_x": "", f"{prefix}_y": "", f"{prefix}_w": "", f"{prefix}_h": ""}
        x, y, w, h = box
        return {f"{prefix}_x": str(x), f"{prefix}_y": str(y), f"{prefix}_w": str(w), f"{prefix}_h": str(h)}

    def _current_label(self):
        """Get or create label record for active frame index

        Returns:
            FrameLabel: Label record for the current frame
        """
        if self.idx not in self.labels:
            self.labels[self.idx] = FrameLabel()
        return self.labels[self.idx]

    def _set_box(self, box: Optional[BoundingBox]):
        """Set the box for the current mode (ball or paddle)

        Args:
            box (Optional[BoundingBox]): Bounding box to set or None to clear
        """
        label = self._current_label()
        if self.current_mode == "ball":
            label.ball = box
        else:
            label.paddle = box

    def _draw_overlay(self, img: np.ndarray):
        """Render zoomed frame with current labels and status text

        Args:
            img (np.ndarray): Current frame image in BGR format

        Returns:
            np.ndarray: Scaled BGR canvas with overlays
        """
        # Get current labels and prepare a zoomed canvas
        label = self._current_label()
        canvas = cv2.resize(
            img,
            (self.frame_w * self.scale, self.frame_h * self.scale),
            interpolation=cv2.INTER_NEAREST,
        )

        # Draw existing ball and paddle boxes
        for name, box, color in (("ball", label.ball, (0, 255, 0)), ("paddle", label.paddle, (255, 255, 0))):
            if box is None:
                continue

            # Get box coordinates in the original image space and scale them up for drawing on the canvas
            x, y, w, h = box
            x1, y1 = x * self.scale, y * self.scale
            x2, y2 = (x + w) * self.scale, (y + h) * self.scale
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(canvas, name, (x1, max(10, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # Show in-progress drag box if it exists
        if self.drag_start is not None and self.drag_end is not None:
            x1, y1 = self.drag_start
            x2, y2 = self.drag_end
            cv2.rectangle(canvas, (x1 * self.scale, y1 * self.scale),
                          (x2 * self.scale, y2 * self.scale), (0, 165, 255), 2)

        # Draw status text with current frame and mode
        status = f"frame {self.idx + 1}/{len(self.frame_paths)} | mode: {self.current_mode}"
        cv2.putText(canvas, status, (8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return canvas

    def _to_image_coords(self, x: int, y: int):
        """Map mouse coordinates from zoomed canvas to image space

        Args:
            x (int): Mouse x coordinate in canvas space
            y (int): Mouse y coordinate in canvas space

        Returns:
            tuple[int, int]: Pixel coordinate tuple in source image space
        """
        x_img = max(0, min(self.frame_w - 1, x // self.scale))
        y_img = max(0, min(self.frame_h - 1, y // self.scale))
        return x_img, y_img

    def _mouse_cb(self, event: int, x: int, y: int, flags: int, param: object):
        """Handle mouse events for drawing boxes

        Args:
            event (int): OpenCV mouse event id
            x (int): Mouse x position
            y (int): Mouse y position
            flags (int): OpenCV mouse flags
            param (object): Extra callback parameter from OpenCV
        """
        _ = flags
        _ = param
        x_img, y_img = self._to_image_coords(x, y)

        # Store coordinates in image space, not scaled window space
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x_img, y_img)
            self.drag_end = (x_img, y_img)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_end = (x_img, y_img)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            self.drag_end = (x_img, y_img)
            x1, y1 = self.drag_start
            x2, y2 = self.drag_end

            # Store as top-left + size regardless of drag direction
            x_min, x_max = sorted((x1, x2))
            y_min, y_max = sorted((y1, y2))
            w = max(1, x_max - x_min)
            h = max(1, y_max - y_min)
            self._set_box((x_min, y_min, w, h))
            self.drag_start = None
            self.drag_end = None

    def run(self):
        """Run the labeling loop until the user quits

        Raises:
            RuntimeError: If a frame cannot be read during the loop
        """
        # Set up OpenCV window and mouse callback
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, self.frame_w *
                         self.scale + 30, self.frame_h * self.scale + 30)
        cv2.setMouseCallback(self.window, self._mouse_cb)

        print("Controls: n=next | p=prev | b=ball | d=paddle | r=clear mode | c=clear all | s=save | q=quit")

        # Main loop to display frames and handle user input
        while True:

            # Get the current frame image
            frame = cv2.imread(
                str(self.frame_paths[self.idx]), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(
                    f"Could not read image: {self.frame_paths[self.idx]}")

            # Draw overlays and show the image
            shown = self._draw_overlay(frame)
            cv2.imshow(self.window, shown)

            # Wait for user input and handle commands
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue
            if key == ord("q"):
                break
            if key == ord("s"):
                self._save_labels()
                print(f"Saved labels to {self.labels_path}")
                continue
            if key == ord("n"):
                self.idx = min(self.idx + 1, len(self.frame_paths) - 1)
                continue
            if key == ord("p"):
                self.idx = max(self.idx - 1, 0)
                continue
            if key == ord("b"):
                self.current_mode = "ball"
                continue
            if key == ord("d"):
                self.current_mode = "paddle"
                continue
            if key == ord("r"):
                self._set_box(None)
                continue
            if key == ord("c"):
                self.labels[self.idx] = FrameLabel()
                continue

        # Save labels one last time on exit
        self._save_labels()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    gui = LabelGui(frames_dir=FRAMES_DIR, labels_path=LABELS_PATH)
    gui.run()
