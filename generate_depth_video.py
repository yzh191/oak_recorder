import csv
import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# --- CONFIGURATION ---
# Change this number (1, 2, 3, etc.) or pass it as a CLI argument: python script.py 2
RECORDING_ID = sys.argv[1] if len(sys.argv) > 1 else "2"

BASE_RECORDINGS_DIR = Path("./recordings").resolve()
OUTPUT_DIR = Path("./processed_recordings").resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RECORDING_FOLDER = BASE_RECORDINGS_DIR / f"{RECORDING_ID}-14442C10C1D1EFD000"
COLOR_VIDEO_PATH = RECORDING_FOLDER / "CAM_A_bitstream.mp4"

if not RECORDING_FOLDER.exists():
    raise FileNotFoundError(f"Recording folder not found: {RECORDING_FOLDER}")

depth_candidates = [
    f for f in RECORDING_FOLDER.iterdir()
    if "depth" in f.name.lower() or "stereo" in f.name.lower()
]
if not depth_candidates:
    raise FileNotFoundError(f"No depth file found in {RECORDING_FOLDER}")
DEPTH_VIDEO_PATH = depth_candidates[0]

OUTPUT_VIDEO_PATH = OUTPUT_DIR / f"annotated_people_{RECORDING_ID}.mp4"
OUTPUT_DEPTH_VIDEO_PATH = OUTPUT_DIR / f"annotated_depth_{RECORDING_ID}.mp4"
OUTPUT_CSV_PATH = OUTPUT_DIR / f"people_detections_{RECORDING_ID}.csv"

# Depth visualization range (millimeters)
MIN_DEPTH_MM = 500     # 0.5m (brightest/warmest)
MAX_DEPTH_MM = 15000   # 15.0m (darkest/coolest)

# ROI Placement Ratios (relative to person bounding box)
# Targets a compact patch on the upper chest/sternum instead of the waist/crotch
ROI_X_MARGIN = 0.38    # Keeps middle 24% horizontally (38% to 62%)
ROI_Y_TOP = 0.18       # Starts 18% down from top of box (below head/chin)
ROI_Y_BOTTOM = 0.40    # Ends 40% down from top of box (upper chest)

# 1. Use Medium or Large model for offline processing (much better at 20m small objects)
model = YOLO("yolov8m.pt")

# Custom BoT-SORT config with ReID to keep IDs stable as people approach the camera
CUSTOM_TRACKER_YAML = OUTPUT_DIR / "custom_botsort.yaml"
CUSTOM_TRACKER_YAML.write_text("""
tracker_type: botsort
track_high_thresh: 0.45     # Primary matching threshold
track_low_thresh: 0.15      # Allows weak detections to keep existing IDs alive
new_track_thresh: 0.65      # Still requires strong confidence to create a NEW ID
track_buffer: 120           # Keep lost person in memory for 4 seconds (at 30 FPS)
match_thresh: 0.9           # More lenient spatial matching as box size grows
fuse_score: False           # Prevent medium confidence from inflating match cost
gmc_method: sparseOptFlow   # Compensates for any camera shake/vibration

# Re-Identification (matches visual appearance, not just box overlap)
with_reid: True
proximity_thresh: 0.4       # Allow appearance matching even if box shifted/grew
appearance_thresh: 0.35     # Cosine distance threshold for visual similarity
model: auto                 # Uses YOLO's native features for ReID with minimal overhead
""")


def colorize_depth_frame(depth_frame: np.ndarray, min_mm: int = MIN_DEPTH_MM, max_mm: int = MAX_DEPTH_MM) -> np.ndarray:
    """Converts a 16-bit millimeter depth frame into a playable 8-bit BGR heatmap."""
    if depth_frame.ndim == 3:
        depth_mm = depth_frame[:, :, 0]
    else:
        depth_mm = depth_frame

    invalid_mask = (depth_mm == 0)
    depth_clipped = np.clip(depth_mm, min_mm, max_mm)
    depth_norm = 255 - ((depth_clipped - min_mm) / (max_mm - min_mm) * 255.0).astype(np.uint8)

    colorized = cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)
    colorized[invalid_mask] = [0, 0, 0]
    return colorized


def get_distance_meters(
    depth_frame: np.ndarray, box: tuple
) -> tuple[float | None, tuple[int, int, int, int]]:
    """Calculates median distance (meters) from a compact upper-chest ROI and returns (dist_m, roi_box)."""
    x1, y1, x2, y2 = map(int, box)
    h, w = depth_frame.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

    box_w, box_h = x2 - x1, y2 - y1
    cx1 = x1 + int(box_w * ROI_X_MARGIN)
    cx2 = x2 - int(box_w * ROI_X_MARGIN)
    cy1 = y1 + int(box_h * ROI_Y_TOP)
    cy2 = y1 + int(box_h * ROI_Y_BOTTOM)

    # Guarantee at least a 2x2 pixel patch for distant/small bounding boxes
    if cx2 <= cx1:
        mid_x = (x1 + x2) // 2
        cx1, cx2 = max(0, mid_x - 1), min(w, mid_x + 1)
    if cy2 <= cy1:
        target_y = y1 + int(box_h * ((ROI_Y_TOP + ROI_Y_BOTTOM) / 2.0))
        cy1, cy2 = max(0, target_y - 1), min(h, target_y + 1)

    roi_box = (cx1, cy1, cx2, cy2)

    roi = depth_frame[cy1:cy2, cx1:cx2]
    if roi.size == 0:
        return None, roi_box
    if roi.ndim == 3:
        roi = roi[:, :, 0]

    valid_depths = roi[roi > 0]
    if valid_depths.size == 0:
        return None, roi_box

    median_val = float(np.median(valid_depths))
    return round(median_val / 1000.0, 2), roi_box


def draw_annotation(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    roi_box: tuple[int, int, int, int],
    label: str
) -> None:
    """Draws the outer detection box (green), inner upper-chest ROI (cyan), and label."""
    x1, y1, x2, y2 = box
    cx1, cy1, cx2, cy2 = roi_box

    # Outer YOLO person bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Compact upper-chest ROI where depth is sampled
    if cx2 > cx1 and cy2 > cy1:
        cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (255, 255, 0), 2)

    cv2.putText(
        frame, label, (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
    )


def main():
    print(f"Processing recording #{RECORDING_ID} from: {RECORDING_FOLDER}")
    color_cap = cv2.VideoCapture(str(COLOR_VIDEO_PATH))
    depth_cap = cv2.VideoCapture(str(DEPTH_VIDEO_PATH))
    depth_cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)

    fps = color_cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(color_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(color_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_video = cv2.VideoWriter(str(OUTPUT_VIDEO_PATH), fourcc, fps, (width, height))
    out_depth_video = cv2.VideoWriter(str(OUTPUT_DEPTH_VIDEO_PATH), fourcc, fps, (width, height))

    with open(OUTPUT_CSV_PATH, mode="w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "frame_idx", "timestamp_sec", "track_id",
            "confidence", "x1", "y1", "x2", "y2", "distance_m"
        ])

        frame_idx = 0
        while True:
            ret_c, color_frame = color_cap.read()
            ret_d, depth_frame = depth_cap.read()
            if not ret_c or not ret_d:
                break

            timestamp_sec = round(frame_idx / fps, 3)

            if depth_frame.shape[:2] != (height, width):
                depth_frame = cv2.resize(depth_frame, (width, height), interpolation=cv2.INTER_NEAREST)

            # Convert raw 16-bit depth to 8-bit BGR heatmap BEFORE drawing annotations
            colorized_depth = colorize_depth_frame(depth_frame)

            results = model.track(
                color_frame,
                classes=[0],
                conf=0.2,
                iou=0.5,
                imgsz=1280,
                tracker=str(CUSTOM_TRACKER_YAML),
                persist=True,
                verbose=False
            )

            for r in results:
                if r.boxes is None:
                    continue

                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    track_id = int(box.id[0]) if box.id is not None else -1

                    # Filter out impossible aspect ratios (e.g., wide horizontal false positives)
                    box_w = x2 - x1
                    box_h = y2 - y1
                    if box_h < 35 or (box_w / max(box_h, 1)) > 1.2:
                        continue

                    # Measure distance and get exact ROI box from the raw 16-bit depth_frame
                    dist_m, roi_box = get_distance_meters(depth_frame, (x1, y1, x2, y2))
                    dist_text = f"{dist_m:.2f}m" if dist_m is not None else "N/A"

                    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
                    writer.writerow([
                        frame_idx, timestamp_sec, track_id,
                        round(conf, 3), ix1, iy1, ix2, iy2,
                        dist_m if dist_m is not None else ""
                    ])

                    label = f"Person #{track_id} ({conf:.2f}) | {dist_text}"
                    bbox = (ix1, iy1, ix2, iy2)

                    # Annotate both the RGB video and the depth heatmap video with outer box + ROI
                    draw_annotation(color_frame, bbox, roi_box, label)
                    draw_annotation(colorized_depth, bbox, roi_box, label)

            out_video.write(color_frame)
            out_depth_video.write(colorized_depth)
            frame_idx += 1

            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx} frames...")

    color_cap.release()
    depth_cap.release()
    out_video.release()
    out_depth_video.release()
    CUSTOM_TRACKER_YAML.unlink(missing_ok=True)
    print(f"Done! Saved annotated RGB video to {OUTPUT_VIDEO_PATH}")
    print(f"Saved annotated depth video to {OUTPUT_DEPTH_VIDEO_PATH}")
    print(f"Saved CSV to {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()