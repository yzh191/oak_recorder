import csv
import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# --- CONFIGURATION ---
# Change this number (1, 2, 3, etc.) or pass it as a CLI argument: python script.py 2
RECORDING_ID = sys.argv[1] if len(sys.argv) > 1 else "2"

# Depth visualization range in millimeters (fixed range prevents video flickering)
MIN_DEPTH_MM = 0
MAX_DEPTH_MM = 20000  # 20 meters
DEPTH_COLORMAP = cv2.COLORMAP_TURBO  # High-contrast perceptual colormap

BASE_RECORDINGS_DIR = Path(r"./recordings")
OUTPUT_DIR = Path(r"./processed_recordings")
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

OUTPUT_DEPTH_VIDEO_PATH = OUTPUT_DIR / f"annotated_depth_people_{RECORDING_ID}.mp4"
OUTPUT_COLOR_VIDEO_PATH = OUTPUT_DIR / f"annotated_color_people_{RECORDING_ID}.mp4"
OUTPUT_CSV_PATH = OUTPUT_DIR / f"people_detections_{RECORDING_ID}.csv"

# Use Medium model for offline processing (better at 20m small objects)
model = YOLO("yolov8m.pt")

# Custom BoT-SORT config with ReID to keep IDs stable as people approach the camera
CUSTOM_TRACKER_YAML = OUTPUT_DIR / "custom_botsort.yaml"
CUSTOM_TRACKER_YAML.write_text("""
tracker_type: botsort
track_high_thresh: 0.45
track_low_thresh: 0.15
new_track_thresh: 0.65
track_buffer: 120
match_thresh: 0.9
fuse_score: False
gmc_method: sparseOptFlow

with_reid: True
proximity_thresh: 0.4
appearance_thresh: 0.35
model: auto
""")


def get_distance_meters(depth_frame: np.ndarray, box: tuple) -> float | None:
    x1, y1, x2, y2 = map(int, box)
    h, w = depth_frame.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

    box_w, box_h = x2 - x1, y2 - y1
    cx1 = x1 + int(box_w * 0.3)
    cx2 = x2 - int(box_w * 0.3)
    cy1 = y1 + int(box_h * 0.3)
    cy2 = y2 - int(box_h * 0.3)

    roi = depth_frame[cy1:cy2, cx1:cx2]
    if roi.size == 0:
        return None
    if roi.ndim == 3:
        roi = roi[:, :, 0]

    valid_depths = roi[roi > 0]
    if valid_depths.size == 0:
        return None

    median_val = float(np.median(valid_depths))
    return round(median_val / 1000.0, 2)


def depth_to_bgr(depth_frame: np.ndarray) -> np.ndarray:
    """Convert raw depth frame (16-bit mm or 8-bit) into a 3-channel BGR visualization."""
    if depth_frame.ndim == 3:
        depth_2d = depth_frame[:, :, 0]
    else:
        depth_2d = depth_frame

    invalid_mask = depth_2d == 0

    if depth_2d.dtype == np.uint16:
        clipped = np.clip(depth_2d, MIN_DEPTH_MM, MAX_DEPTH_MM)
        # Invert so closer objects are warmer/brighter and distant objects are cooler
        normalized = 255 - ((clipped - MIN_DEPTH_MM) / max(MAX_DEPTH_MM - MIN_DEPTH_MM, 1) * 255.0)
        depth_8u = normalized.astype(np.uint8)
    else:
        depth_8u = depth_2d.astype(np.uint8)

    depth_bgr = cv2.applyColorMap(depth_8u, DEPTH_COLORMAP)
    # Render invalid/missing depth pixels as black
    depth_bgr[invalid_mask] = (0, 0, 0)
    return depth_bgr


def draw_annotation(
    frame: np.ndarray,
    box: tuple,
    label: str,
    box_color: tuple = (255, 255, 255),
) -> None:
    """Draw bounding box and label with a dark background for readability."""
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    text_y = max(text_h + 10, y1 - 8)
    cv2.rectangle(
        frame,
        (x1, text_y - text_h - 6),
        (x1 + text_w + 6, text_y + baseline),
        (0, 0, 0),
        cv2.FILLED,
    )
    cv2.putText(
        frame, label, (x1 + 3, text_y - 2),
        font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA
    )


def main():
    print(f"Processing recording #{RECORDING_ID} into annotated depth & color videos from: {RECORDING_FOLDER}")
    color_cap = cv2.VideoCapture(str(COLOR_VIDEO_PATH))
    depth_cap = cv2.VideoCapture(str(DEPTH_VIDEO_PATH))
    depth_cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)

    fps = color_cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(color_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(color_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_depth_video = cv2.VideoWriter(str(OUTPUT_DEPTH_VIDEO_PATH), fourcc, fps, (width, height))
    out_color_video = cv2.VideoWriter(str(OUTPUT_COLOR_VIDEO_PATH), fourcc, fps, (width, height))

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

            # Build the colormapped depth visualization frame
            depth_vis_frame = depth_to_bgr(depth_frame)

            # Run detection & tracking on the clean RGB frame for accuracy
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

            color_vis_frame = color_frame.copy()

            for r in results:
                if r.boxes is None:
                    continue

                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    track_id = int(box.id[0]) if box.id is not None else -1

                    # Filter out impossible aspect ratios
                    box_w = x2 - x1
                    box_h = y2 - y1
                    if box_h < 35 or (box_w / max(box_h, 1)) > 1.2:
                        continue

                    # Measure distance on the raw depth_frame (before colormapping)
                    dist_m = get_distance_meters(depth_frame, (x1, y1, x2, y2))
                    dist_text = f"{dist_m:.2f}m" if dist_m is not None else "N/A"

                    writer.writerow([
                        frame_idx, timestamp_sec, track_id,
                        round(conf, 3), int(x1), int(y1), int(x2), int(y2),
                        dist_m if dist_m is not None else ""
                    ])

                    label = f"Person #{track_id} ({conf:.2f}) | {dist_text}"
                    draw_annotation(depth_vis_frame, (x1, y1, x2, y2), label, box_color=(255, 255, 255))
                    draw_annotation(color_vis_frame, (x1, y1, x2, y2), label, box_color=(0, 255, 0))

            out_depth_video.write(depth_vis_frame)
            out_color_video.write(color_vis_frame)
            frame_idx += 1

            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx} frames...")

    color_cap.release()
    depth_cap.release()
    out_depth_video.release()
    out_color_video.release()
    CUSTOM_TRACKER_YAML.unlink(missing_ok=True)
    print(f"Done! Saved depth video to {OUTPUT_DEPTH_VIDEO_PATH}")
    print(f"Saved color video to {OUTPUT_COLOR_VIDEO_PATH}")
    print(f"Saved CSV to {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()