"""
acquisition.py  --  Stage 1.1: image and video acquisition

Reads a video file, a webcam, or a phone stream (IP Webcam / DroidCam URL).
For every frame it keeps: frame_id, timestamp (seconds), camera_id.
It detects missing frames, measures FPS, and can save snapshots
(useful for collecting checkerboard images for calibration).

Examples
--------
  python acquisition.py --source campus_clip1.mp4
  python acquisition.py --source campus_clip1.mp4 --no-display
  python acquisition.py --source 0                          # laptop webcam
  python acquisition.py --source http://192.168.1.5:8080/video   # phone stream
  python acquisition.py --source clip.mp4 --save-dir snaps  # press 's' to save a frame

Keys in the preview window:  q = quit,  s = save the current frame
"""
import argparse
import csv
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Frame:
    frame_id: int
    timestamp: float      # seconds since the start of the video / stream
    camera_id: str
    image: np.ndarray     # BGR image, as OpenCV gives it


class VideoSource:
    """Wraps cv2.VideoCapture and attaches frame_id / timestamp / camera_id."""

    def __init__(self, source, camera_id="cam0"):
        if isinstance(source, str) and source.isdigit():
            source = int(source)                      # "0" -> webcam index 0
        self.camera_id = camera_id
        self.is_live = isinstance(source, int) or str(source).startswith(
            ("http://", "https://", "rtsp://"))
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open source: {source}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.nominal_fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not self.is_live else -1

        self.frame_id = 0
        self.failed_reads = 0          # total failed reads
        self.consecutive_fails = 0
        self._t0 = time.monotonic()

    def read(self):
        """Return a Frame, or None if this read failed."""
        ok, img = self.cap.read()
        if not ok or img is None:
            self.failed_reads += 1
            self.consecutive_fails += 1
            return None
        self.consecutive_fails = 0

        if self.is_live:
            ts = time.monotonic() - self._t0          # arrival time of the frame
        else:
            ts = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if ts <= 0 and self.frame_id > 0 and self.nominal_fps > 0:
                ts = self.frame_id / self.nominal_fps  # fallback if file has no timestamps

        f = Frame(self.frame_id, ts, self.camera_id, img)
        self.frame_id += 1
        return f

    def release(self):
        self.cap.release()


def summarize(timestamps, nominal_fps, failed_reads):
    """Print FPS and missing-frame statistics from a list of timestamps."""
    t = np.asarray(timestamps, dtype=float)
    print("\n=== Acquisition summary ===")
    print(f"Frames read          : {len(t)}")
    print(f"Failed reads         : {failed_reads}")
    if len(t) < 2:
        print("Not enough frames to compute FPS.")
        return
    dt = np.diff(t)
    dt = dt[dt > 0] if np.any(dt > 0) else dt
    median_dt = float(np.median(dt))
    duration = t[-1] - t[0]
    gaps = dt > 1.5 * median_dt                         # a gap bigger than 1.5 frame times
    missing = int(np.sum(np.round(dt[gaps] / median_dt) - 1)) if median_dt > 0 else 0
    print(f"Duration             : {duration:.2f} s")
    print(f"Nominal FPS (file)   : {nominal_fps:.2f}")
    print(f"Measured FPS (mean)  : {(len(t) - 1) / duration:.2f}")
    print(f"Frame time median    : {median_dt * 1000:.2f} ms")
    print(f"Frame time jitter std: {np.std(dt) * 1000:.2f} ms")
    print(f"Largest gap          : {np.max(dt) * 1000:.2f} ms")
    print(f"Gaps detected        : {int(np.sum(gaps))}  (~{missing} missing frames)")


def run(source, camera_id="cam0", display=True, save_dir=None,
        meta_csv="frame_log.csv", max_frames=None):
    src = VideoSource(source, camera_id)
    print(f"Opened {source}: {src.width}x{src.height}, nominal FPS {src.nominal_fps:.2f}, "
          f"{'live stream' if src.is_live else f'file with {src.total_frames} frames'}")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    rows, stamps, snaps = [], [], 0
    t_wall = time.monotonic()

    while True:
        f = src.read()
        if f is None:
            # file: first failure = end of video. live: tolerate short glitches.
            if not src.is_live or src.consecutive_fails >= 30:
                break
            continue

        rows.append((f.frame_id, f"{f.timestamp:.4f}", f.camera_id))
        stamps.append(f.timestamp)

        if display:
            view = f.image.copy()
            scale = 960 / view.shape[1]
            if scale < 1:
                view = cv2.resize(view, None, fx=scale, fy=scale)
            cv2.putText(view, f"id {f.frame_id}  t={f.timestamp:.2f}s  {f.camera_id}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("acquisition", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and save_dir:
                path = os.path.join(save_dir, f"{camera_id}_{f.frame_id:06d}.png")
                cv2.imwrite(path, f.image)             # saves the ORIGINAL frame
                snaps += 1
                print("saved", path)

        if max_frames and f.frame_id + 1 >= max_frames:
            break

    src.release()
    if display:
        cv2.destroyAllWindows()

    with open(meta_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_id", "timestamp_s", "camera_id"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {meta_csv}" + (f", saved {snaps} snapshots" if snaps else ""))

    # for files, the last failed read is just the normal end of the video
    failed = src.failed_reads - (0 if src.is_live else 1)
    summarize(stamps, src.nominal_fps, max(failed, 0))
    if not src.is_live:
        print(f"Processing wall time : {time.monotonic() - t_wall:.2f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 1.1 image/video acquisition")
    ap.add_argument("--source", required=True, help="video path, webcam index, or stream URL")
    ap.add_argument("--camera-id", default="cam0")
    ap.add_argument("--save-dir", default=None, help="folder for snapshots ('s' key)")
    ap.add_argument("--meta-csv", default="frame_log.csv")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-display", action="store_true", help="run without a preview window")
    a = ap.parse_args()
    run(a.source, a.camera_id, not a.no_display, a.save_dir, a.meta_csv, a.max_frames)
