"""Stage 1.7: integrated camera pipeline (acquisition -> calibration -> sync/rectification
-> optional filtering, features, BEV).

Keep in one folder: acquisition.py, preprocessnew.py, features.py, stereo.py, pipeline.py
Keys in the window: q = quit

  python pipeline.py --source "campus videos\\morning.mp4" --masks --features orb
  python pipeline.py --source http://PHONE_IP:8080/video --features orb
  python pipeline.py --source LA.jpeg --right RA.jpeg --rig stereo_output\\Bottle_5tiles_A.npz
  python pipeline.py --source clip.mp4 --horizon 700 --cam-height 150      (road BEV)

Reusable from Python:  cam = Calibrator(); clean_frame = cam.undistort(image)
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from acquisition import Frame, VideoSource
from features import match_features, shrink
from preprocessnew import denoise, overlay, process_frame
from stereo import CAL_DIST, CAL_K

CAL_SIZE = (4096, 3072)
IMAGES = {".jpg", ".jpeg", ".png"}


class Calibrator:
    """Adapts the 1.4 calibration (4:3 landscape photos) to the frame size in use.
    For portrait or 16:9 video this is an APPROXIMATION: it assumes the video is a
    centre crop of the photo view (no extra zoom or stabilisation crop)."""

    def __init__(self):
        self.cache = {}

    def intrinsics(self, w, h):
        K, D, (cw, ch) = CAL_K.copy(), CAL_DIST.copy(), CAL_SIZE
        if h > w:                                   # portrait: rotate the calibration 90 deg
            K = np.array([[K[1, 1], 0, ch - K[1, 2]], [0, K[0, 0], K[0, 2]], [0, 0, 1.0]])
            D[2], D[3] = CAL_DIST[3], -CAL_DIST[2]
            cw, ch = ch, cw
        s = max(w / cw, h / ch)                     # scale, then centre crop
        K[:2] *= s
        K[0, 2] -= (cw * s - w) / 2
        K[1, 2] -= (ch * s - h) / 2
        return K, D

    def undistort(self, img):
        size = (img.shape[1], img.shape[0])
        if size not in self.cache:
            K, D = self.intrinsics(*size)
            self.cache[size] = cv2.initUndistortRectifyMap(K, D, None, K, size, cv2.CV_32FC1)
        return cv2.remap(img, *self.cache[size], cv2.INTER_LINEAR)


class Rectifier:
    """Rectifies a left/right pair with a .npz saved by stereo.py."""

    def __init__(self, path):
        self.z, self.maps = np.load(path), None

    def __call__(self, left, right):
        z = self.z
        w = 1280
        left, right = (cv2.resize(i, (w, round(i.shape[0] * w / i.shape[1])),
                                  interpolation=cv2.INTER_AREA) for i in (left, right))
        if self.maps is None:
            size = (w, left.shape[0])
            self.maps = [cv2.initUndistortRectifyMap(z["K"], z["dist"], z[r], z[p], size,
                                                     cv2.CV_32FC1) for r, p in (("R1", "P1"), ("R2", "P2"))]
        return [cv2.remap(i, *m, cv2.INTER_LINEAR) for i, m in zip((left, right), self.maps)]


def frames(source, camera_id):
    """Frames with id, timestamp and camera id from an image, video file or live feed."""
    if Path(source).suffix.lower() in IMAGES:
        img = cv2.imread(source)
        if img is None:
            raise SystemExit(f"Cannot read {source}")
        yield Frame(0, 0.0, camera_id, img)
        return
    src, t0 = VideoSource(source, camera_id), time.monotonic()
    try:
        while True:
            f = src.read()
            if f is None:
                if src.is_live and src.consecutive_fails < 30:
                    continue
                return
            if src.is_live:
                f.timestamp = time.monotonic()      # common clock for both cameras
            yield f
    finally:
        src.release()


def synchronized(left, right, tol):
    """Pair frames whose timestamps differ by at most tol seconds; drop the others."""
    l, r = next(left, None), next(right, None)
    while l is not None and r is not None:
        dt = l.timestamp - r.timestamp
        if abs(dt) <= tol:
            yield l, r, dt
            l, r = next(left, None), next(right, None)
        elif dt < 0:
            l = next(left, None)
        else:
            r = next(right, None)


def ground_homography(K, height, horizon_row):
    """Image -> flat ground (cm) from camera height and the row of the horizon."""
    th = np.arctan((K[1, 2] - horizon_row) / K[1, 1])      # positive = looking down
    s, c = np.sin(th), np.cos(th)
    return np.array([[height, 0, 0], [0, -height * s, height * c], [0, c, s]]) @ np.linalg.inv(K)


def bird_view(img, H, camera_xy, side, ahead, ppc):
    """side/ahead in cm, ppc = output pixels per cm. Camera at bottom centre."""
    M = np.array([[ppc, 0, (side - camera_xy[0]) * ppc],
                  [0, -ppc, (ahead + camera_xy[1]) * ppc], [0, 0, 1]])
    out = cv2.warpPerspective(img, M @ H, (int(2 * side * ppc), int(ahead * ppc)))
    for y in range(int(ahead) // 5, int(ahead), int(ahead) // 5):
        v = int((ahead - y) * ppc)
        cv2.line(out, (0, v), (out.shape[1], v), (0, 255, 255), 1)
        cv2.putText(out, f"{y / 100:.1f} m", (4, v - 3), 0, 0.45, (0, 255, 255), 1)
    return out


def fit_height(img, h):
    return cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h))


def main():
    ap = argparse.ArgumentParser(description="Stage 1.7 integrated camera pipeline")
    ap.add_argument("--source", required=True, help="image, video, webcam number or stream URL")
    ap.add_argument("--right", help="second camera (same kinds as --source)")
    ap.add_argument("--rig", help=".npz from stereo.py, needed with --right")
    ap.add_argument("--sync-ms", type=float, default=20)
    ap.add_argument("--filter", choices=["gaussian", "median", "bilateral"])
    ap.add_argument("--masks", action="store_true", help="lane/cone overlay from 1.2")
    ap.add_argument("--features", choices=["orb", "sift"], help="match consecutive frames")
    ap.add_argument("--bev-file", help=".npz from bev.py (same camera position only)")
    ap.add_argument("--horizon", type=float, help="horizon row in the processed frame (road BEV)")
    ap.add_argument("--cam-height", type=float, help="camera height in cm (road BEV)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--out", default="pipeline_output")
    a = ap.parse_args()
    if a.right and not a.rig:
        ap.error("--right needs --rig")
    if a.right and (a.bev_file or a.horizon is not None):
        ap.error("BEV is only supported with one camera")
    if (a.horizon is None) != (a.cam_height is None):
        ap.error("give --horizon and --cam-height together")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    cal = Calibrator()
    rect = Rectifier(a.rig) if a.right else None
    bev_data = np.load(a.bev_file) if a.bev_file else None
    if a.right:
        stream = synchronized(frames(a.source, "left"), frames(a.right, "right"), a.sync_ms / 1000)
    else:
        stream = ((f, None, 0.0) for f in frames(a.source, "cam0"))

    rows, prev, writer, size, written = [], None, None, None, 0
    last_t, steps, first_t = None, [], None
    for n, (f, g, skew) in enumerate(stream):
        t0 = time.perf_counter()
        first_t = f.timestamp if first_t is None else first_t
        missing = 0
        if last_t is not None:
            dt = f.timestamp - last_t
            steps = (steps + [dt])[-100:]
            typical = np.median(steps)               # median frame interval
            missing = int(round(dt / typical)) - 1 if typical > 0 and dt > 1.5 * typical else 0
        last_t = f.timestamp

        if rect:
            img, other = rect(f.image, g.image)
        else:
            raw = f.image
            if bev_data is not None:             # bev.py works on 1280-wide images
                raw = cv2.resize(raw, (1280, round(raw.shape[0] * 1280 / raw.shape[1])))
            else:
                raw = shrink(raw)
            img, other = cal.undistort(raw), None
        work = denoise(img, a.filter) if a.filter else img
        shown = overlay(work, process_frame(work, a.filter or "none")) if a.masks else work.copy()

        matches = inliers = ""
        if a.features:
            gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
            if prev is not None:
                r = match_features(a.features, prev, gray)
                matches, inliers = len(r["good"]), len(r["inliers"])
                for m in r["inliers"][:200]:
                    p, q = r["k1"][m.queryIdx].pt, r["k2"][m.trainIdx].pt
                    cv2.line(shown, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), (0, 255, 0), 1)
                    cv2.circle(shown, (int(q[0]), int(q[1])), 2, (0, 255, 0), -1)
            prev = gray

        panels = [shown]
        if other is not None:
            panels.append(other)
        if bev_data is not None:
            panels.append(bird_view(work, bev_data["H"], bev_data["camera_cm"][:2], 250, 600, 1.0))
        elif a.horizon is not None:
            K, _ = cal.intrinsics(img.shape[1], img.shape[0])
            H = ground_homography(K, a.cam_height, a.horizon)
            panels.append(bird_view(work, H, (0, 0), 800, 3000, 0.25))
        view = np.hstack([fit_height(p, 720) for p in panels])
        ms = (time.perf_counter() - t0) * 1000
        stamp = f.timestamp - first_t
        cv2.putText(view, f"id {f.frame_id}  t={stamp:.2f}s  {ms:.0f} ms", (10, 25), 0, 0.7, (0, 255, 255), 2)

        rows.append([f.frame_id, f"{stamp:.4f}", f.camera_id, f"{ms:.1f}", missing,
                     f"{skew * 1000:.1f}" if a.right else "", matches, inliers])
        if size is None:
            size = (view.shape[1], view.shape[0])
            cv2.imwrite(str(out / "first_frame.jpg"), view)
            writer = cv2.VideoWriter(str(out / "result.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
        # repeat or skip frames so that result.mp4 (30 fps) plays at real speed
        while written <= round(stamp * 30):
            writer.write(view)
            written += 1
        if n == 30 or n == 0:
            cv2.imwrite(str(out / "sample_frame.jpg"), view)
        if not a.no_display:
            cv2.imshow("pipeline", fit_height(view, min(720, view.shape[0])))
            if cv2.waitKey(0 if Path(a.source).suffix.lower() in IMAGES else 1) & 0xFF == ord("q"):
                break
        if a.max_frames and n + 1 >= a.max_frames:
            break

    if writer:
        writer.release()
    cv2.destroyAllWindows()
    if not rows:
        raise SystemExit("No frames processed (for stereo: no pairs within --sync-ms)")
    with open(out / "pipeline_log.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_id", "timestamp_s", "camera_id", "process_ms", "missing_before",
                    "sync_skew_ms", "matches", "inliers"])
        w.writerows(rows)
    ms = np.array([float(r[3]) for r in rows])
    print(f"Frames {len(rows)}, missing {sum(r[4] for r in rows)}, "
          f"mean processing {ms.mean():.1f} ms ({1000 / ms.mean():.1f} FPS)")
    print(f"Saved to {out.resolve()}")


if __name__ == "__main__":
    main()
