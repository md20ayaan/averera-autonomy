"""
preprocess.py  --  Stage 1.2: image preprocessing

For each sampled frame this module
  * keeps the ORIGINAL frame untouched (saved as PNG)
  * compares Gaussian / median / bilateral filters (time + detail remaining)
  * applies CLAHE contrast enhancement (on the L channel only)
  * makes a road mask  (colour learned from the strip ahead + low texture)
  * makes a lane mask  (thin lines brighter than their surroundings, near the road)
  * makes cone masks   (orange / yellow / blue HSV + morphology + size filter)
  * saves overlays and a log (masks_log.csv) with frame_id and timestamp

Examples
  python preprocess.py --source "campus videos\\clip.mp4" --every 30 --max 20
  python preprocess.py --source some_image_folder
  python preprocess.py --source clip.mp4 --tune        # adjust HSV colours live

Needs acquisition.py in the same folder (Stage 1.1).
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from acquisition import VideoSource

# ---------------------------------------------------------------------------
# HSV colour ranges (OpenCV scale: H 0-179, S 0-255, V 0-255).
# THESE DEPEND ON YOUR LIGHTING. Tune them with --tune on your own footage.
# ---------------------------------------------------------------------------
HSV = {
    "cone_orange": [((4, 120, 100), (20, 255, 255))],
    "cone_yellow": [((21, 100, 120), (34, 255, 255))],
    "cone_blue":   [((100, 120, 50), (125, 255, 255))],
}
OVERLAY_BGR = {"road": (200, 0, 200), "lane": (0, 255, 0), "cone_orange": (0, 140, 255),
               "cone_yellow": (0, 255, 255), "cone_blue": (255, 100, 0)}
HORIZON = 0.56             # road starts below this fraction of the frame height
CONE_ROI_TOP = 0.50        # cones stand on the ground: ignore tree tops and sky
EXTS = {".jpg", ".jpeg", ".png"}


# ------------------------------ building blocks ----------------------------
def in_ranges(hsv, ranges):
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return m


def denoise(img, kind):
    if kind == "gaussian":
        return cv2.GaussianBlur(img, (5, 5), 0)
    if kind == "median":
        return cv2.medianBlur(img, 5)
    if kind == "bilateral":
        return cv2.bilateralFilter(img, 9, 75, 75)
    return img


def clahe_bgr(img, clip=2.0, tiles=8):
    """CLAHE on lightness only, so colours are not distorted."""
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def clean(mask, open_k=3, close_k=7, min_area=0):
    """Morphology: opening removes speckle, closing fills small gaps;
    then drop connected blobs smaller than min_area pixels."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    if min_area:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros_like(mask)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                keep[lab == i] = 255
        mask = keep
    return mask


def road_mask(img):
    """Road = pixels coloured like the strip just ahead of the camera, without
    much texture (rejects grass and leaves), connected to that strip.
    Assumes the bottom centre of the picture is road."""
    h, w = img.shape[:2]
    sw, sh = 360, round(h * 360 / w)                      # small copy: fast
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.bilateralFilter(small, 7, 40, 7)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)

    seed = np.zeros((sh, sw), bool)
    seed[int(sh * 0.78):int(sh * 0.96), int(sw * 0.35):int(sw * 0.65)] = True
    L0, a0, b0 = np.median(lab[seed], axis=0)
    chroma = np.hypot(lab[..., 1] - a0, lab[..., 2] - b0)
    light = lab[..., 0] - L0
    rough = cv2.blur(np.abs(cv2.Laplacian(lab[..., 0], cv2.CV_32F)), (9, 9))

    cand = (chroma < 9) & (light > -60) & (light < 60) & (rough < max(18, 2.5 * np.median(rough[seed])))
    cand[:int(sh * HORIZON)] = False
    cand = cv2.morphologyEx(cand.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    n, lbl = cv2.connectedComponents(cand)
    ids, counts = np.unique(lbl[seed & (cand > 0)], return_counts=True)
    road = np.zeros_like(cand)
    if len(ids):
        road[lbl == ids[counts.argmax()]] = 255
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    # fill holes (patches, stones, painted marks inside the road)
    contours, _ = cv2.findContours(road, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(road, contours, -1, 255, cv2.FILLED)
    return cv2.resize(road, (w, h), interpolation=cv2.INTER_NEAREST)


def lane_mask(img, road):
    """Lane lines = thin strips brighter than what is around them, on or beside
    the road, long and pointing into the distance."""
    h, w = img.shape[:2]
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    k = max(9, w // 40) | 1
    tophat = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    near = cv2.dilate(road, np.ones((1, max(3, w // 20)), np.uint8))
    m = ((tophat > 18) & (near > 0)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if bh >= 0.03 * h and bh >= 0.35 * bw:          # tall enough, not a flat patch
            ys, xs = np.nonzero(lab == i)
            (_, (s1, s2), _) = cv2.minAreaRect(np.c_[xs, ys].astype(np.int32))
            if max(s1, s2) > 6 * max(1, min(s1, s2)):   # straight and thin
                keep[lab == i] = 255
    return keep


def cone_masks(hsv, w, h):
    out = {}
    for name in ("cone_orange", "cone_yellow", "cone_blue"):
        m = in_ranges(hsv, HSV[name])
        m[: int(h * CONE_ROI_TOP)] = 0
        out[name] = clean(m, 3, 7, int(0.0005 * w * h))
    return out


def process_frame(frame, filt="bilateral"):
    """Returns dict with enhanced image and masks. The input frame is never modified."""
    h, w = frame.shape[:2]
    filtered = denoise(frame, filt)
    enhanced = clahe_bgr(filtered)
    hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
    road = road_mask(frame)
    out = {"enhanced": enhanced, "road": road, "lane": lane_mask(filtered, road)}
    out.update(cone_masks(hsv, w, h))
    return out


def overlay(frame, res):
    ov = frame.copy()
    for key, color in OVERLAY_BGR.items():
        m = res[key] > 0
        ov[m] = (0.4 * ov[m] + 0.6 * np.array(color)).astype(np.uint8)
    return ov


# ------------------------------ filter comparison --------------------------
def compare_filters(frame, out_dir):
    """Time and remaining detail of the three denoising filters + a side-by-side sheet."""
    h, w = frame.shape[:2]
    gray0 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    base_sharp = cv2.Laplacian(gray0, cv2.CV_64F).var()
    panels, rows = [], []
    cy, cx = h // 2, w // 2
    ch, cw = min(h, 300) // 2, min(w, 400) // 2
    for kind in ("original", "gaussian", "median", "bilateral"):
        t0 = time.perf_counter()
        for _ in range(5):
            res = denoise(frame, kind) if kind != "original" else frame
        ms = (time.perf_counter() - t0) / 5 * 1000
        sharp = cv2.Laplacian(cv2.cvtColor(res, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        rows.append((kind, ms, 100 * sharp / base_sharp))
        crop = res[cy - ch:cy + ch, cx - cw:cx + cw].copy()
        cv2.putText(crop, f"{kind} {ms:.1f}ms", (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        panels.append(crop)
    cv2.imwrite(str(out_dir / "filter_comparison.png"), np.hstack(panels))
    with open(out_dir / "filter_comparison.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filter", "time_ms", "detail_remaining_percent"])
        wr.writerows([(k, f"{t:.2f}", f"{s:.1f}") for k, t, s in rows])
    print("\nFilter comparison (center crop saved in filter_comparison.png):")
    print("   detail remaining = Laplacian variance vs original; lower = smoother (more noise AND detail removed)")
    for k, t, s in rows:
        print(f"   {k:10s} {t:7.2f} ms   detail remaining {s:6.1f}%")


# ------------------------------ HSV tuner ----------------------------------
def tune(frame):
    """Live HSV tuner. Needs a normal OpenCV window (opencv-python)."""
    win = "tune HSV  (p = print values, q = quit)"
    cv2.namedWindow(win)
    for name, mx, init in [("H low", 179, 0), ("H high", 179, 179), ("S low", 255, 0),
                           ("S high", 255, 255), ("V low", 255, 0), ("V high", 255, 255)]:
        cv2.createTrackbar(name, win, init, mx, lambda v: None)
    hsv = cv2.cvtColor(clahe_bgr(frame), cv2.COLOR_BGR2HSV)
    scale = min(1.0, 700 / frame.shape[1])
    while True:
        g = lambda n: cv2.getTrackbarPos(n, win)
        lo = (g("H low"), g("S low"), g("V low"))
        hi = (g("H high"), g("S high"), g("V high"))
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        view = np.hstack([frame, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)])
        cv2.imshow(win, cv2.resize(view, None, fx=scale, fy=scale))
        k = cv2.waitKey(30) & 0xFF
        if k == ord("p"):
            print(f"(({lo[0]}, {lo[1]}, {lo[2]}), ({hi[0]}, {hi[1]}, {hi[2]}))")
        if k == ord("q"):
            break
    cv2.destroyAllWindows()


# ------------------------------ main ---------------------------------------
def frames_from(source, every, max_frames):
    """Yield (frame_id, timestamp, camera_id, image) for sampled frames."""
    p = Path(source)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
        for i, f in enumerate(files[: max_frames or None]):
            img = cv2.imread(str(f))
            if img is not None:
                yield i, 0.0, f.stem, img
        return
    src = VideoSource(str(p))
    count = 0
    while True:
        fr = src.read()
        if fr is None:
            if src.is_live and src.consecutive_fails < 30:
                continue
            break
        if fr.frame_id % every == 0:
            yield fr.frame_id, fr.timestamp, fr.camera_id, fr.image
            count += 1
            if max_frames and count >= max_frames:
                break
    src.release()


def main():
    ap = argparse.ArgumentParser(description="Stage 1.2 preprocessing")
    ap.add_argument("--source", required=True, help="video file or folder of images")
    ap.add_argument("--out", default="preprocess_output")
    ap.add_argument("--every", type=int, default=30, help="process every Nth video frame")
    ap.add_argument("--max", type=int, default=20, help="max frames to process")
    ap.add_argument("--filter", default="bilateral", choices=["gaussian", "median", "bilateral"])
    ap.add_argument("--tune", action="store_true", help="open the live HSV tuner")
    a = ap.parse_args()

    out = Path(a.out)
    dirs = {k: out / k for k in ("originals", "enhanced", "road_masks", "lane_masks", "cone_masks", "overlays")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    log, first = [], True
    for fid, ts, cam, frame in frames_from(a.source, a.every, a.max):
        if a.tune:
            tune(frame)
            return
        tag = f"{cam}_{fid:06d}"
        cv2.imwrite(str(dirs["originals"] / f"{tag}.png"), frame)     # untouched original
        if first:
            compare_filters(frame, out)
            first = False
        res = process_frame(frame, a.filter)
        cv2.imwrite(str(dirs["enhanced"] / f"{tag}.png"), res["enhanced"])
        cv2.imwrite(str(dirs["road_masks"] / f"{tag}.png"), res["road"])
        cv2.imwrite(str(dirs["lane_masks"] / f"{tag}.png"), res["lane"])
        for c in ("cone_orange", "cone_yellow", "cone_blue"):
            cv2.imwrite(str(dirs["cone_masks"] / f"{tag}_{c}.png"), res[c])
        cv2.imwrite(str(dirs["overlays"] / f"{tag}.jpg"), overlay(frame, res))
        pct = {k: 100.0 * np.count_nonzero(res[k]) / res[k].size
               for k in ("road", "lane", "cone_orange", "cone_yellow", "cone_blue")}
        log.append([fid, f"{ts:.3f}", cam] + [f"{pct[k]:.3f}" for k in pct])
        print(f"frame {fid:6d}  t={ts:7.2f}s  road {pct['road']:.1f}%  lane {pct['lane']:.2f}%  "
              f"orange {pct['cone_orange']:.2f}%  yellow {pct['cone_yellow']:.2f}%  "
              f"blue {pct['cone_blue']:.2f}%")

    with open(out / "masks_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "timestamp_s", "camera_id",
                    "road_pct", "lane_pct", "orange_pct", "yellow_pct", "blue_pct"])
        w.writerows(log)
    print(f"\nProcessed {len(log)} frames. Results in: {out.resolve()}")


if __name__ == "__main__":
    main()