"""
calibrate.py  --  Stage 1.4: camera calibration from checkerboard photos

What it does
  1. finds the 9x6 inner corners in every photo in FOLDER
  2. estimates the camera matrix (K) and lens distortion with OpenCV
  3. reports the reprojection error per photo and drops bad photos
  4. saves calibration.npz / calibration.json, a coverage picture and an
     undistortion before/after preview

Before running: measure ONE square of the printed board with a ruler (mm)
and put it in SQUARE_MM below (or pass --square-mm).

  python calibrate.py
  python calibrate.py --folder "C:\\path\\to\\good" --square-mm 24.5
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# ---------------- EDIT THESE ----------------------------------------
DEFAULT_FOLDER = r"C:\Users\neerl\Desktop\New folder\task1\good 3"
DEFAULT_SQUARE_MM = 25.0          # measured side of one printed square (mm)
PATTERN = (9, 6)                  # 10x7 squares = 9x6 inner corners
# --------------------------------------------------------------------

EXTS = {".jpg", ".jpeg", ".png"}
CAL_FLAGS = 0                    # set to cv2.CALIB_FIX_K3 with --fix-k3
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
MAX_ERR_PX = 1.0                  # photos with a larger error are dropped
MIN_IMAGES = 10


def find_pattern(gray, pattern):
    """Try three detectors for one pattern; return (found, corners)."""
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, c = cv2.findChessboardCornersSB(gray, pattern, 0)
        if ok:
            return True, c.astype(np.float32)
    ok, c = cv2.findChessboardCorners(gray, pattern, FLAGS)
    if ok:
        return True, cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), CRIT)
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    ok, c = cv2.findChessboardCorners(small, pattern, FLAGS)
    if ok:
        c = cv2.cornerSubPix(gray, c * 2.0, (11, 11), (-1, -1), CRIT)
        return True, c
    return False, None


def find_corners(gray):
    """Board may lie either way on the table, so try (9,6) and (6,9).
    Returns (found, corners, pattern_used)."""
    for pattern in (PATTERN, PATTERN[::-1]):
        ok, c = find_pattern(gray, pattern)
        if ok:
            return True, c, pattern
    return False, None, None


def heldout_error(items, K, dist, square_mm):
    """Error of photos NOT used in calibration: pose is solved per photo,
    then the reprojection error is measured. An honest check of the model."""
    errs = []
    for _, corners, pattern in items:
        objp = object_points(pattern, square_mm)
        ok, rv, tv = cv2.solvePnP(objp, corners, K, dist)
        proj, _ = cv2.projectPoints(objp, rv, tv, K, dist)
        d = corners.reshape(-1, 2) - proj.reshape(-1, 2)
        errs.append(float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))))
    return np.array(errs)


def object_points(pattern, square_mm):
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    return objp


def read_raw(path):
    """Read the pixel array as stored. Portrait arrays are rotated to landscape:
    this is an exact 90-degree pixel rotation of the same sensor, so the
    camera model still applies. All photos then share one image size."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is not None and img.shape[0] > img.shape[1]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def calibrate(objpoints, imgpoints, size):
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, size, None, None,
                                                     flags=CAL_FLAGS)
    errs = []
    for op, ip, rv, tv in zip(objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, K, dist)
        d = ip.reshape(-1, 2) - proj.reshape(-1, 2)
        errs.append(float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))))
    return rms, K, dist, np.array(errs)


def undistort(img, K, dist):
    """Use this later in the pipeline: undistorted = undistort(frame, K, dist)."""
    return cv2.undistort(img, K, dist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=DEFAULT_FOLDER)
    ap.add_argument("--square-mm", type=float, default=DEFAULT_SQUARE_MM)
    ap.add_argument("--select", type=int, default=0,
                    help="calibrate on the N lowest-error photos; test on the rest")
    ap.add_argument("--fix-k3", action="store_true",
                    help="fix the k3 distortion term to 0 (reduces overfitting)")
    a = ap.parse_args()
    global CAL_FLAGS
    CAL_FLAGS = cv2.CALIB_FIX_K3 if a.fix_k3 else 0

    folder = Path(a.folder)
    out = folder.parent / "calibration_output"
    out.mkdir(exist_ok=True)

    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
    print(f"Found {len(files)} images in {folder}\n")

    found = []  # (name, (w, h), corners)
    for p in files:
        img = read_raw(p)
        if img is None:
            print(f"  skip {p.name}: could not read")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, corners, pattern = find_corners(gray)
        if ok:
            found.append((p.name, (img.shape[1], img.shape[0]), corners, pattern))
        else:
            print(f"  skip {p.name}: corners not detected")

    if not found:
        raise SystemExit("No usable images. Check the folder path and PATTERN.")

    # all images must have the same size
    size = Counter(s for _, s, _, _ in found).most_common(1)[0][0]
    used = []
    for name, s, c, pattern in found:
        if s != size:
            print(f"  skip {name}: size {s[0]}x{s[1]} differs from {size[0]}x{size[1]}")
        else:
            used.append((name, c, pattern))
    print(f"\nImage size: {size[0]}x{size[1]}   usable photos: {len(used)}")
    print(f"Board orientations: {Counter(p for _, _, p in used)}")
    if len(used) < MIN_IMAGES:
        print(f"WARNING: fewer than {MIN_IMAGES} photos. Results may be unreliable.")

    def run(items):
        objs = [object_points(p, a.square_mm) for _, _, p in items]
        return calibrate(objs, [c for _, c, _ in items], size)

    rms, K, dist, errs = run(used)
    print(f"\nPass 1: RMS {rms:.3f} px")
    for (name, _, _), e in zip(used, errs):
        print(f"   {name:28s} {e:.3f} px" + ("   <-- high" if e > MAX_ERR_PX else ""))

    heldout = []
    if a.select and len(used) > a.select:
        order = np.argsort(errs)
        keep_idx = sorted(int(i) for i in order[:a.select])
        heldout = [used[i] for i in range(len(used)) if i not in keep_idx]
        used = [used[i] for i in keep_idx]
        print(f"\nSelected the {a.select} lowest-error photos; {len(heldout)} held out for testing.")
        rms, K, dist, errs = run(used)

    # Drop the single worst photo, recalibrate, repeat until every photo is
    # under MAX_ERR_PX or only MIN_IMAGES remain.
    dropped = []
    # with --select, keep exactly N photos; otherwise stop at MIN_IMAGES
    min_keep = a.select if a.select else MIN_IMAGES
    while len(used) > min_keep and errs.max() > MAX_ERR_PX:
        worst = int(np.argmax(errs))
        name, err = used[worst][0], errs[worst]
        used.pop(worst)
        dropped.append((name, err))
        rms, K, dist, errs = run(used)
    if dropped:
        print("\nDropped (worst first):")
        for name, err in dropped:
            print(f"   {name:28s} {err:.3f} px")
        print(f"Final RMS after dropping: {rms:.3f} px on {len(used)} photos")
    if errs.max() > MAX_ERR_PX:
        print(f"\nWARNING: {int((errs > MAX_ERR_PX).sum())} photo(s) still above {MAX_ERR_PX} px "
              f"at the minimum of {MIN_IMAGES} photos. Check the board flatness and corner overlays.")

    if heldout:
        he = heldout_error(heldout, K, dist, a.square_mm)
        print(f"Held-out test      : {len(heldout)} photos not used in calibration, "
              f"mean {he.mean():.3f} px, max {he.max():.3f} px")
        print("   (this is the honest accuracy estimate; a value close to the RMS is good)")

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    hfov = math.degrees(2 * math.atan(size[0] / (2 * fx)))
    print("\n=== Result ===")
    print(f"Photos used        : {len(used)}")
    print(f"RMS reprojection   : {rms:.3f} px   (under ~0.5 is good, under 1.0 is OK)")
    print(f"Mean per-photo err : {errs.mean():.3f} px")
    print(f"fx, fy             : {fx:.1f}, {fy:.1f}")
    print(f"cx, cy             : {cx:.1f}, {cy:.1f}   (image centre {size[0]/2:.0f}, {size[1]/2:.0f})")
    print(f"Horizontal FOV     : {hfov:.1f} deg")
    print(f"Distortion k1 k2 p1 p2 k3: {np.round(dist.ravel(), 4).tolist()}")

    # coverage check: does the board reach all parts of the frame?
    cover = np.zeros((size[1], size[0], 3), np.uint8)
    cells = set()
    for _, c, _ in used:
        for x, y in c.reshape(-1, 2):
            cv2.circle(cover, (int(x), int(y)), 6, (0, 255, 0), -1)
            cells.add((min(int(x * 4 / size[0]), 3), min(int(y * 4 / size[1]), 3)))
    cv2.imwrite(str(out / "coverage.png"), cover)
    print(f"Frame coverage     : {len(cells)}/16 grid cells contain corners (more is better)")

    np.savez(out / "calibration.npz", K=K, dist=dist, width=size[0], height=size[1],
             rms=rms, square_mm=a.square_mm)
    with open(out / "calibration.json", "w") as f:
        json.dump({"K": K.tolist(), "dist": dist.ravel().tolist(),
                   "image_size": list(size), "rms_px": float(rms),
                   "square_mm": a.square_mm, "photos_used": [n for n, _, _ in used]}, f, indent=2)

    # before / after preview on the first three photos
    for name, _, _ in used[:3]:
        img = read_raw(folder / name)
        pair = np.hstack([img, undistort(img, K, dist)])
        s = 1600 / pair.shape[1]
        cv2.imwrite(str(out / f"undistort_{name}"), cv2.resize(pair, None, fx=s, fy=s))

    print(f"\nSaved to {out}:")
    print("  calibration.npz, calibration.json, coverage.png, undistort_*.jpg")
    print("\nPer-photo error is listed above. Photos with the board upside down or")
    print("mis-ordered show a large error and are dropped automatically.")


if __name__ == "__main__":
    main()