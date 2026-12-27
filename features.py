"""
features.py  --  Stage 1.3: feature detection, description and matching

For two frames of the same video (or two image files) this script
  * computes Canny and Sobel edges
  * finds Harris and Shi-Tomasi corners
  * detects + describes SIFT and ORB features
  * matches them (Lowe ratio test) and removes wrong matches with RANSAC
  * saves pictures and a summary table (features_summary.csv)

Examples
  python features.py --source "campus videos\\clip.mp4" --start 100 --gap 5
  python features.py --img1 frame_a.jpg --img2 frame_b.jpg

Needs acquisition.py in the same folder (Stage 1.1) for video input.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

MAX_SIDE = 1280        # frames are shrunk to this long side for speed
RATIO = 0.75           # Lowe ratio test threshold
RANSAC_PX = 1.5        # RANSAC reprojection tolerance in pixels


# ---------------------------------------------------------------- loading
def shrink(img):
    s = MAX_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def load_pair(a):
    if a.img1 and a.img2:
        i1, i2 = cv2.imread(a.img1), cv2.imread(a.img2)
        if i1 is None or i2 is None:
            raise SystemExit("Could not read --img1 / --img2")
        return shrink(i1), shrink(i2), "img1", "img2"
    if not a.source:
        raise SystemExit("Give --source VIDEO (with --start/--gap) or --img1 and --img2")
    from acquisition import VideoSource
    src, first, second = VideoSource(a.source), None, None
    while True:
        fr = src.read()
        if fr is None:
            break
        if fr.frame_id == a.start:
            first = fr
        if fr.frame_id == a.start + a.gap:
            second = fr
            break
    src.release()
    if first is None or second is None:
        raise SystemExit(f"Video has no frames {a.start} and {a.start + a.gap}")
    return (shrink(first.image), shrink(second.image),
            f"frame{first.frame_id}", f"frame{second.frame_id}")


# ---------------------------------------------------------------- edges, corners
def edges(gray):
    canny = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(sx, sy)
    sobel = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return canny, sobel


def harris_corners(gray, n=500):
    r = cv2.cornerHarris(np.float32(gray), 2, 3, 0.04)
    peak = (r == cv2.dilate(r, np.ones((7, 7)))) & (r > 0.01 * r.max())   # local maxima
    ys, xs = np.nonzero(peak)
    order = np.argsort(-r[ys, xs])[:n]
    return np.stack([xs[order], ys[order]], axis=1)


def shi_tomasi_corners(gray, n=500):
    c = cv2.goodFeaturesToTrack(gray, n, 0.01, 10)
    return np.empty((0, 2)) if c is None else c.reshape(-1, 2)


def draw_points(img, pts, color):
    out = img.copy()
    for x, y in pts:
        cv2.circle(out, (int(x), int(y)), 4, color, 1)
    cv2.putText(out, f"{len(pts)} corners", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 255), 2)
    return out


# ---------------------------------------------------------------- matching
def match_features(kind, g1, g2):
    """Detect, describe, ratio-test, RANSAC. Returns dict of results."""
    if kind == "sift":
        det, norm = cv2.SIFT_create(nfeatures=2000), cv2.NORM_L2
    else:
        det, norm = cv2.ORB_create(nfeatures=2000), cv2.NORM_HAMMING
    t0 = time.perf_counter()
    k1, d1 = det.detectAndCompute(g1, None)
    k2, d2 = det.detectAndCompute(g2, None)
    t_det = (time.perf_counter() - t0) * 1000
    res = dict(kind=kind, k1=k1, k2=k2, raw=0, good=[], inliers=[], mask=None, t_det=t_det, t_match=0)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return res

    t0 = time.perf_counter()
    knn = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < RATIO * n.distance]
    res["raw"], res["good"] = len(knn), good
    if len(good) >= 8:
        p1 = np.float32([k1[m.queryIdx].pt for m in good])
        p2 = np.float32([k2[m.trainIdx].pt for m in good])
        F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, RANSAC_PX, 0.99)
        if mask is not None:
            res["mask"] = mask.ravel().astype(bool)
            res["inliers"] = [m for m, ok in zip(good, res["mask"]) if ok]
    res["t_match"] = (time.perf_counter() - t0) * 1000
    return res


def draw_result(img1, img2, r):
    """Green lines = RANSAC inliers kept, red lines = rejected matches."""
    kept = cv2.drawMatches(img1, r["k1"], img2, r["k2"], r["inliers"], None,
                           matchColor=(0, 255, 0), singlePointColor=None,
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    if r["mask"] is not None and (~r["mask"]).any():
        bad = [m for m, ok in zip(r["good"], r["mask"]) if not ok][:150]
        kept = cv2.drawMatches(img1, r["k1"], img2, r["k2"], bad, kept,
                               matchColor=(0, 0, 255), singlePointColor=None,
                               flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG |
                                     cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return kept


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Stage 1.3 features and matching")
    ap.add_argument("--source", help="video file")
    ap.add_argument("--start", type=int, default=100, help="first frame number")
    ap.add_argument("--gap", type=int, default=5, help="frames between the two images")
    ap.add_argument("--img1")
    ap.add_argument("--img2")
    ap.add_argument("--out", default="features_output")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    im1, im2, n1, n2 = load_pair(a)
    g1, g2 = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (im1, im2))
    print(f"Images: {n1} and {n2}, size {im1.shape[1]}x{im1.shape[0]}")

    # edges + corners on the first image
    canny, sobel = edges(g1)
    cv2.imwrite(str(out / "edges_canny.png"), canny)
    cv2.imwrite(str(out / "edges_sobel.png"), sobel)
    hc, sc = harris_corners(g1), shi_tomasi_corners(g1)
    cv2.imwrite(str(out / "corners_harris.png"), draw_points(im1, hc, (0, 0, 255)))
    cv2.imwrite(str(out / "corners_shitomasi.png"), draw_points(im1, sc, (0, 255, 0)))
    print(f"Edges saved. Harris corners {len(hc)}, Shi-Tomasi corners {len(sc)}")

    rows = []
    print("\nMatching (ratio test + RANSAC on the fundamental matrix):")
    for kind in ("sift", "orb"):
        r = match_features(kind, g1, g2)
        good, inl = len(r["good"]), len(r["inliers"])
        pct = 100.0 * inl / good if good else 0.0
        rows.append([kind.upper(), len(r["k1"]), len(r["k2"]), good, inl, f"{pct:.1f}",
                     f"{r['t_det']:.0f}", f"{r['t_match']:.0f}"])
        print(f"  {kind.upper():5s} keypoints {len(r['k1'])}/{len(r['k2'])}   "
              f"after ratio test {good}   RANSAC inliers {inl} ({pct:.0f}%)   "
              f"detect {r['t_det']:.0f} ms  match {r['t_match']:.0f} ms")
        if r["mask"] is not None:
            vis = draw_result(im1, im2, r)
            cv2.imwrite(str(out / f"matches_{kind}.jpg"), vis)

    with open(out / "features_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "keypoints_img1", "keypoints_img2", "matches_after_ratio_test",
                    "ransac_inliers", "inlier_percent", "detect_ms", "match_ms"])
        w.writerows(rows)
    print(f"\nSaved to {out.resolve()}")
    print("In matches_*.jpg: green = kept by RANSAC, red = rejected as wrong.")


if __name__ == "__main__":
    main()
