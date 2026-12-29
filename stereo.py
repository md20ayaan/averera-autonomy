"""Stage 1.5: stereo calibration (from matched features) and rectification.
No chessboard stereo pairs: intrinsics and distortion come from the 1.4 calibration,
R and direction of T from the essential matrix, scale from the 113 cm camera separation.

  python stereo.py                                  (all objects, all distances)
  python stereo.py --only "Bottle_5"                (bottle at 5 tiles only)
  python stereo.py --no-click                       (rectify only)
"""
import argparse, csv, json, re
from pathlib import Path
import cv2
import numpy as np

W = 1280
TILE = 56.5                                 # cm, from README
BASELINE = 113.0                            # cm, camera separation (2 tiles)
# Task 1.4 calibration (4096 x 3072 photos)
CAL_WIDTH = 4096
CAL_K = np.array([[2911.211749668402, 0, 1992.1109347170786],
                  [0, 2919.745657247387, 1546.5920960185863],
                  [0, 0, 1.0]])
CAL_DIST = np.array([0.04791330058668587, -0.03497696276982989,
                     0.004288874849778415, -0.008241050828139989, 0.0])


def load(p):
    im = cv2.imread(str(p))
    if im is None:
        raise ValueError(f"cannot read {p}")
    s = W / im.shape[1]
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def click(img, title):
    """Return the clicked point, or None if 's' is pressed."""
    pt = []
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1024, 768)
    cv2.setMouseCallback(title, lambda e, x, y, *_: e == cv2.EVENT_LBUTTONDOWN and pt.append((x, y)))
    cv2.imshow(title, img)
    while not pt and cv2.waitKey(30) != ord("s"):
        pass
    cv2.destroyWindow(title)
    return pt[0] if pt else None


def process(left, right, base, out):
    a, b = load(left), load(right)
    if a.shape != b.shape:
        raise ValueError("left and right have different aspect ratios")
    h = a.shape[0]
    K = np.diag([W / CAL_WIDTH, W / CAL_WIDTH, 1.0]) @ CAL_K   # calibration scaled to W
    D = CAL_DIST
    sift = cv2.SIFT_create(8000)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    if len(good) < 20:
        raise ValueError(f"only {len(good)} matches")
    p = np.float64([k1[m.queryIdx].pt for m in good])
    q = np.float64([k2[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(0)
    # remove lens distortion from the matched points before estimating geometry
    pu = cv2.undistortPoints(p.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    qu = cv2.undistortPoints(q.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    E, mask = cv2.findEssentialMat(pu, qu, K, cv2.RANSAC, 0.999, 1.0)
    inl = mask.ravel().astype(bool)
    _, R, t, _ = cv2.recoverPose(E, pu, qu, K, mask=mask.copy())
    T = t * base
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K, D, K, D, (W, h), R, T, alpha=0)

    def rect_pts(x, Rr, P):
        return cv2.undistortPoints(np.float64(x).reshape(-1, 1, 2), K, D, R=Rr, P=P).reshape(-1, 2)

    before = np.median(np.abs(p[inl, 1] - q[inl, 1]))
    after = np.median(np.abs(rect_pts(p[inl], R1, P1)[:, 1] - rect_pts(q[inl], R2, P2)[:, 1]))

    views = []
    for im, Rr, P in ((a, R1, P1), (b, R2, P2)):
        mx, my = cv2.initUndistortRectifyMap(K, D, Rr, P, (W, h), cv2.CV_32FC1)
        views.append(cv2.remap(im, mx, my, cv2.INTER_LINEAR))
    side = np.hstack(views)
    for y in range(40, h, 40):
        cv2.line(side, (0, y), (2 * W, y), (0, 255, 0), 1)
    cv2.imwrite(str(out.with_suffix(".jpg")), side)
    np.savez(out.with_suffix(".npz"), K=K, dist=D, R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)
    rot = np.degrees(cv2.Rodrigues(R)[0].ravel())
    return a, b, K, D, R, T, dict(matches=len(good), inliers=int(inl.sum()),
                               y_error_before=round(float(before), 2), y_error_after=round(float(after), 2),
                               rot_x=round(float(rot[0]), 2), rot_y=round(float(rot[1]), 2),
                               rot_z=round(float(rot[2]), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="stereo images")
    ap.add_argument("--out", default="stereo_output")
    ap.add_argument("--only", default="", help="run only pairs whose name contains this text")
    ap.add_argument("--no-click", action="store_true", help="rectify only, no distances")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    store = out / "clicks.json"
    clicks = json.loads(store.read_text()) if store.exists() else {}
    rows = []
    for folder in sorted(x for x in Path(a.root).rglob("*") if x.is_dir()):
        files = {x.stem.upper(): x for x in folder.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png")}
        num = re.search(r"\d+", folder.name)
        for line in "ABC":
            if "L" + line not in files or "R" + line not in files or not num:
                continue
            obj, tiles = folder.parent.name, int(num.group())
            name = f"{obj}_{tiles}tiles_{line}"
            if a.only.lower() not in name.lower():
                continue
            try:
                L, R_img, K, D, R, T, row = process(files["L" + line], files["R" + line], BASELINE, out / name)
            except (ValueError, cv2.error) as e:
                print(name, "FAILED:", e)
                continue
            row = dict(pair=name, **row, true_cm=tiles * TILE, measured_cm="", error_percent="")
            if not a.no_click and name not in clicks:
                pl = click(L, f"{name} LEFT: click bottom of object (s = skip)")
                pr = click(R_img, f"{name} RIGHT: click the same point") if pl else None
                if pr:
                    clicks[name] = [pl, pr]
                    store.write_text(json.dumps(clicks))
            if name in clicks:
                pl, pr = (np.float64(v).reshape(2, 1) for v in clicks[name])
                pl, pr = (cv2.undistortPoints(v.reshape(1, 1, 2), K, D, P=K).reshape(2, 1) for v in (pl, pr))
                X = cv2.triangulatePoints(K @ np.eye(3, 4), K @ np.hstack([R, T]), pl, pr)
                z = float(X[2, 0] / X[3, 0])
                row["measured_cm"] = round(z, 1)
                row["error_percent"] = round(100 * (z - row["true_cm"]) / row["true_cm"], 1)
            print(row)
            rows.append(row)
    if not rows:
        raise SystemExit("No pairs found. Expected <root>/<object>/<N TILES>/LA.jpeg, RA.jpeg ...")
    with open(out / "stereo_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
