"""Stage 1.6: ground-plane bird's-eye view (BEV) from measured floor points.
Keep in the same folder as stereo.py (calibration values are read from it).

  python bev.py --image "stereo images\\Bottle\\5 TILES\\RA.jpeg" --cols 2 --rows 1

Click 4 floor-tile corners of a rectangle cols x rows tiles:
near-left, near-right, far-right, far-left. Then click OTHER tile corners as checks
(Enter when done), then the object's base.
"""
import argparse, json, re
from pathlib import Path
import cv2
import numpy as np
from stereo import CAL_DIST, CAL_K, CAL_WIDTH, TILE, W, load

CAM_HEIGHT = 51.5                       # cm, measured
SIDE, AHEAD = 250, 600                  # BEV covers +-SIDE cm and AHEAD cm, 1 px = 1 cm


def clicks(img, title, n=None):
    """Click n points, or any number until Enter if n is None. u = undo."""
    pts, mouse = [], [0, 0]

    def on_mouse(e, x, y, *_):
        mouse[:] = x, y
        if e == cv2.EVENT_LBUTTONDOWN:
            pts.append([x, y])

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1024, 768)
    cv2.setMouseCallback(title, on_mouse)
    pad = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT)
    while n is None or len(pts) < n:
        view = img.copy()
        for i, (x, y) in enumerate(pts):
            cv2.drawMarker(view, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 16, 1)
            cv2.putText(view, str(i + 1), (x + 6, y - 6), 0, 0.6, (0, 255, 255), 1)
        x, y = np.clip(mouse, 0, [img.shape[1] - 1, img.shape[0] - 1])
        zoom = cv2.resize(pad[y:y + 80, x:x + 80], (320, 320), interpolation=cv2.INTER_CUBIC)
        cv2.drawMarker(zoom, (160, 160), (0, 0, 255), cv2.MARKER_CROSS, 30, 1)
        view[0:320, 0:320] = zoom                       # magnifier, top left
        cv2.imshow(title, view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and pts:
            pts.pop()
        if key == 13 and n is None:
            break
    cv2.destroyWindow(title)
    return pts


def to_ground(H, pts):
    return cv2.perspectiveTransform(np.float64(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--cols", type=int, default=2, help="rectangle width in tiles")
    ap.add_argument("--rows", type=int, default=1, help="rectangle depth in tiles")
    ap.add_argument("--tiles", type=int, help="true forward distance in tiles (default: from folder name)")
    ap.add_argument("--out", default="bev_output")
    ap.add_argument("--redo", action="store_true", help="click again")
    a = ap.parse_args()

    path = Path(a.image)
    num = re.search(r"\d+", path.parent.name)
    a.tiles = a.tiles or (int(num.group()) if num else None)
    name = "_".join([path.parent.parent.name, path.parent.name, path.stem]).replace(" ", "")
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    K = np.diag([W / CAL_WIDTH, W / CAL_WIDTH, 1.0]) @ CAL_K
    img = cv2.undistort(load(path), K, CAL_DIST)

    store = out / f"{name}_clicks.json"
    c = {} if a.redo or not store.exists() else json.loads(store.read_text())
    if "corners" not in c:
        c["corners"] = clicks(img, "4 corners: near-left, near-right, far-right, far-left", 4)
    if "checks" not in c:
        c["checks"] = clicks(img, "Other tile corners, then press Enter")
    if a.tiles and "object" not in c:
        c["object"] = clicks(img, "Click the base of the object", 1)
    store.write_text(json.dumps(c))

    w, d = a.cols * TILE, a.rows * TILE
    ground = np.float64([[0, 0], [w, 0], [w, d], [0, d]])       # X right, Y forward (cm)
    H, _ = cv2.findHomography(np.float64(c["corners"]), ground)

    # camera position and pitch from the same four points
    obj = np.c_[ground, np.zeros(4)]
    ok, rv, tv = cv2.solvePnP(obj, np.float64(c["corners"]), K, None, flags=cv2.SOLVEPNP_IPPE)
    R = cv2.Rodrigues(rv)[0]
    C = (-R.T @ tv).ravel()
    if not ok or C[2] <= 0:
        raise SystemExit("Corner order looks wrong. Run again with --redo.")
    pitch = np.degrees(np.arcsin(-R[2, 2]))

    report = [f"image: {path}",
              f"camera height from homography: {C[2]:.1f} cm (measured {CAM_HEIGHT})",
              f"camera pitch (positive = looking down): {pitch:.1f} deg"]
    if c["checks"]:
        g = to_ground(H, c["checks"])
        err = np.linalg.norm(g - np.round(g / TILE) * TILE, axis=1)
        report.append(f"check corners: {len(err)}, mean error {err.mean():.1f} cm, max {err.max():.1f} cm")
    if a.tiles and c.get("object"):
        side, ahead = to_ground(H, c["object"])[0] - C[:2]
        true = a.tiles * TILE
        report.append(f"object forward distance: {ahead:.1f} cm, true {true:.1f} cm, "
                      f"error {100 * (ahead - true) / true:+.1f}%")
        stem = path.stem.upper()
        if re.fullmatch("[LR][ABC]", stem):     # lines A, B, C are 0, 1, 2 tiles right of left camera
            expected = ("ABC".index(stem[1]) - 2 * (stem[0] == "R")) * TILE
            report.append(f"object sideways offset: {side:.1f} cm, expected {expected:.1f} cm (+ is right)")
    ref = a.tiles * TILE if a.tiles else 282.5
    angle = np.arctan(CAM_HEIGHT / ref)
    lo, hi = (CAM_HEIGHT / np.tan(angle + s * np.radians(1)) for s in (1, -1))
    report.append(f"pitch/slope sensitivity: a 1 deg error moves a {ref:.0f} cm point to {lo:.0f}-{hi:.0f} cm")

    # BEV picture, camera at bottom centre
    M = np.float64([[1, 0, SIDE - C[0]], [0, -1, AHEAD + C[1]], [0, 0, 1]])
    bev = cv2.warpPerspective(img, M @ H, (2 * SIDE, AHEAD))
    for y in range(100, AHEAD, 100):
        cv2.line(bev, (0, AHEAD - y), (2 * SIDE, AHEAD - y), (0, 255, 255), 1)
        cv2.putText(bev, f"{y} cm", (5, AHEAD - y - 4), 0, 0.5, (0, 255, 255), 1)
    cv2.imwrite(str(out / f"{name}_bev.jpg"), bev)
    np.savez(out / f"{name}_bev.npz", H=H, K=K, dist=CAL_DIST, camera_cm=C, pitch_deg=pitch)
    (out / f"{name}_report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
