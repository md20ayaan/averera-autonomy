"""Distances to real objects in our own lab photos, checked against floor-tile distances.

Usage:  python src/run_lab.py                (focal length fitted on the person photos)
        python src/run_lab.py --calibrated   (camera values from the Stage 1 calibration)
Photos are unpacked in data/lab/Stereo_data; they are not in Git.

One phone was moved 1.13 m sideways between the "left" and "right" photo. There are no
checkerboard stereo pairs, so:
  * the rotation between the two photos is estimated from matching points in the room;
  * without --calibrated, the focal length is fitted on the PERSON photos only.
Object positions come from rough boxes marked by hand (src/lab_boxes.json), tightened by GrabCut.
"""
import argparse
import csv
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stereo
from run_4_1 import ROOT

PHOTOS = ROOT / "data/lab/Stereo_data"
OUT = ROOT / "outputs/lab"
BASELINE_M = 1.13     # "2 tiles apart"
CAMERA_HEIGHT_M = 0.515
TILE_M = 0.565
SIZE = (1280, 960)    # every photo is resized to this
NOMINAL_FOCAL = 900.0  # starting guess, pixels
# Stage 1.4 checkerboard calibration by Neer (team repo, neer/files, stereo.py), 4096 x 3072 photos.
# Assumed, not confirmed, to be the phone that took the lab photos.
CAL_WIDTH = 4096
CAL_K = np.array([[2911.211749668402, 0, 1992.1109347170786],
                  [0, 2919.745657247387, 1546.5920960185863],
                  [0, 0, 1.0]])
CAL_DIST = np.array([0.04791330058668587, -0.03497696276982989,
                     0.004288874849778415, -0.008241050828139989, 0.0])
METHODS = {"stereo_object": "Stereo, matching the whole object", "sgbm": "SGBM (dense)",
           "raft": "RAFT-Stereo (dense)", "floor": "Floor contact + camera height",
           "one_camera": "One camera (Depth Anything, indoor)"}


def load(item, side):
    image = cv2.imread(str(PHOTOS / item["dir"] / f"{side}{item['pos']}.jpeg"))
    return cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)


def object_mask(image, box):
    """Tighten a rough box to the object's outline (GrabCut on an enlarged crop)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx0, cy0 = max(x0 - w // 2 - 10, 0), max(y0 - h // 4 - 10, 0)
    cx1, cy1 = min(x1 + w // 2 + 10, SIZE[0]), min(y1 + h // 4 + 10, SIZE[1])
    crop = image[cy0:cy1, cx0:cx1]
    k = max(1.0, 240 / crop.shape[0])
    big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    rect = (int((x0 - 3 - cx0) * k), int((y0 - 3 - cy0) * k), int((w + 6) * k), int((h + 6) * k))
    labels = np.zeros(big.shape[:2], np.uint8)
    cv2.setRNGSeed(0)
    cv2.grabCut(big, labels, rect, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    found = ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype(np.uint8)
    count, parts, stats, _ = cv2.connectedComponentsWithStats(found)
    if count > 1:
        found = (parts == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    mask = np.zeros(SIZE[::-1], np.uint8)
    mask[cy0:cy1, cx0:cx1] = cv2.resize(found, (cx1 - cx0, cy1 - cy0), interpolation=cv2.INTER_NEAREST)
    if mask.sum() < 100:  # outline failed: use the box itself
        mask[y0:y1, x0:x1] = 1
    return mask


def undistort_item(item, photos, K):
    """Remove lens distortion from both photos and move the hand-marked boxes to match."""
    item = dict(item)
    for side in "LR":
        x0, y0, x1, y1 = item[side]
        corners = np.float64([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
        moved = cv2.undistortPoints(corners, K, CAL_DIST, P=K).reshape(-1, 2)
        low, high = moved.min(0), moved.max(0)
        item[side] = [int(np.clip(low[0], 0, SIZE[0] - 1)), int(np.clip(low[1], 0, SIZE[1] - 1)),
                      int(np.clip(high[0], 1, SIZE[0])), int(np.clip(high[1], 1, SIZE[1]))]
        photos[side] = cv2.undistort(photos[side], K, CAL_DIST)
    return item, photos


def room_matches(left, right):
    sift = cv2.SIFT_create(6000)
    (k1, d1), (k2, d2) = (sift.detectAndCompute(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), None)
                          for i in (left, right))
    good = [a for a, b in cv2.BFMatcher().knnMatch(d1, d2, 2) if a.distance < 0.75 * b.distance]
    return (np.float64([k1[m.queryIdx].pt for m in good]),
            np.float64([k2[m.trainIdx].pt for m in good]))


def camera_matrix(focal):
    return np.array([[focal, 0, SIZE[0] / 2], [0, focal, SIZE[1] / 2], [0, 0, 1.0]])


def rectify(pair, K):
    """Warp both photos (and masks, boxes) so that matching points share a row.
    Returns None if the camera motion cannot be estimated as a sideways move."""
    a, b = pair["matches"]
    for seed in range(8):
        try:
            cv2.setRNGSeed(seed)
            E, inliers = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
            _, R, t, _ = cv2.recoverPose(E[:3], a, b, K, mask=inliers.copy())
        except cv2.error:
            continue
        if (-R.T @ t)[0, 0] > 0.97:  # right camera really is to the right
            break
    else:
        return None
    R1, R2 = cv2.stereoRectify(K, np.zeros(5), K, np.zeros(5), SIZE, R, t * BASELINE_M,
                               flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)[:2]
    views = {}
    for side, rotation in (("L", R1), ("R", R2)):
        warp = K @ rotation @ np.linalg.inv(K)
        x0, y0, x1, y1 = pair["item"][side]
        corners = cv2.perspectiveTransform(
            np.float64([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]]), warp).reshape(-1, 2)
        views[side] = (cv2.warpPerspective(pair[side], warp, SIZE),
                       cv2.warpPerspective(pair["mask" + side], warp, SIZE, flags=cv2.INTER_NEAREST) > 0,
                       [*corners.min(0), *corners.max(0)])
    return views


def object_disparity(views):
    """Slide the object's pixels from the left photo along the same rows of the right photo."""
    (left, mask, box), (right, _, right_box) = views["L"], views["R"]
    x0, y0 = max(int(round(box[0])), 0), max(int(round(box[1])), 0)
    x1, y1 = min(int(round(box[2])), SIZE[0]), min(int(round(box[3])), SIZE[1])
    grey = lambda image: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    weight = mask[y0:y1, x0:x1].astype(np.float32)
    template = grey(left)[y0:y1, x0:x1]
    template = (template - template[weight > 0].mean()) * weight
    pad = 700
    wide = cv2.copyMakeBorder(grey(right), 12, 12, pad, pad, cv2.BORDER_REPLICATE)
    start = int(right_box[0]) - 40  # search near the right photo's rough box
    width = max(int(right_box[2]) + 40 - start, template.shape[1] + 40)
    strip = wide[y0:y1 + 24, start + pad:start + pad + width]
    score = cv2.matchTemplate(strip, template, cv2.TM_CCOEFF_NORMED, mask=weight)
    score[~np.isfinite(score)] = -1
    px, py = cv2.minMaxLoc(score)[3]
    if 0 < px < score.shape[1] - 1:  # refine to a fraction of a pixel
        a, b, c = score[py, px - 1: px + 2]
        px += 0.5 * (a - c) / (a - 2 * b + c - 1e-9)
    return x0 - (start + px)


def object_median(depth, mask):
    core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    values = depth[core if core.sum() > 20 else mask.astype(bool)]
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) > 20 else np.nan


def fit_focal(pairs, truth, person):
    """Focal length that makes the person distances agree with the tiles (bottle, funnel unused)."""
    focal = NOMINAL_FOCAL
    for _ in range(5):
        ratios = []
        for i in np.flatnonzero(person):
            views = rectify(pairs[i], camera_matrix(focal))
            if views:
                d = object_disparity(views)
                if d > 1:
                    ratios.append(truth[i] / (focal * BASELINE_M / d))
        ratio = np.median(ratios)
        if abs(ratio - 1) < 0.005:
            break
        focal *= ratio
    return focal


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calibrated", action="store_true",
                        help="use the Stage 1 camera calibration instead of fitting the focal length")
    calibrated = parser.parse_args().calibrated
    out = OUT / "calibrated" if calibrated else OUT
    out.mkdir(parents=True, exist_ok=True)
    cal_K = np.diag([SIZE[0] / CAL_WIDTH, SIZE[0] / CAL_WIDTH, 1.0]) @ CAL_K
    items = json.load(open(ROOT / "src/lab_boxes.json"))
    pairs = []
    for item in items:
        photos = {side: load(item, side) for side in "LR"}
        if calibrated:
            item, photos = undistort_item(item, photos, cal_K)
        left, right = photos["L"], photos["R"]
        pairs.append({"item": item, "L": left, "R": right, "maskL": object_mask(left, item["L"]),
                      "maskR": object_mask(right, item["R"]), "matches": room_matches(left, right)})
    truth = np.array([item["tiles"] * TILE_M for item in items])
    names = np.array([item["obj"] for item in items])
    if calibrated:
        K, focal = cal_K, cal_K[0, 0]
    else:
        focal = fit_focal(pairs, truth, names == "HUMAN")
        K = camera_matrix(focal)
    print(f"{'calibrated' if calibrated else 'fitted'} focal length {focal:.0f} px "
          f"(view angle {2 * np.degrees(np.arctan(SIZE[0] / 2 / focal)):.0f} degrees)", flush=True)

    import deep
    raft = deep.RaftStereo()
    mono = deep.DepthAnything("Depth-Anything-V2-Metric-Indoor-Small-hf")
    sgbm = stereo.make_sgbm(384)
    estimates = {name: np.full(len(items), np.nan) for name in METHODS}
    contact_rows = np.full(len(items), np.nan)
    half = (SIZE[0] // 2, SIZE[1] // 2)
    for i, pair in enumerate(pairs):
        # one camera: the untouched left photo
        estimates["one_camera"][i] = object_median(mono(pair["L"]), pair["maskL"])
        views = rectify(pair, K)
        if views is None:
            continue
        d = object_disparity(views)
        if d > 1:
            estimates["stereo_object"][i] = focal * BASELINE_M / d
        (left, mask, _), right = views["L"], views["R"][0]
        small_l, small_r = (cv2.resize(x, half, interpolation=cv2.INTER_AREA) for x in (left, right))
        small_mask = cv2.resize(mask.astype(np.uint8), half, interpolation=cv2.INTER_NEAREST) > 0
        for name, disparity in (("sgbm", stereo.compute_disparity(sgbm, small_l, small_r, pad=True)),
                                ("raft", raft(small_l, small_r))):
            depth = stereo.disparity_to_depth(np.where(disparity > 0, disparity, np.nan),
                                              focal / 2, BASELINE_M)
            estimates[name][i] = object_median(depth, small_mask)
        contact_rows[i] = np.percentile(np.nonzero(mask)[0], 99.5)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(items)} pairs", flush=True)

    # floor contact: Z = f * height / (contact row - horizon row). The horizon row is also
    # fitted on the person photos, assuming one fixed tilt of the phone for all photos.
    horizon = np.nanmedian((contact_rows - focal * CAMERA_HEIGHT_M / truth)[names == "HUMAN"])
    below = contact_rows - horizon
    estimates["floor"] = np.where(below > 3, focal * CAMERA_HEIGHT_M / below, np.nan)

    summary = []
    for name, label in METHODS.items():
        for obj in ("HUMAN", "Bottle", "FUNNEL"):
            mine = names == obj
            error = (estimates[name] - truth)[mine]
            relative = np.abs(error) / truth[mine]
            ok = np.isfinite(error)
            summary.append({"method": label, "object": obj, "measured": f"{ok.sum()}/{mine.sum()}",
                            "median_error_m": round(float(np.median(np.abs(error[ok]))), 2),
                            "median_error_%": round(float(100 * np.median(relative[ok])), 1),
                            "signed_error_m": round(float(np.median(error[ok])), 2),
                            "within_10%_of_all_%": round(float(100 * np.mean(relative < 0.1)))})
    with open(out / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with open(out / "distances.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["object", "tiles", "line", "true_m", *METHODS])
        for i, item in enumerate(items):
            writer.writerow([item["obj"], item["tiles"], item["pos"], round(float(truth[i]), 2),
                             *(round(float(estimates[m][i]), 2) for m in METHODS)])

    fig, axes = plt.subplots(1, len(METHODS), figsize=(4 * len(METHODS), 4.2), sharey=True)
    for ax, (name, label) in zip(axes, METHODS.items()):
        ax.plot([1, 6.5], [1, 6.5], "k--", lw=1)
        for obj, marker in (("HUMAN", "o"), ("Bottle", "s"), ("FUNNEL", "^")):
            ax.scatter(truth[names == obj], estimates[name][names == obj], marker=marker, s=28,
                       label=obj.lower() if obj != "HUMAN" else "person")
        ax.set(title=label, xlabel="tile distance (m)", xlim=(1, 6.5), ylim=(0, 8))
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("estimated distance (m)")
    axes[0].legend()
    fig.suptitle("Our lab photos: a point on the dashed line is a perfect estimate")
    fig.tight_layout()
    fig.savefig(out / "estimated_vs_true.png", dpi=110)
    print(f"fitted horizon row {horizon:.0f}")
    for row in summary:
        print("  ".join(str(v) for v in row.values()))


if __name__ == "__main__":
    main()
