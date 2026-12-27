"""Fill the holes in stereo depth with a single-camera network, scaled to match the stereo.

Stereo gives accurate metric depth but leaves gaps (plain walls, road, edges). A single-camera
network (Depth Anything V2, relative) gives a complete depth shape but no real scale. The
network output is fitted to the stereo depth in the same frame (1/depth = a * network + b),
using only trusted stereo pixels, then used where stereo has no answer.

Unlike the ground-truth-aligned fit used for scoring in task 4.2, this needs no ground truth,
so a car could do it live.
"""
import numpy as np

from run_4_1 import ROOT

CACHE = ROOT / "data/cache/DA-relative"
_model = None


def load_relative(frame, image_bgr):
    """Raw relative-depth output for the left image, cached on disk as float16."""
    global _model
    path = CACHE / f"{frame}.npy"
    if path.exists():
        return np.load(path).astype(np.float32)
    if _model is None:
        import deep
        _model = deep.DepthAnything("Depth-Anything-V2-Small-hf")
    relative = _model(image_bgr)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, relative.astype(np.float16))
    return relative.astype(np.float32)


def fit_scale(relative, depth, near=2.0, far=60.0):
    """Fit 1/depth = a * relative + b on stereo pixels between near and far metres.
    Outliers are trimmed over a few rounds. Returns (a, b), or None if too few pixels."""
    usable = np.isfinite(depth) & (depth > near) & (depth < far)
    if usable.sum() < 500:
        return None
    x = relative[usable][::7].astype(np.float64)  # every 7th pixel is plenty
    y = (1 / depth[usable])[::7].astype(np.float64)
    keep = np.ones(len(x), bool)
    for _ in range(4):
        a, b = np.polyfit(x[keep], y[keep], 1)
        residual = np.abs(y - (a * x + b))
        keep = residual <= max(2.5 * 1.4826 * np.median(residual[keep]), 1e-4)
    return a, b


def fill_holes(relative, depth, max_depth=80.0):
    """Stereo depth where it exists, scaled network depth elsewhere (NaN if no fit is possible)."""
    fit = fit_scale(relative, depth)
    if fit is None:
        return depth
    inverse = fit[0] * relative + fit[1]
    guess = np.where(inverse > 1 / max_depth, 1 / np.maximum(inverse, 1e-6), np.nan)
    return np.where(np.isfinite(depth), depth, guess)
