"""Classical stereo depth (task 4.1). Later tasks import these functions.

Idea: in a rectified stereo pair, a point appears on the same image row in both
views, shifted sideways by `d` pixels (the disparity). Near things shift more.
Depth is then  Z = f * B / d   (f: focal length in pixels, B: camera spacing).
"""
import cv2
import numpy as np


def make_bm(num_disp=128, block=15):
    """Block Matching: compare a small window along the row, keep the best. Fast, noisy."""
    bm = cv2.StereoBM_create(numDisparities=num_disp, blockSize=block)
    bm.setUniquenessRatio(10)      # reject matches that barely beat the runner-up
    bm.setSpeckleWindowSize(100)   # remove small isolated blobs of disparity
    bm.setSpeckleRange(2)
    bm.setDisp12MaxDiff(1)         # left->right and right->left must agree
    return bm


def make_sgbm(num_disp=128, block=5):
    """Semi-Global Block Matching: also penalises jumps between neighbouring pixels."""
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block,
        P1=8 * 3 * block**2,       # cost of a 1 px disparity change (slanted surfaces)
        P2=32 * 3 * block**2,      # cost of a bigger jump (object edges)
        disp12MaxDiff=1,
        preFilterCap=63,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def make_sgbm_tuned(num_disp=128, dense=True):
    """SGBM with settings tuned on KITTI frames 0, 4, 8, ... and checked on the odd frames.

    Larger window and stronger smoothness than make_sgbm. dense=False keeps OpenCV's two
    filters that reject uncertain matches (uniqueness ratio and speckle removal): fewer
    answers, but fewer wrong ones. Use with pad=True in compute_disparity.
    """
    block = 7
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disp, blockSize=block,
        P1=16 * 3 * block**2, P2=64 * 3 * block**2,
        disp12MaxDiff=2 if dense else 1, preFilterCap=31,
        uniquenessRatio=0 if dense else 10,
        speckleWindowSize=0 if dense else 100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def compute_disparity(matcher, left, right, pad=False):
    """Disparity in pixels, NaN where the matcher found nothing trustworthy.

    pad=True adds a border on the left of both images. Without it, the leftmost
    num_disparities columns can never be matched (their partner would be off the image).
    """
    if isinstance(matcher, cv2.StereoBM):  # BM accepts grayscale only
        left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    border = matcher.getNumDisparities() if pad else 0
    if border:
        left = cv2.copyMakeBorder(left, 0, 0, border, 0, cv2.BORDER_REPLICATE)
        right = cv2.copyMakeBorder(right, 0, 0, border, 0, cv2.BORDER_REPLICATE)
    disp = matcher.compute(left, right).astype(np.float32)[:, border:] / 16.0  # fixed point
    disp[disp <= 0] = np.nan
    return disp


def disparity_to_depth(disp, focal_px, baseline_m, doffs=0.0):
    """Z = f*B / (d + doffs). doffs is non-zero only when the two principal points differ."""
    return focal_px * baseline_m / (disp + doffs)


def read_kitti_calib(path):
    """Return (focal length px, baseline m) for the colour camera pair 2 and 3."""
    rows = dict(line.split(":", 1) for line in open(path) if ":" in line)
    p2 = np.array(rows["P_rect_02"].split(), dtype=float).reshape(3, 4)
    p3 = np.array(rows["P_rect_03"].split(), dtype=float).reshape(3, 4)
    focal = p2[0, 0]
    return focal, (p2[0, 3] - p3[0, 3]) / focal


def read_kitti_disparity(path):
    """KITTI stores disparity * 256 in a 16-bit PNG; 0 means no ground truth."""
    disp = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
    disp[disp == 0] = np.nan
    return disp


def read_pfm(path):
    """Read a one-channel PFM (Middlebury ground truth), NaN where unknown.

    Done by hand because OpenCV 5 rescales the values using the header's scale field.
    """
    with open(path, "rb") as handle:
        assert handle.readline().strip() == b"Pf", "expected a one-channel PFM"
        width, height = map(int, handle.readline().split())
        little_endian = float(handle.readline()) < 0
        data = np.fromfile(handle, "<f4" if little_endian else ">f4").astype(np.float32)
    data = data.reshape(height, width)[::-1].copy()  # PFM rows run bottom to top
    data[~np.isfinite(data)] = np.nan
    return data
