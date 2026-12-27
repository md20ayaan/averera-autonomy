"""Neural depth models for task 4.2: RAFT-Stereo and Depth Anything V2."""
import sys
import types
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RAFT_REPO = ROOT / "third_party/RAFT-Stereo"
DEVICE = torch.device("xpu" if torch.xpu.is_available() else "cpu")


def stand_in_for_missing_imports():
    """RAFT-Stereo imports two libraries it barely needs here; avoid installing them."""
    try:
        import opt_einsum  # noqa: F401
    except ImportError:  # its contract() matches torch.einsum for RAFT's use
        sys.modules["opt_einsum"] = types.SimpleNamespace(contract=torch.einsum)
    try:
        import scipy  # noqa: F401
    except ImportError:  # only used by a training helper that is never called
        sys.modules["scipy"] = types.SimpleNamespace(interpolate=None)


def synchronize():
    """GPU work runs in the background; wait for it so that timings are real."""
    if DEVICE.type == "xpu":
        torch.xpu.synchronize()


class RaftStereo:
    """Learned stereo matching: two images in, disparity in pixels out."""

    def __init__(self, checkpoint=MODELS / "raftstereo-sceneflow.pth", iters=32):
        stand_in_for_missing_imports()
        sys.path.insert(0, str(RAFT_REPO))
        from core.raft_stereo import RAFTStereo
        from core.utils.utils import InputPadder

        self.padder_class, self.iters = InputPadder, iters
        args = Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=False,
                         corr_levels=4, corr_radius=4, n_downsample=2, context_norm="batch",
                         slow_fast_gru=False, n_gru_layers=3, mixed_precision=False)
        model = RAFTStereo(args)
        # weights_only stops a downloaded checkpoint from running code when loaded
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        self.model = model.to(DEVICE).eval()

    @torch.inference_mode()
    def __call__(self, left, right):
        tensors = [torch.from_numpy(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None]
                   .float().to(DEVICE) for i in (left, right)]
        padder = self.padder_class(tensors[0].shape, divis_by=32)
        left_t, right_t = padder.pad(*tensors)
        _, flow = self.model(left_t, right_t, iters=self.iters, test_mode=True)
        # the network predicts the shift from left to right, which is negative
        return -padder.unpad(flow)[0, 0].cpu().numpy()


class DepthAnything:
    """Depth from ONE image. Relative models return inverse depth with no units,
    metric models return metres."""

    def __init__(self, folder):
        self.processor = AutoImageProcessor.from_pretrained(MODELS / folder)
        self.model = AutoModelForDepthEstimation.from_pretrained(MODELS / folder)
        self.model = self.model.to(DEVICE).eval()

    @torch.inference_mode()
    def __call__(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt").to(DEVICE)
        output = self.model(**inputs).predicted_depth[None]
        output = torch.nn.functional.interpolate(
            output, size=image.shape[:2], mode="bicubic", align_corners=False)
        return output[0, 0].cpu().numpy()


def align_relative(prediction, gt_depth):
    """Turn relative output into metres by fitting 1/depth = a*prediction + b.

    This uses the ground truth, so it is a best case that a car cannot reproduce.
    """
    mask = np.isfinite(gt_depth)
    x = prediction[mask].astype(np.float64)  # float32 is too coarse for millions of points
    a, b = np.polyfit(x, 1.0 / gt_depth[mask].astype(np.float64), 1)
    return 1.0 / np.clip(a * prediction + b, 1.0 / 80, None)
