# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Depth Anything 3 in metres, with LiteCalib's lens: the geometry behind the
default depth, the camera fallback and the camera world, and a sharp depth of
its own.

Two small models, both Apache-2.0, code vendored:

- **DA3METRIC-LARGE** (ByteDance): depth per frame. Its output becomes metres
  with the focal length: metres = focal in pixels x output / 300. So the lens
  has to be known first. It also says where the sky is.
- **LiteCalib ViT-L**: the horizontal field of view from one image. Asked only
  when nothing better is there (a typed FOV, a solved camera).

Everything around the models is the same as in the MoGe-3 pass (one FOV per
shot, the scale held on the static background, letterbox bars left out): this
class only changes which model answers. There are no normals here.

`input_long_edge` is the size DA3 sees: `REFERENCE_EDGE` where only the metres
matter (the steady depth, the camera), `SHARP_EDGE` for the pass on its own.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from live_action_aov.core.device import autocast_device_type, pick_device
from live_action_aov.core.pass_base import ChannelSpec, DeviceSupport, License, MacSupport
from live_action_aov.core.runtime_env import load_local_first
from live_action_aov.io.channels import CH_DEPTH_CONFIDENCE, CH_Z, CH_Z_RAW
from live_action_aov.passes.normals.moge3 import MoGe3Pass

REPO = "depth-anything/DA3METRIC-LARGE"
LENS_REPO = "LiteCalib/litecalib-vitl"
#: The revisions the tests were made with, the same as in the models manifest.
REVISION = "4010e39f3634a45bc60553321fb49fb760bd594e"
LENS_REVISION = "ebb4d3cff19d94bc6cc80a227a12a8f40dcbbede"

REFERENCE_EDGE = 504
SHARP_EDGE = 1008

_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class DA3MetricPass(MoGe3Pass):
    name = "da3_metric"
    version = "0.1.0"
    models_used = "Depth Anything 3 (DA3METRIC-LARGE), LiteCalib ViT-L"
    label = "Depth Anything 3"
    lens_label = "LiteCalib"
    license = License(
        spdx="Apache-2.0",
        commercial_use=True,
        commercial_tool_resale=True,
        notes=(
            "Depth Anything 3 metric (ByteDance, 2025), DA3METRIC-LARGE, and LiteCalib ViT-L "
            "for the lens: code and weights Apache-2.0, as labelled by their authors. "
            "DINOv2 backbones Apache-2.0."
        ),
    )
    device_support = DeviceSupport(
        devices=("cuda", "mps", "cpu"),
        mac=MacSupport.MPS_FP32,
        mac_notes="Plain transformers, half precision is CUDA-only. Not tried on a Mac yet.",
    )

    produces_channels = [
        ChannelSpec(name=CH_Z, description="Metric depth in metres, scale-stabilised"),
        ChannelSpec(name=CH_Z_RAW, description="Metric depth in metres, per frame"),
        ChannelSpec(name=CH_DEPTH_CONFIDENCE, description="Valid-pixel mask (0 = sky)"),
    ]
    smoothable_channels = [CH_Z]

    DEFAULT_PARAMS: dict[str, Any] = {
        k: v
        for k, v in MoGe3Pass.DEFAULT_PARAMS.items()
        if k not in ("model_id", "refine_steps", "resolution_level", "precision")
    } | {"emit_normals": False, "input_long_edge": SHARP_EDGE}

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.params["emit_normals"] = False  # it has none
        self._lens: Any = None

    @classmethod
    def smoothable_for(cls, params: dict[str, Any]) -> list[str]:
        return [CH_Z] if params.get("emit_depth", True) else []

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------

    @staticmethod
    def _files() -> tuple[str, str, str]:
        """(DA3 weights, LiteCalib weights, LiteCalib config): from the cache,
        else downloaded."""
        from huggingface_hub import hf_hub_download

        def get(repo: str, name: str, rev: str) -> str:
            return str(load_local_first(hf_hub_download, repo, name, revision=rev))

        return (
            get(REPO, "model.safetensors", REVISION),
            get(LENS_REPO, "model.safetensors", LENS_REVISION),
            get(LENS_REPO, "config.json", LENS_REVISION),
        )

    def prefetch_weights(self) -> str:
        return self._files()[0]

    def _load_model(self) -> None:
        if self._model is not None:
            return
        from live_action_aov.vendored.depth_anything_3.metric import DA3Metric

        self._device = pick_device(self.device_support)
        self._model = DA3Metric.from_pretrained(self._files()[0]).to(self._device)

    def _load_lens(self) -> Any:
        if self._lens is None:
            from live_action_aov.vendored.litecalib.network import LiteCalibNet

            _, weights, config = self._files()
            self._lens = LiteCalibNet.from_pretrained(weights, config).to(self._device)
        return self._lens

    def unload(self) -> None:
        self._lens = None
        super().unload()

    # ------------------------------------------------------------------
    # One frame
    # ------------------------------------------------------------------

    def _autocast(self, half: Any) -> Any:
        import torch

        on = self._device.type == "cuda"
        return torch.autocast(autocast_device_type(self._device), dtype=half, enabled=on)

    def estimate_fov(self, tensor: Any) -> float:
        """Horizontal field of view (degrees) of one (3, H, W) picture."""
        import torch
        import torch.nn.functional as F

        from live_action_aov.vendored.litecalib import pinhole

        net = self._load_lens()
        h, w = int(tensor.shape[-2]), int(tensor.shape[-1])
        ht, wt = pinhole.target_size(h, w)
        (top, left, ch, cw), sx, sy = pinhole.crop_plan(h, w, ht, wt)
        img = tensor[None, :, top : top + ch, left : left + cw].float()
        if (ch, cw) != (ht, wt):
            if self._device.type == "mps":  # no antialiased bicubic there
                img = img.cpu()
            img = F.interpolate(
                img, (ht, wt), mode="bicubic", align_corners=False, antialias=sy < 1
            ).clamp(0, 1)
        with torch.no_grad(), self._autocast(torch.float16):
            field = net(img.to(self._device))
        fx = pinhole.focal_from_field(field[0].float().cpu().numpy(), net.k, ht, wt, sx, sy)
        if not (math.isfinite(fx) and fx > 0):
            raise RuntimeError("LiteCalib could not read a lens from this picture")
        return math.degrees(2.0 * math.atan(w / (2.0 * fx)))

    def infer(self, tensor: Any, fov_x: float | None = None) -> dict[str, Any]:
        """Same contract as the MoGe-3 pass; `normal` is always None."""
        import torch
        import torch.nn.functional as F

        from live_action_aov.vendored.depth_anything_3 import metric as da3

        assert self._model is not None
        fov = float(fov_x) if fov_x is not None else self.estimate_fov(tensor)
        h, w = int(tensor.shape[-2]), int(tensor.shape[-1])
        nh, nw = fit_multiple(h, w, int(self.params["input_long_edge"]), da3.PATCH)

        def resize(t: Any, size: tuple[int, int]) -> Any:
            down = size[0] < t.shape[-2]
            return F.interpolate(
                t[None], size=size, mode="bilinear", align_corners=False, antialias=down
            )[0]

        mean, std = (torch.tensor(v, device=self._device)[:, None, None] for v in (_MEAN, _STD))
        x = (resize(tensor.float(), (nh, nw)) - mean) / std
        with torch.no_grad(), self._autocast(torch.bfloat16):
            raw, sky = self._model(x[None])
        focal = nw / (2.0 * math.tan(math.radians(fov) / 2.0))
        depth = resize(raw * (focal / da3.FOCAL_DIVISOR), (h, w))[0].cpu().numpy()
        mask = resize(sky, (h, w))[0].cpu().numpy() < da3.SKY_THRESHOLD
        mask &= np.isfinite(depth) & (depth > 0)
        return {
            "depth": np.where(mask, depth, 0.0).astype(np.float32),
            "normal": None,
            "mask": mask,
            "fov_x": fov,
        }


def fit_multiple(h: int, w: int, long_edge: int, multiple: int) -> tuple[int, int]:
    """(h, w) with the long edge at `long_edge`, both sides multiples of `multiple`."""
    s = long_edge / max(h, w)
    return (
        max(multiple, round(h * s / multiple) * multiple),
        max(multiple, round(w * s / multiple) * multiple),
    )


def normals_from_depth(depth: np.ndarray, fov_x: float) -> np.ndarray:
    """Camera-space normals (H, W, 3) of a metric depth map, towards the camera,
    OpenCV axes; for a check on big flat surfaces, not for delivery. Pixels
    without depth, and the ones next to them, give (0, 0, -1)."""
    h, w = depth.shape
    f = w / (2.0 * math.tan(math.radians(fov_x) / 2.0))
    z = depth.astype(np.float64)
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    p = np.stack([(u + 0.5 - w / 2.0) / f * z, (v + 0.5 - h / 2.0) / f * z, z], axis=-1)
    r = max(1, w // 256)  # wider than the steps left by the resize to plate size
    dx, dy = np.zeros_like(p), np.zeros_like(p)
    dx[:, r:-r] = p[:, 2 * r :] - p[:, : -2 * r]
    dy[r:-r] = p[2 * r :] - p[: -2 * r]
    n = np.cross(dy, dx)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    good = z > 0
    ok = good.copy()
    ok[:, r:-r] &= good[:, 2 * r :] & good[:, : -2 * r]
    ok[r:-r] &= good[2 * r :] & good[: -2 * r]
    ok &= norm[..., 0] > 1e-12
    out = np.where(ok[..., None], n / np.maximum(norm, 1e-12), np.array([0.0, 0.0, -1.0]))
    return out.astype(np.float32)


__all__ = ["REFERENCE_EDGE", "SHARP_EDGE", "DA3MetricPass", "normals_from_depth"]
