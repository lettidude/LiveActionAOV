# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""BiRefNet soft-edge matte refiner (Phase 3 round 1b).

Backend: `ZhengPeng7/BiRefNet` — a high-resolution dichotomous image
segmentation / matting network. **MIT-licensed and commercial-safe**, and
production-proven (CorridorKey uses it internally), which is what makes it
the commercial-clean path to roto-grade *soft* edges — hair, motion blur,
semi-transparency — that SAM 3's hard masks can't give.

This pass reuses RVM's identical refiner machinery (`ingest_artifacts`,
`run_shot`, slot packing into `matte.r/g/b/a`, `emit_artifacts`) by
subclassing `RVMRefinerPass`; only the model and `_refine_instance`
differ. Keeping RVM untouched means zero regression risk to the shipped
default refiner.

### How it differs from RVM
- BiRefNet is **per-frame** (no recurrent state). To get its best edges we
  crop tightly around the SAM 3 mask's bounding box (BiRefNet shines at
  high resolution on a single object), run inference on the crop, paste the
  alpha back, and bound it by the dilated hard mask so it can't pick a
  different salient object inside the crop.
- Because it's per-frame, the `matte.*` channels ARE `smoothable` — the
  flow-guided `temporal_smooth` post pass can stabilise residual flicker
  (RVM, being recurrent, declared none).

`_load_model` / `_refine_instance` / `_birefnet_alpha` are override hooks
so CI can inject a numpy-only fake without pulling BiRefNet weights.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from live_action_aov.core import cancel
from live_action_aov.core.device import pick_device
from live_action_aov.core.pass_base import (
    DeviceSupport,
    License,
    MacSupport,
)
from live_action_aov.core.runtime_env import load_local_first
from live_action_aov.io.channels import (
    CH_MATTE_A,
    CH_MATTE_B,
    CH_MATTE_G,
    CH_MATTE_R,
)
from live_action_aov.passes.matte.rvm import RVMRefinerPass

_log = logging.getLogger(__name__)


class BiRefNetRefinerPass(RVMRefinerPass):
    name = "birefnet_refiner"
    version = "0.1.0"
    license = License(
        spdx="MIT",
        commercial_use=True,
        commercial_tool_resale=True,
        notes=(
            "BiRefNet (ZhengPeng7/BiRefNet*) weights are MIT-licensed — "
            "commercial use granted, no usage gate. CAVEAT for strict client "
            "provenance review: the default 'portrait' weights (and 'matting') "
            "are fine-tuned on research/non-commercial datasets (P3M-10k, and "
            "for matting also Distinctions-646 / AIM-500 / PPM-100). Whether NC "
            "training data encumbers MIT-tagged weights is legally unsettled; "
            "industry ships on the weight licence. The general 'ZhengPeng7/"
            "BiRefNet' (DIS5K) is the most provenance-clean fallback but gives "
            "harder edges. Soft alpha, per-frame — pair with temporal_smooth."
        ),
    )
    device_support = DeviceSupport(
        devices=("cuda", "mps", "cpu"),
        mac=MacSupport.MPS_FP32,
        mac_notes="fp16 is CUDA-only.",
    )

    # Per-frame model → flicker is possible → let the flow-guided smoother
    # stabilise the matte channels (RVM is recurrent and declared none).
    smoothable_channels = [CH_MATTE_R, CH_MATTE_G, CH_MATTE_B, CH_MATTE_A]

    DEFAULT_PARAMS: dict[str, Any] = {
        # Portrait-matting weights by default. Measured A/B on a real plate
        # (woman, fine blonde hair vs dark car): the general 'ZhengPeng7/
        # BiRefNet' (DIS5K) gives a HARD blob (~14% soft in the hair band);
        # 'BiRefNet-portrait' resolves visible soft strands (~21%). Portrait is
        # tuned for people; for rigid objects 'BiRefNet-matting' is the
        # general-purpose soft choice, and 'ZhengPeng7/BiRefNet' is the
        # provenance-clean (but hard) fallback. See the license note re: NC
        # training data before strict client delivery.
        "model_id": "ZhengPeng7/BiRefNet-portrait",
        "infer_size": 1024,  # BiRefNet's native inference resolution
        "precision": "fp16",
        "hard_mask_dilate": "auto",  # adaptive: fraction of object bbox diag (resolution-independent)
        "crop_pad_fraction": 0.12,  # pad the mask bbox before cropping
        # Inward solid core: SMALL and independent of the band radius. The
        # band is for REACH (hair beyond the SAM edge); eroding the core by
        # the same radius destroyed hole-riddled masks (a reflective car:
        # 64px erode of a holey mask = empty core, no interior guarantee).
        "core_erode": 4,
        # Who decides the silhouette:
        # - "sam": BiRefNet only decides the edge band; SAM's (eroded) shape
        #   stays solid inside it. Safe, but a blobby SAM mask (arm gaps
        #   filled in) stays blobby.
        # - "refiner": BiRefNet decides the whole outline; SAM only gates
        #   leaks (`gate_px` around its mask). A frame where BiRefNet keeps
        #   less than `min_area_ratio` of SAM's area falls back to "sam".
        "outline": "sam",
        "gate_px": "auto",  # "auto" = the hard_mask_dilate band
        "min_area_ratio": 0.75,
        # Keep the crop's aspect: grow it to a square with plate context,
        # pad what the frame edge can't give. Squashing a tall person crop
        # into 1024x1024 distorted it ~2.5:1 (field report).
        "keep_aspect": True,
    }

    # ------------------------------------------------------------------
    # Model lifecycle (tests override)
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForImageSegmentation

            model = load_local_first(
                AutoModelForImageSegmentation.from_pretrained,
                str(self.params["model_id"]),
                trust_remote_code=True,
            )
        except ImportError as e:
            # BiRefNet's remote code pulls timm / einops / kornia.
            raise RuntimeError(
                "BiRefNet requires extra dependencies (timm, einops, kornia). "
                "Close the app and run update.bat (update.sh on Linux): it installs what is missing."
            ) from e
        self._device = pick_device(self.device_support)
        self._dtype = (
            torch.float16
            if self.params.get("precision") == "fp16" and self._device.type == "cuda"
            else torch.float32
        )
        model.to(self._device, dtype=self._dtype).eval()
        self._model = model

    # ------------------------------------------------------------------
    # Soft-alpha inference — crop → BiRefNet → paste → bound by mask
    # ------------------------------------------------------------------

    def _birefnet_alpha(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Run BiRefNet on a single RGB crop (H, W, 3) float32 [0,1] →
        alpha (H, W) float32 [0,1] at the crop's resolution."""
        import cv2
        import torch
        from PIL import Image

        size = int(self.params.get("infer_size", 1024))
        h, w = crop_rgb.shape[:2]
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        # Pad to a square (normalised mean = 0) instead of stretching.
        side = max(h, w) if bool(self.params.get("keep_aspect", True)) else 0
        py, px = ((side - h) // 2, (side - w) // 2) if side else (0, 0)
        if side and (h, w) != (side, side):
            sq = np.empty((side, side, 3), np.float32)
            sq[:] = mean
            sq[py : py + h, px : px + w] = np.clip(crop_rgb, 0.0, 1.0)
            crop_rgb = sq
        pil = Image.fromarray((np.clip(crop_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB")
        pil = pil.resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        arr = (arr - mean) / std
        ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self._device, self._dtype)
        with torch.no_grad():
            pred = self._model(ten)[-1].sigmoid().float().cpu().numpy()[0, 0]
        if side:
            pred = cv2.resize(pred, (side, side), interpolation=cv2.INTER_LINEAR)
            return pred[py : py + h, px : px + w].astype(np.float32)
        return cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    def _refine_instance(
        self,
        plate_stack: np.ndarray,
        hard_stack: np.ndarray,
    ) -> np.ndarray:
        """Per-frame: crop around the seed, run BiRefNet, paste + bound.

        Input:  plate_stack (T, H, W, 3) float32 sRGB [0,1];
                hard_stack  (T, H, W)    float32 [0,1].
        Output: (T, H, W) float32 [0,1] soft alpha.
        """
        import cv2

        self._load_model()
        assert self._model is not None
        from live_action_aov.passes.matte.rvm import adaptive_band_px

        T, H, W, _ = plate_stack.shape
        dilate_param = self.params.get("hard_mask_dilate", "auto")
        pad_frac = float(self.params.get("crop_pad_fraction", 0.12))

        out = np.zeros((T, H, W), dtype=np.float32)
        fallbacks = 0
        for t in range(T):
            cancel.stop_point()
            binm = (hard_stack[t] > 0.5).astype(np.uint8)
            if int(binm.sum()) == 0:
                continue
            dilate = (
                adaptive_band_px(binm, 0.16, 8, 64)
                if dilate_param == "auto"
                else max(int(dilate_param), 0)
            )
            kernel = np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8) if dilate > 0 else None
            dil = cv2.dilate(binm, kernel) if kernel is not None else binm
            ys, xs = np.nonzero(dil)
            if xs.size == 0:
                continue
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            pw = int((x1 - x0) * pad_frac)
            ph = int((y1 - y0) * pad_frac)
            x0, x1 = max(0, x0 - pw), min(W, x1 + pw)
            y0, y1 = max(0, y0 - ph), min(H, y1 + ph)
            if bool(self.params.get("keep_aspect", True)):
                # Square crop from real plate context where the frame allows.
                x0, x1, y0, y1 = _square_box(x0, x1, y0, y1, W, H)

            crop = plate_stack[t, y0:y1, x0:x1]
            alpha_crop = self._birefnet_alpha(crop)
            full = np.zeros((H, W), dtype=np.float32)
            full[y0:y1, x0:x1] = alpha_crop
            # Trimap-style combine: the refiner only decides the EDGE BAND.
            # - Outward bound: multiply by the dilated hard mask so BiRefNet
            #   can't leak onto a neighbouring object.
            # - Inward guarantee: the eroded hard core stays solid 1.0 — if
            #   BiRefNet under-segments (misses a limb, dims the interior),
            #   the final mask must NOT erode inside SAM's silhouette. Users
            #   saw exactly that: every model "ate" the mask interior.
            ce = max(int(self.params.get("core_erode", 4)), 0)
            k_core = np.ones((2 * ce + 1, 2 * ce + 1), np.uint8) if ce else None
            core = cv2.erode(binm, k_core) if k_core is not None else binm
            bounded = np.clip(
                np.maximum(full * dil.astype(np.float32), core.astype(np.float32)),
                0.0,
                1.0,
            )
            out[t] = bounded
            if str(self.params.get("outline", "sam")) == "refiner":
                gp = self.params.get("gate_px", "auto")
                g = dilate if str(gp) == "auto" else max(int(gp), 0)
                gate = (
                    cv2.dilate(binm, np.ones((2 * g + 1, 2 * g + 1), np.uint8)) if g > 0 else binm
                )
                free = np.clip(full * gate.astype(np.float32), 0.0, 1.0)
                # Safety net: BiRefNet lost the subject on this frame (a pole
                # across it, a limb it doesn't believe) -> SAM-bounded result.
                ratio = float((free > 0.5).sum()) / max(int(binm.sum()), 1)
                if ratio >= float(self.params.get("min_area_ratio", 0.75)):
                    out[t] = free
                else:
                    fallbacks += 1
        if fallbacks:
            _log.info(
                "BiRefNet outline: %d/%d frames kept less than %.0f%% of SAM's area - "
                "used the SAM-bounded edge there.",
                fallbacks,
                T,
                100 * float(self.params.get("min_area_ratio", 0.75)),
            )
        return out


def _square_box(x0: int, x1: int, y0: int, y1: int, W: int, H: int) -> tuple[int, int, int, int]:
    """Grow a box to a square around its centre, shifted/clamped to the frame."""
    side = min(max(x1 - x0, y1 - y0), max(W, H))

    def span(a: int, b: int, n: int) -> tuple[int, int]:
        s = min(side, n)
        lo = max(0, min((a + b - s) // 2, n - s))
        return lo, lo + s

    nx0, nx1 = span(x0, x1, W)
    ny0, ny1 = span(y0, y1, H)
    return nx0, nx1, ny0, ny1


__all__ = ["BiRefNetRefinerPass"]
