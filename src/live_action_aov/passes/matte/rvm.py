# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Robust Video Matting refiner (spec §13.1 Phase 3).

Backend: `PeterL1n/RobustVideoMatting` — a light recurrent network that
turns a hard mask + RGB plate into a soft alpha matte. GPL-3.0 (code and
weights, fetched by torch.hub, never bundled); its mattes may be used in paid work.
The non-commercial MatAnyone 2 refiner (Round 2) will drop in behind the
same contract (same `requires_artifacts`, same emitted channels).

Pipeline:
1. SAM 3 runs upstream and publishes:
   - `sam3_hard_masks`: per-track `{label, frames, stack (T, H, W)}`
   - `sam3_instances` : ranked hero list with pre-assigned RGBA slots
2. The refiner's `ingest_artifacts` stashes both.
3. `run_shot` reads every plate frame, then for each hero slot:
   - Grabs the track's hard-mask stack
   - Calls `_refine_instance(plate_stack, hard_stack)` → soft alpha (T, H, W)
   - Writes the soft alpha into the channel corresponding to the hero's slot
     (`matte.r` / `matte.g` / `matte.b` / `matte.a`)
4. Frames where an instance is absent receive zeros (per-clip slot lock from
   the Phase 3 brainstorm — slots never change identity mid-shot, but a
   track may leave screen).

The refiner is deliberately the last-step packer (brainstorm §5): no
separate "packing pass", `matte.*` channels are emitted directly here.

Test plumbing mirrors the other VIDEO_CLIP passes: `_load_model` and
`_refine_instance` are override hooks so CI can inject a fake that turns a
hard mask into a "softened" alpha (e.g. a Gaussian blur) without importing
torch or pulling RVM weights.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from live_action_aov.core import cancel
from live_action_aov.core.device import pick_device
from live_action_aov.core.pass_base import (
    ChannelSpec,
    DeviceSupport,
    License,
    MacSupport,
    PassType,
    TemporalMode,
    UtilityPass,
)
from live_action_aov.io.channels import (
    CH_MATTE_A,
    CH_MATTE_B,
    CH_MATTE_G,
    CH_MATTE_R,
    mask_channel,
    object_channel,
)
from live_action_aov.passes.matte.boxmask import stack_box

# Canonical slot -> channel name mapping. Kept here (not in channels.py) so
# rank.py remains a pure-Python helper with no dependency on the writer's
# channel contract.
_log = logging.getLogger(__name__)

_SLOT_TO_CHANNEL: dict[str, str] = {
    "r": CH_MATTE_R,
    "g": CH_MATTE_G,
    "b": CH_MATTE_B,
    "a": CH_MATTE_A,
}


def apply_edge_guardrail(
    soft: np.ndarray, hard: np.ndarray, threshold: float = 0.40
) -> tuple[np.ndarray, bool]:
    """Single-frame sanity guardrail (see run_shot): if the refined edge
    band diverges wildly from a feathered hard edge, return the feathered
    edge instead. Returns (alpha, tripped)."""
    import cv2

    binm = (hard > 0.5).astype(np.uint8)
    if int(binm.sum()) == 0:
        return soft, False
    band_px = adaptive_band_px(binm, 0.16, 6, 64)
    kb = np.ones((2 * band_px + 1, 2 * band_px + 1), np.uint8)
    # Small, band-independent core: eroding by the band radius destroys
    # hole-riddled masks (reflective car). 4px keeps the object solid.
    kc = np.ones((9, 9), np.uint8)
    core_m = cv2.erode(binm, kc)
    band = (cv2.dilate(binm, kb) > 0) & (core_m == 0)
    if not band.any():
        return soft, False
    # Tight fallback edge: a few px of feather, NOT band-sized mush.
    feathered = cv2.GaussianBlur(binm.astype(np.float32), (0, 0), 3.0)
    if threshold < 0:  # forced: caller wants the feathered edge regardless
        return np.clip(np.maximum(feathered, core_m.astype(np.float32)), 0.0, 1.0), True
    tripped = False
    # Engine erased the object? (near-zero where SAM is confidently solid)
    if core_m.any() and float(soft[core_m > 0].mean()) < 0.6:
        tripped = True
    else:
        divergence = float(np.abs(soft[band] - feathered[band]).mean())
        tripped = divergence > threshold
    if not tripped:
        return soft, False
    return np.clip(np.maximum(feathered, core_m.astype(np.float32)), 0.0, 1.0), True


def clean_mask_specks(mask: np.ndarray, min_frac: float = 0.02, min_px: int = 12) -> np.ndarray:
    """Denoise a SAM hard mask: drop tiny DETACHED islands and fill tiny
    interior holes — both smaller than `min_frac` of the largest island
    (and at least `min_px`). SAM routinely sprinkles speck islands and
    pepper holes on reflective/dark objects; they are noise 99% of the
    time and derail the refiners (a band around every speck). Legit
    secondary regions (a limb split by occlusion) are far above 2% and
    survive. Returns uint8 0/1."""
    import cv2

    binm = (mask > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    if n <= 1:
        return binm
    areas = stats[1:, cv2.CC_STAT_AREA]
    # Relative threshold with an ABSOLUTE CAP: on a frame-filling object
    # (a car, ~500k px) an uncapped 2% is ~10k px and starts eating
    # legitimate structures. Specks are small in absolute terms too.
    main = float(areas.max())
    thr = int(np.clip(main * min_frac, min_px, 400))
    keep = np.zeros_like(binm)
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) >= thr:
            keep[lab == i] = 1
    # Fill interior holes below the same threshold (not touching the frame
    # border — border-touching background is legitimate outside).
    h, w = keep.shape
    inv = (1 - keep).astype(np.uint8)
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    # Holes get an even tighter cap: filling a "hole" the size of a car
    # window or the gap between an arm and the body destroys real
    # structure (field regression). Only true pinholes are noise.
    hole_thr = min(thr, 200)
    for i in range(1, n2):
        if int(stats2[i, cv2.CC_STAT_AREA]) < hole_thr:
            x = int(stats2[i, cv2.CC_STAT_LEFT])
            y = int(stats2[i, cv2.CC_STAT_TOP])
            ww = int(stats2[i, cv2.CC_STAT_WIDTH])
            hh = int(stats2[i, cv2.CC_STAT_HEIGHT])
            if x > 0 and y > 0 and x + ww < w and y + hh < h:
                keep[lab2 == i] = 1
    return keep


def _median_height(track: dict[str, Any]) -> float:
    """Median box height (plate px) of a track over the frames it is in."""
    st = track.get("stack")
    hs = [stack_box(st, k).height for k in range(len(track.get("frames") or []))]
    hs = [h for h in hs if h > 0]
    return float(np.median(hs)) if hs else 0.0


def _paint_antialiased(
    acc: np.ndarray, track: dict[str, Any], frame_to_local: dict[int, int]
) -> None:
    """max() a track's hard mask, lightly anti-aliased, into acc (T, H, W)."""
    import cv2

    st = track.get("stack")
    for k, fr in enumerate(track.get("frames") or []):
        li = frame_to_local.get(int(fr))
        if li is None:
            continue
        bm = stack_box(st, k)
        if not bm.crop.size:
            continue
        y0, x0, y1, x1 = bm.box
        p = 2
        py0, px0 = max(0, y0 - p), max(0, x0 - p)
        py1, px1 = min(acc.shape[1], y1 + p), min(acc.shape[2], x1 + p)
        hard = bm.window(py0, px0, py1, px1).astype(np.float32)
        # Solid inside, a soft half-pixel outside: an anti-aliased edge.
        soft = np.maximum(cv2.GaussianBlur(hard, (0, 0), 0.6), hard)
        np.maximum(acc[li, py0:py1, px0:px1], soft, out=acc[li, py0:py1, px0:px1])


def adaptive_band_px(mask: np.ndarray, frac: float, min_px: int, max_px: int) -> int:
    """Resolution-independent edge-band width: a fraction of sqrt(mask
    AREA), clamped. Area (not bbox diagonal) so long-THIN objects (a rifle)
    get a band matched to their thickness — the bbox diagonal of a thin
    object is huge and produced comically wide halos."""
    area = float(np.count_nonzero(mask))
    if area <= 0:
        return min_px
    return int(np.clip(frac * np.sqrt(area), min_px, max_px))


#: Slot -> Cryptomatte table fields the SAM pass puts on each hero; carried
#: into `matte_heroes` so the sidecar header can name the slot's crypto object.
SLOT_TABLE_KEYS = ("crypto_name", "crypto_id", "mean_area")


def slot_table_fields(hero: dict[str, Any]) -> dict[str, Any]:
    return {k: hero[k] for k in SLOT_TABLE_KEYS if k in hero}


class RVMRefinerPass(UtilityPass):
    name = "rvm_refiner"
    version = "0.1.0"
    license = License(
        spdx="GPL-3.0-only",
        commercial_use=True,
        commercial_tool_resale=False,
        notes=(
            "Robust Video Matting (PeterL1n/RobustVideoMatting) code and weights "
            "are GPL-3.0 (declared MIT here until 2026-11-10, which was wrong). "
            "Running it and delivering its mattes in paid work is allowed; the GPL "
            "is about redistributing the model code. It is fetched from its own "
            "repository by torch.hub at first use and is not part of "
            "LiveActionAOV: do not ship it inside a closed bundle. Sidecars stamp "
            "`liveaov/matte/commercial = true` so downstream QC can "
            "distinguish them from MatAnyone 2 (NTU-S-Lab-1.0, NC) deliverables."
        ),
    )
    device_support = DeviceSupport(
        devices=("cuda", "mps", "cpu"),
        mac=MacSupport.MPS_FP32,
        mac_notes="fp16 is CUDA-only.",
    )
    pass_type = PassType.SEMANTIC
    temporal_mode = TemporalMode.VIDEO_CLIP
    input_colorspace = "srgb_display"

    produces_channels = [
        ChannelSpec(name=CH_MATTE_R, description="Hero matte slot R (soft alpha)"),
        ChannelSpec(name=CH_MATTE_G, description="Hero matte slot G (soft alpha)"),
        ChannelSpec(name=CH_MATTE_B, description="Hero matte slot B (soft alpha)"),
        ChannelSpec(name=CH_MATTE_A, description="Hero matte slot A (soft alpha)"),
    ]

    # Hard DAG dep: SAM 3 (or any future detector that emits the same
    # artifact schema) must run first.
    requires_artifacts = ["sam3_hard_masks", "sam3_instances"]
    provides_artifacts = ["matte_heroes"]
    # Objects, hero slots and layer order come from the whole-clip SAM
    # artifact; the refine itself is local in time. What still differs
    # between two windows (a recurrent state, a per-call level) is
    # cross-faded after each cut.
    window_safe = True
    window_crossfade = True

    # RVM's recurrent state already blends across frames; extra smoothing
    # would just soften edges. No smoothable channels.
    smoothable_channels: list[str] = []

    @classmethod
    def stabilisable_for(cls, params: dict[str, Any]) -> list[str]:
        """The packed `matte.*`, plus every soft `mask.*` this refiner writes
        when it refines all masks (they are the same mattes, kept in step)."""
        chans = super().stabilisable_for(params)
        if params.get("refine_all_masks"):
            chans = [*chans, "mask.*"]
        return chans

    DEFAULT_PARAMS: dict[str, Any] = {
        "model_id": "PeterL1n/RobustVideoMatting",
        "variant": "mobilenetv3",  # "mobilenetv3" | "resnet50"
        "inference_short_edge": 512,  # RVM is tolerant; keep it light
        "precision": "fp16",
        "downsample_ratio": 0.25,  # RVM README default for <=2K input
        "hard_mask_dilate": 3,  # grow the seed mask by N pixels
        # before multiplying the plate —
        # gives RVM a little context around
        # the hard boundary to refine.
        # Refine EVERY tracked object's edges (not just the 4 hero slots) and
        # emit soft `mask.<label>` channels that replace SAM 3's hard ones.
        # Off by default — it costs one refine per track, so a 12-object shot
        # is ~3x the hero-only cost. The premium "all-objects soft" delivery.
        "refine_all_masks": False,
        # Objects smaller than this (median box height, plate px) are not
        # edge-refined in all-masks mode: a 40 px person in a crowd has no
        # hair edge to save, and a crowd of 200 refined one by one took far
        # longer than the rest of the job. Their SAM mask goes into
        # `mask.<label>` with a light anti-alias. Hero slots are always
        # refined. "auto" = 8% of the plate height, but never under 96 px
        # (86 -> 96 px at 1080, 155 at 4K): on a 1K proxy, 40-90 px people
        # came out as soft halos with the sand between them. 0 = refine all.
        "refine_min_px": "auto",
        # One soft matte per refined object, `mask_object.<label>_<id>`, named
        # like its Cryptomatte object, so the soft and the hard ID matte of an
        # actor line up by name in comp. Off = only matte.rgba + mask.<label>.
        "object_channels": False,
    }

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        for k, v in self.DEFAULT_PARAMS.items():
            self.params.setdefault(k, v)
        self._model: Any = None
        self._device: Any = None
        self._dtype: Any = None
        # Populated by ingest_artifacts (shot-scoped; reset per shot because
        # the executor rebuilds the instance for every shot).
        self._hard_masks: dict[int, dict[str, Any]] = {}
        self._heroes: list[dict[str, Any]] = []
        # Published by run_shot, read by emit_artifacts.
        self._refined: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Artifact ingestion — pull SAM 3's outputs before run_shot.
    # ------------------------------------------------------------------

    def ingest_artifacts(self, artifacts: dict[str, dict[int, Any]]) -> None:
        hard = artifacts.get("sam3_hard_masks") or {}
        # `sam3_hard_masks` is shot-level, stored under a single frame key.
        # Unwrap to `dict[track_id, {"label", "frames", "stack"}]`.
        if hard:
            self._hard_masks = next(iter(hard.values())) or {}
        heroes = artifacts.get("sam3_instances") or {}
        if heroes:
            self._heroes = list(next(iter(heroes.values())) or [])

    # ------------------------------------------------------------------
    # Model lifecycle (tests override)
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        if self._model is not None:
            return
        import torch

        from live_action_aov.core.downloads import named_reason

        # RVM is not on the HF transformers registry — it's usually loaded
        # via `torch.hub.load('PeterL1n/RobustVideoMatting', variant)`. We
        # prefer torch.hub so there's no extra dep beyond the torch stack.
        variant = str(self.params.get("variant", "mobilenetv3"))
        with named_reason("Robust Video Matting"):
            model = torch.hub.load(
                "PeterL1n/RobustVideoMatting",
                variant,
                trust_repo=True,
                skip_validation=True,
            )
        self._device = pick_device(self.device_support)
        self._dtype = (
            torch.float16
            if self.params.get("precision") == "fp16" and self._device.type == "cuda"
            else torch.float32
        )
        model.to(self._device, dtype=self._dtype).eval()
        self._model = model

    def _refine_instance(
        self,
        plate_stack: np.ndarray,
        hard_stack: np.ndarray,
    ) -> np.ndarray:
        """Turn a hard per-instance mask stack into a soft alpha stack.

        Input shapes:
            plate_stack: (T, H, W, 3) float32 sRGB in [0, 1]
            hard_stack:  (T, H, W)    float32 in [0, 1]
        Output:
            (T, H, W) float32 in [0, 1]

        ### Recipe: "plate-masking sandwich"

        RVM is a generic image-matting network; it doesn't accept a prior
        hard mask as a direct conditioning input. The workaround is to
        multiply the hard mask into the plate *before* inference, so the
        network only sees pixels inside (a slightly dilated version of)
        the seed region. Then the output alpha is bound by the same
        dilated mask so RVM can't hallucinate matte outside the seed.

        Steps:
        1. Upload hard mask to GPU, dilate by ``hard_mask_dilate`` pixels
           via a max-pool — this gives RVM a little context around the
           hard edge so its refinement has somewhere to grow from.
        2. Per-frame recurrent loop: mask the plate, forward through RVM
           (carrying ``r1..r4`` across frames — this is where temporal
           consistency comes from), clip the alpha to [0, 1], multiply
           back by the dilated mask.
        3. Stack the per-frame alphas into an (T, H, W) float32 array.

        Tests override this with a numpy-only fake so we don't need
        torch.hub weights on CI.
        """
        import torch
        import torch.nn.functional as F

        self._load_model()
        assert self._model is not None
        device = self._device
        dtype = self._dtype

        T, H, W, _ = plate_stack.shape
        dilate_px = max(int(self.params.get("hard_mask_dilate", 3)), 0)
        downsample_ratio = float(self.params.get("downsample_ratio", 0.25))

        # (T, 1, H, W) on-device copy of the hard mask, dilated via a
        # max-pool. Dilation on GPU avoids pulling scipy/cv2 into the
        # hot path. Kernel size 2k+1 keeps the mask centred.
        hard_t = torch.from_numpy(hard_stack).to(device=device, dtype=dtype).unsqueeze(1)
        if dilate_px > 0:
            k = 2 * dilate_px + 1
            dilated_t = F.max_pool2d(hard_t, kernel_size=k, stride=1, padding=dilate_px)
        else:
            dilated_t = hard_t

        # Empty-mask fast path: if every frame's seed is all-zero, RVM
        # would just refine nothing. Skip the forward pass entirely.
        if float(dilated_t.sum().item()) == 0.0:
            return np.zeros((T, H, W), dtype=np.float32)

        r1 = r2 = r3 = r4 = None
        out_alpha = np.empty((T, H, W), dtype=np.float32)

        for t in range(T):
            cancel.stop_point()
            # (1, 3, H, W) frame, masked by the (possibly dilated) seed.
            # Clip to [0, 1] — RVM was trained on sRGB display values and
            # produces zero / garbage alpha on scene-referred plates that
            # occasionally exceed 1.0. (Our plates are already sRGB-ish,
            # but the HDR headroom in the test plate generator pushes
            # highlights to ~2.3; a cheap clamp here is the robust fix.)
            frame_np = plate_stack[t]
            frame_t = (
                torch.from_numpy(frame_np)
                .to(device=device, dtype=dtype)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .clamp_(0.0, 1.0)
            )
            mask_t = dilated_t[t : t + 1]  # (1, 1, H, W)
            masked_frame = frame_t * mask_t

            with torch.no_grad():
                fgr, pha, r1, r2, r3, r4 = self._model(
                    masked_frame,
                    r1,
                    r2,
                    r3,
                    r4,
                    downsample_ratio=downsample_ratio,
                )
            # Bound the alpha by the dilated seed so RVM can't leak
            # matte into the background beyond our context band.
            pha = (pha * mask_t).clamp_(0.0, 1.0)
            out_alpha[t] = pha.squeeze(0).squeeze(0).float().cpu().numpy()

        # Inward guarantee (trimap-style, mirrors birefnet.py): the refiner
        # only shapes the EDGE BAND. The eroded hard core stays solid 1.0 so
        # an under-segmenting model can't eat the interior of SAM's mask.
        import cv2

        er_k = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8) if dilate_px > 0 else None
        for t in range(T):
            binm = (hard_stack[t] > 0.5).astype(np.uint8)
            core = cv2.erode(binm, er_k) if er_k is not None else binm
            out_alpha[t] = np.maximum(out_alpha[t], core.astype(np.float32))

        return out_alpha

    # ------------------------------------------------------------------
    # Per-frame lifecycle is unused — refinement is shot-level. We still
    # implement the abstract methods because the ABC requires them.
    # ------------------------------------------------------------------

    def preprocess(self, frames: np.ndarray) -> Any:
        return frames

    def infer(self, tensor: Any) -> Any:
        return tensor

    def postprocess(self, tensor: Any) -> dict[str, np.ndarray]:
        return {}

    # ------------------------------------------------------------------
    # Shot-level: loop heroes × frames, pack into matte.r/g/b/a
    # ------------------------------------------------------------------

    def _trust_outline(self) -> bool:
        """True when this engine decides the outline itself (not SAM's edge):
        the edge guardrail is then skipped. Subclasses override."""
        return str(self.params.get("outline", "sam")) == "refiner"

    def _skip_refine(self, track_id: int, track: dict[str, Any]) -> bool:
        """Engine hook, all-masks mode: True = do not refine this (non-hero,
        non-part) track, keep SAM's mask with a light anti-alias instead.
        The engine logs why. Default: refine everything."""
        return False

    def _refine_track(
        self,
        track: dict[str, Any],
        frames: np.ndarray,
        frame_to_local: dict[int, int],
        n_frames: int,
        plate_h: int,
        plate_w: int,
        track_id: int,
    ) -> tuple[np.ndarray, list[int]]:
        """Build a track's dense hard-mask stack, refine it to soft alpha,
        and zero frames where the instance is absent. Returns (soft, frames)."""
        track_frames: list[int] = list(track.get("frames") or [])
        # Keep the track's native dtype — SAM 3 ships uint8 (0/1) since
        # v0.5.2 precisely so consumers don't balloon host RAM; casting the
        # whole (T, H, W) stack to float32 here would 4x it again (a real
        # 129-frame 1920-proxy track is ~1.2 GB in float32 vs 0.3 GB uint8).
        # Torch/cv2 downstream cast per-frame where needed.
        track_stack: np.ndarray = np.asarray(track.get("stack"))
        if track_stack.ndim != 3 or track_stack.shape[0] != len(track_frames):
            raise ValueError(
                f"sam3_hard_masks[{track_id}] stack has shape {track_stack.shape}, "
                f"expected (T={len(track_frames)}, H, W)"
            )
        dense_hard = np.zeros((n_frames, plate_h, plate_w), dtype=track_stack.dtype)
        for k, f in enumerate(track_frames):
            local = frame_to_local.get(int(f))
            if local is None:
                continue
            dense_hard[local] = track_stack[k]

        # Speck/hole cleanup before the engine sees the mask (param
        # `clean_specks`, on by default; `speck_frac` tunes the threshold).
        if bool(self.params.get("clean_specks", True)):
            frac = float(self.params.get("speck_frac", 0.02))
            for i in range(n_frames):
                if dense_hard[i].any():
                    dense_hard[i] = clean_mask_specks(dense_hard[i], frac).astype(dense_hard.dtype)

        soft = self._refine_instance(frames, dense_hard)
        if soft.shape != dense_hard.shape:
            raise ValueError(
                f"_refine_instance({track_id}) returned shape {soft.shape}, "
                f"expected {dense_hard.shape}"
            )
        soft = np.clip(soft.astype(np.float32, copy=False), 0.0, 1.0)
        # Zero frames where the original hard mask was absent — the refiner can
        # hallucinate alpha in bordering frames; the per-clip slot lock says
        # "if the instance isn't there, the slot is zero".
        present = dense_hard.sum(axis=(1, 2)) > 0.0
        soft[~present] = 0.0

        # --- Sanity guardrail: never ship a "by luck" edge -----------------
        # Category-biased engines (portrait weights on a car, salient-object
        # nets on unfamiliar content) can output near-0 or near-1 garbage in
        # the edge band. If the refined band diverges wildly from the hard
        # edge, fall back to a FEATHERED HARD EDGE for that frame: honest and
        # soft instead of random. Trimap/chroma engines rarely trip this.
        # Not when the refiner owns the outline ("refiner" mode): departing
        # from SAM's edge is the point there, and it has its own area net.
        if bool(self.params.get("fallback_feather", True)) and not self._trust_outline():
            thresh = float(self.params.get("fallback_threshold", 0.40))
            # Decide per TRACK, not per frame: a per-frame decision made the
            # edge FLIP between engine output and feathered fallback across
            # frames (visible boiling) and spammed one warning per frame.
            # First measure which frames would trip, then apply ONE
            # consistent treatment to the whole track.
            tripped_frames: list[int] = []
            candidates: dict[int, np.ndarray] = {}
            for i in range(n_frames):
                if not present[i]:
                    continue
                fixed, tripped = apply_edge_guardrail(soft[i], dense_hard[i], thresh)
                candidates[i] = fixed
                if tripped:
                    tripped_frames.append(i)
            n_present = int(present.sum())
            if tripped_frames and n_present:
                frac = len(tripped_frames) / n_present
                if frac >= 0.25:
                    # The engine is unreliable on this object: feather EVERY
                    # frame for a temporally consistent (if plainer) edge.
                    for i in range(n_frames):
                        if present[i]:
                            soft[i], _ = apply_edge_guardrail(
                                soft[i], dense_hard[i], threshold=-1.0
                            )
                    treatment = "feathered hard edge on ALL frames"
                else:
                    for i in tripped_frames:
                        soft[i] = candidates[i]
                    treatment = "feathered those frames"
                _log.warning(
                    "refiner diverged from the hard edge on track %d for "
                    "%d/%d frames — %s (engine likely does not understand "
                    "this object; try ViTMatte or the chroma key for "
                    "non-person objects).",
                    track_id,
                    len(tripped_frames),
                    n_present,
                    treatment,
                )
        refined_frames = sorted(int(f) for f in track_frames if int(f) in frame_to_local)
        return soft, refined_frames

    def run_shot(
        self,
        reader: Any,
        frame_range: tuple[int, int],
    ) -> dict[int, dict[str, np.ndarray]]:
        first, last = frame_range
        n_frames = last - first + 1
        frames = np.stack([reader.read_frame(f)[0] for f in range(first, last + 1)], axis=0).astype(
            np.float32, copy=False
        )
        plate_h, plate_w = int(frames.shape[1]), int(frames.shape[2])
        frame_to_local = {f: i for i, f in enumerate(range(first, last + 1))}

        # Hero slots → matte.r/g/b/a. Any slot without a hero stays transparent.
        channel_stacks: dict[str, np.ndarray] = {
            ch: np.zeros((n_frames, plate_h, plate_w), dtype=np.float32)
            for ch in _SLOT_TO_CHANNEL.values()
        }
        refine_all = bool(self.params.get("refine_all_masks", False))
        # `mask.<label>` soft accumulators (union-by-label), only in all-masks
        # mode. Built one track at a time so peak host RAM is bounded by the
        # number of distinct labels, not the number of tracks.
        label_soft: dict[str, np.ndarray] = {}

        hero_slot = {int(h["track_id"]): str(h.get("slot", "")) for h in self._heroes}
        hero_meta = {int(h["track_id"]): h for h in self._heroes}

        # Which tracks to refine: heroes always (for matte.rgba); every tracked
        # object too when refine_all. Heroes first so matte.rgba is deterministic.
        hero_ids = [int(h["track_id"]) for h in self._heroes]
        if refine_all:
            seen = set(hero_ids)
            order = hero_ids + [t for t in self._hard_masks if t not in seen]
        else:
            order = hero_ids

        self._refined = []
        # Heroes whose hard-mask artifact is missing: record for QC, leave zeros.
        for h in self._heroes:
            if self._hard_masks.get(int(h["track_id"])) is None:
                self._refined.append({**h, "refined_frames": [], "missing_hard_mask": True})

        # --- Inter-object exclusion (overlap fix) -------------------------
        # Each object is refined independently, and its dilated context band
        # can reach OVER a neighbouring object's hard mask. The refiner then
        # sees the neighbour's foreground-looking pixels and claims them too
        # -> two mattes carry alpha in the same region and the roto breaks
        # exactly where objects touch (field report). Fix: pixels that
        # confidently belong to ANOTHER tracked object are zeroed out of this
        # object's soft alpha. A small erode on the neighbour mask leaves a
        # 1-2px mixing seam so genuinely shared edge pixels can still blend.
        # `occupancy` counts, per pixel, how many tracks' (eroded) hard masks
        # cover it; "other objects" for track A = occupancy minus A's own.
        exclude_others = bool(self.params.get("exclude_other_instances", True))
        # The neighbour's mask is eroded before excluding, so this object keeps
        # its soft edge for that far INTO the neighbour (hair over the car).
        # "auto" matches the matte layering seam width (1% of the long edge):
        # the layering post then holds the back object out with that edge.
        # Beyond it, alpha over a neighbour is a leak and is zeroed.
        ne = self.params.get("neighbor_exclude_erode", "auto")
        neighbor_erode = (
            max(3, round(0.01 * max(plate_h, plate_w))) if str(ne) == "auto" else max(int(ne), 0)
        )
        occupancy: np.ndarray | None = None
        if exclude_others and len(self._hard_masks) > 1:
            import cv2

            nk = (
                np.ones((2 * neighbor_erode + 1, 2 * neighbor_erode + 1), np.uint8)
                if neighbor_erode
                else None
            )

            def _paint_core(dst: np.ndarray, tr: dict[str, Any], erode: bool = True) -> None:
                """Add a track's (eroded) hard mask into `dst`, box by box."""
                st = tr.get("stack")
                pad = neighbor_erode + 1
                for k_i, fr in enumerate(tr.get("frames") or []):
                    li = frame_to_local.get(int(fr))
                    if li is None:
                        continue
                    bm = stack_box(st, k_i)
                    if not bm.crop.size:
                        continue
                    c = bm.crop
                    if erode and nk is not None:
                        c = cv2.erode(np.pad(c, pad), nk)[pad:-pad, pad:-pad]
                    y0, x0, y1, x1 = bm.box
                    dst[li, y0:y1, x0:x1] += c

            def _dense_core(tr: dict[str, Any], erode: bool = True) -> np.ndarray:
                dense = np.zeros((n_frames, plate_h, plate_w), dtype=np.uint8)
                _paint_core(dense, tr, erode)
                return dense

            occupancy = np.zeros((n_frames, plate_h, plate_w), dtype=np.uint8)
            for tr in self._hard_masks.values():
                _paint_core(occupancy, tr)

        # Part -> whole ("hair" inside "person"): they overlap by design, so
        # neither is the other's neighbour, and a whole's alpha is not scaled
        # against its parts' (they are not meant to add up).
        parent_of = {
            int(t): int(tr["parent"])
            for t, tr in self._hard_masks.items()
            if tr.get("parent") is not None and int(tr["parent"]) in self._hard_masks
        }
        # A label with ANY part track is a part label: a stray, unrelated
        # "hair" detection elsewhere in frame used to make the whole label
        # independent, and seam normalisation then split the person's hair
        # 50/50 with the person (field report, PF0100-02).
        part_labels = {str(self._hard_masks[t].get("label", "")) for t in parent_of}

        # Per-object engine routing: when `only_labels` is set, this refiner
        # instance touches ONLY tracks whose label is in the set — several
        # refiner passes can then split the objects between them (each object
        # refined by exactly one engine, no channel collisions).
        only_labels = self.params.get("only_labels")
        only = {str(x) for x in only_labels} if only_labels else None
        skip_labels = self.params.get("skip_labels")
        skip = {str(x) for x in skip_labels} if skip_labels else set()
        pack_heroes = bool(self.params.get("pack_heroes", True))

        def _wanted(tid: int) -> bool:
            tr = self._hard_masks.get(tid)
            if tr is None:
                return False
            lbl = str(tr.get("label", ""))
            return (only is None or lbl in only) and lbl not in skip

        # Parts are CUT from their whole's alpha (not refined on their own):
        # the outer edge (hair strands, motion blur) is the whole's matte, the
        # inner seams between parts come from SAM. Refining "hair" or "jacket"
        # alone gave every part its own, disagreeing outline (field report).
        from_whole = bool(self.params.get("parts_from_whole", True))
        cut_parts = {t for t, p in parent_of.items() if from_whole and _wanted(p) and p in order}
        order = [t for t in order if t not in cut_parts] + [t for t in order if t in cut_parts]
        whole_soft: dict[int, np.ndarray] = {}
        rmp = self.params.get("refine_min_px", "auto")
        refine_min = max(96, round(0.08 * plate_h)) if str(rmp) == "auto" else int(rmp)
        n_small = 0
        n_skipped = 0
        # `object_channels`: each refined object's soft matte, kept as a box
        # crop per frame {local frame: (y0, x0, crop)} until the emit.
        want_objects = bool(self.params.get("object_channels", False))
        object_soft: dict[str, dict[int, tuple[int, int, np.ndarray]]] = {}

        def _keep_object(tid: int, tr: dict[str, Any], stack: np.ndarray) -> None:
            name = object_channel(f"{tr.get('label', 'object')}_{tid}")
            crops = object_soft.setdefault(name, {})
            for i in range(n_frames):
                nz = np.nonzero(stack[i] > 0)
                if not nz[0].size:
                    continue
                y0, y1 = int(nz[0].min()), int(nz[0].max()) + 1
                x0, x1 = int(nz[1].min()), int(nz[1].max()) + 1
                crops[i] = (y0, x0, np.array(stack[i, y0:y1, x0:x1], np.float32))

        for track_id in order:
            track = self._hard_masks.get(track_id)
            if track is None or not _wanted(track_id):
                continue
            # All-masks mode only, never a hero / a part / a whole: SAM's
            # edge, lightly anti-aliased, instead of a refine - for an object
            # too small to have an edge worth saving, or one the engine says
            # it should not touch (`_skip_refine`: LTX skips scenery).
            if (
                refine_all
                and track_id not in hero_slot
                and track_id not in parent_of
                and track_id not in set(parent_of.values())
            ):
                small = refine_min > 0 and _median_height(track) < refine_min
                if small or self._skip_refine(track_id, track):
                    if want_objects:
                        one = np.zeros((n_frames, plate_h, plate_w), np.float32)
                        _paint_antialiased(one, track, frame_to_local)
                        _keep_object(track_id, track, one)
                        del one
                    label = str(track.get("label", "") or "")
                    if label:
                        acc = label_soft.setdefault(
                            label, np.zeros((n_frames, plate_h, plate_w), np.float32)
                        )
                        _paint_antialiased(acc, track, frame_to_local)
                        if small:
                            n_small += 1
                        else:
                            n_skipped += 1
                    continue
            if track_id in cut_parts and parent_of[track_id] in whole_soft:
                soft, refined_frames = self._cut_part(
                    track_id, parent_of, whole_soft, frame_to_local, n_frames, plate_h, plate_w
                )
            else:
                soft, refined_frames = self._refine_track(
                    track, frames, frame_to_local, n_frames, plate_h, plate_w, track_id
                )
            if occupancy is not None and track_id not in cut_parts:
                own = _dense_core(track)
                # Exclusion applies ONLY OUTSIDE this object's own hard mask:
                # it exists to stop the refine band leaking over a NEIGHBOUR.
                # Inside the object's own SAM mask, SAM says "this is mine" —
                # even if another track ALSO covers it (the same subject
                # tracked twice: a click 'ARM' + the concept 'person').
                # Excluding there hollowed both duplicates to edge rings
                # (field bug: mask.ARM delivered as an outline).
                own_solid = _dense_core(track, erode=False)
                others = occupancy - own
                for rel in [parent_of.get(track_id)] + [
                    c for c, p in parent_of.items() if p == track_id
                ]:
                    if rel is not None and rel in self._hard_masks:
                        others = others - np.minimum(_dense_core(self._hard_masks[rel]), others)
                # Fade out over `neighbor_erode` px into the neighbour's core
                # instead of a hard cut: a flyaway strand over the wall used to
                # end on a straight edge.
                for i in range(n_frames):
                    hit = (others[i] > 0) & (own_solid[i] == 0)
                    if not hit.any():
                        continue
                    depth = cv2.distanceTransform((others[i] > 0).astype(np.uint8), cv2.DIST_L2, 3)
                    kill = np.clip(depth / max(neighbor_erode, 1), 0.0, 1.0)
                    soft[i] = np.where(hit, soft[i] * (1.0 - kill), soft[i])
            if track_id in set(parent_of.values()):
                whole_soft[track_id] = soft
            if want_objects:
                _keep_object(track_id, track, soft)
            label = str(track.get("label", "") or "")
            slot = hero_slot.get(track_id, "")
            channel = _SLOT_TO_CHANNEL.get(slot)
            is_hero = channel is not None and pack_heroes
            if channel is not None and pack_heroes:
                channel_stacks[channel] = soft
                h = hero_meta[track_id]
                self._refined.append(
                    {
                        "track_id": track_id,
                        "slot": slot,
                        "label": h.get("label", label),
                        "score": float(h.get("score", 0.0)),
                        "refined_frames": refined_frames,
                        "missing_hard_mask": False,
                        **slot_table_fields(h),
                    }
                )
            if refine_all and label:
                if label in label_soft:
                    label_soft[label] = np.maximum(label_soft[label], soft)
                else:
                    # Copy when this soft is also retained as a hero channel, so
                    # a later union max() doesn't mutate the hero's array.
                    label_soft[label] = soft.copy() if is_hero else soft

        if n_small:
            _log.info(
                "refiner: %d small object(s) under %d px kept SAM's edge (anti-aliased).",
                n_small,
                refine_min,
            )
        if n_skipped:
            _log.info(
                "refiner: %d object(s) kept SAM's edge (anti-aliased) by engine rule.", n_skipped
            )

        # --- Seam normalisation ------------------------------------------
        # SAM 3 masks are exclusive (one owner per pixel), but each object's
        # soft edge is refined on its own, so along a SHARED boundary (rifle
        # over the person, hair against the greenscreen) the two alphas can
        # sum above 1 -> a bright seam when the layers are added in comp.
        # Held out front to back, like a comp: the front object (SAM 3's
        # `layer` rank) keeps its alpha, each one behind gets at most what is
        # left. Scaling both down to a sum of 1 halved the front object where
        # the back one's wide refine band reached over it (PF0052: the hand
        # on the car and the jacket over the wheel came out at 0.5).
        if bool(self.params.get("normalize_overlaps", True)):
            hero_parts = {hero_slot.get(t, "") for t in parent_of}
            track_of_slot = {s: t for t, s in hero_slot.items()}

            def rank(tids: list[int]) -> int:
                return min(
                    (
                        int(self._hard_masks[t].get("layer", 1 << 20))
                        for t in tids
                        if t in self._hard_masks
                    ),
                    default=1 << 20,
                )

            label_tracks: dict[str, list[int]] = {}
            for t, tr in self._hard_masks.items():
                label_tracks.setdefault(str(tr.get("label", "") or ""), []).append(int(t))
            for group in (
                [
                    (rank([track_of_slot.get(s, -1)]), channel_stacks[c])
                    for s, c in _SLOT_TO_CHANNEL.items()
                    if s not in hero_parts
                ]
                if pack_heroes
                else [],
                [
                    (rank(label_tracks.get(k, [])), v)
                    for k, v in label_soft.items()
                    if k not in part_labels
                ],
            ):
                if len(group) < 2:
                    continue
                stacks = [g for _, g in sorted(group, key=lambda rg: rg[0])]
                for i in range(n_frames):
                    cover = stacks[0][i].copy()
                    for g in stacks[1:]:
                        if not g[i].any():
                            continue
                        np.minimum(g[i], 1.0 - np.minimum(cover, 1.0), out=g[i])
                        cover += g[i]

        # Emit per-frame channel dicts keyed by absolute frame index. Soft
        # `mask.<label>` channels (all-masks mode) override SAM 3's hard ones
        # downstream via the executor's per-pass channel merge.
        #
        # `channel_suffix` (e.g. "_vitmatte") renames the emitted layers to
        # `matte_vitmatte.*` / `mask_vitmatte.<label>` — the compare mode
        # where several refiners run side by side in one sidecar and must
        # not overwrite each other. Empty (default) = canonical names.
        sfx = str(self.params.get("channel_suffix", "") or "")

        def _ch(name: str) -> str:
            if not sfx:
                return name
            layer, chan = name.split(".", 1)
            return f"{layer}{sfx}.{chan}"

        out: dict[int, dict[str, np.ndarray]] = {}
        for i in range(n_frames):
            f = first + i
            d: dict[str, np.ndarray] = {}
            if pack_heroes:
                d[_ch(CH_MATTE_R)] = channel_stacks[CH_MATTE_R][i]
                d[_ch(CH_MATTE_G)] = channel_stacks[CH_MATTE_G][i]
                d[_ch(CH_MATTE_B)] = channel_stacks[CH_MATTE_B][i]
                d[_ch(CH_MATTE_A)] = channel_stacks[CH_MATTE_A][i]
            # pack_heroes=False (a dedicated per-object engine pass): emit
            # ONLY this pass's mask.<label> channels. Emitting zero matte.*
            # clobbered the main engine's hero slots in the executor's
            # channel merge (field bug: matte came out black).
            for label, acc in label_soft.items():
                d[_ch(mask_channel(label))] = acc[i]
            if object_soft:
                # Every object on every frame (a constant channel set across
                # the clip); absent frames share one zero array.
                zero = np.zeros((plate_h, plate_w), np.float32)
                zero.setflags(write=False)  # shared: never written in place
                for name, crops in object_soft.items():
                    hit = crops.get(i)
                    if hit is None:
                        d[_ch(name)] = zero
                        continue
                    y0, x0, crop = hit
                    full = np.zeros((plate_h, plate_w), np.float32)
                    full[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] = crop
                    d[_ch(name)] = full
            out[f] = d
        return out

    def _cut_part(
        self,
        track_id: int,
        parent_of: dict[int, int],
        whole_soft: dict[int, np.ndarray],
        frame_to_local: dict[int, int],
        n_frames: int,
        plate_h: int,
        plate_w: int,
    ) -> tuple[np.ndarray, list[int]]:
        """A part's alpha = its whole's alpha x a soft ownership map. Every
        pixel of the whole goes to the NEAREST of its parts or to the
        whole's remainder (face, hands), so strands beyond SAM's hair mask
        still land in mask.hair and the parts add up to the whole."""
        import cv2

        whole = parent_of[track_id]
        sibs = sorted(t for t, p in parent_of.items() if p == whole)

        def dense(tid: int) -> np.ndarray:
            tr = self._hard_masks[tid]
            out = np.zeros((n_frames, plate_h, plate_w), np.uint8)
            st = np.asarray(tr.get("stack"))
            for k, f in enumerate(tr.get("frames") or []):
                li = frame_to_local.get(int(f))
                if li is not None:
                    out[li] = st[k] > 0.5
            return out

        # Computed per part (no (parts, T, H, W) cache: ~3 GB on a 2K shot).
        regions = [dense(t) for t in sibs]
        w_hard = dense(whole)
        rest = w_hard.copy()
        for r in regions:
            rest[r > 0] = 0
        regions.append(rest)
        me = sibs.index(track_id)
        ws = whole_soft[whole]
        soft = np.zeros((n_frames, plate_h, plate_w), np.float32)
        for i in range(n_frames):
            live = (ws[i] > 0) | (w_hard[i] > 0)
            if not live.any() or not regions[me][i].any():
                continue
            ys, xs = np.nonzero(live)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            dists = np.stack(
                [
                    cv2.distanceTransform(
                        (r[i, y0:y1, x0:x1] == 0).astype(np.uint8), cv2.DIST_L2, 3
                    )
                    if r[i, y0:y1, x0:x1].any()
                    else np.full((y1 - y0, x1 - x0), 1e9, np.float32)
                    for r in regions
                ]
            )
            win = np.argmin(dists, axis=0)
            hot = [
                cv2.GaussianBlur((win == k).astype(np.float32), (0, 0), 1.5)
                for k in range(len(regions))
            ]
            own = hot[me] / np.maximum(np.sum(hot, axis=0), 1e-6)
            soft[i, y0:y1, x0:x1] = ws[i, y0:y1, x0:x1] * own
        frames = [int(f) for f in (self._hard_masks[track_id].get("frames") or [])]
        return soft, sorted(f for f in frames if f in frame_to_local)

    # ------------------------------------------------------------------
    # Artifact emission — expose the refined hero list so the executor
    # can stamp `liveaov/matte/*` metadata onto every sidecar.
    # ------------------------------------------------------------------

    def emit_artifacts(self) -> dict[str, dict[int, Any]]:
        if not self._refined:
            return {}
        # Shot-level artifact — stash under a sentinel frame key 0, same
        # trick the depth passes use for per-clip normalization scalars.
        return {"matte_heroes": {0: list(self._refined)}}


__all__ = ["RVMRefinerPass"]
