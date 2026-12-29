# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Flow-warped temporal stabiliser: a symmetric window over any pass.

Post-processor, NOT a pass. The two-sided successor of `TemporalSmoother`
(the one-sided EMA). For every frame t it:

1. warps the neighbours t-k .. t+k (window 3, 5 or 7 => k = 1, 2, 3) onto
   frame t by chaining the motion passes the job already computed
   (forward flow for the future side, backward flow for the past side);
2. drops a neighbour sample where the chain is not trustworthy: a
   forward/backward round trip that does not come back (occlusion, bad
   flow) at any step of the chain, or a sample that leaves the frame;
3. drops a neighbour sample whose value is too far from the robust centre
   of the stack (the "spread" reject), so a flow error on fast motion
   cannot ghost. The frame's own value is only replaced when neighbours on
   BOTH sides agree against it (a single-frame pop); one side alone never
   overrides it;
4. combines the surviving samples: `median` (kills single-frame pops),
   `mean` (soft passes), or `blend` (centre-weighted, triangular).

`median_mean` (made for mattes) is a two-step filter over the same window:
first a median where every neighbour the motion does not explain votes for
the frame's own value (fills one-frame holes, removes one-frame blobs), then
a centre-weighted mean of those medians (calms the edge shimmer). A step is
refused when the forward/backward round trip does not come back (tolerance
grows with the motion), when it leaves the frame, or, when the plate is
available, when the plate itself does not warp onto the frame (photometric
check). A thin-part guard keeps the raw matte where the frame's own matte is
confident and the nearest neighbours are refused by the motion check, so a
thin, fast part seen clearly in one frame is not outvoted.
Known limits: a real gap seen in one frame only (say, between an arm and the
body) can be partly filled, since the guard only protects where the matte is
confident; and an object the mask switches on and off between frames comes
out partly transparent on those frames instead of popping.

Channel handling (by channel name):
- depth (`Z`, `Z_raw`, `*.Z`): stabilised in log space, so the spread is a
  ratio and the mean a geometric mean. Non-positive values are left as is.
- normals (`N.x`, `N.y`, `N.z` together): treated as one vector; the spread
  is the angle between normals, the result is renormalised to unit length.
- mattes (`matte.*`, `mask.*`, `key.*`): absolute spread, result clamped
  to 0-1.
- anything else: relative spread.

`soft_edges` (`blend` only, off by default): steps 2 and 3 fade a neighbour
out instead of switching it off, and the fade is feathered over a few pixels.
With the hard switch two touching pixels can mix different frames, which
leaves torn bits where something is being uncovered. The frame's own value
always counts, so a single-frame pop is calmed only as far as its neighbours
are still close to it, never replaced.

The output for frame t is computed from the UNSTABILISED neighbours (not
recursive), so one bad frame cannot propagate along the clip.

`applied_to` accepts channel names and shell-style patterns (`mask.*`).
Default `applied_to: []` = no-op: the post returns its input untouched.
"""

from __future__ import annotations

import fnmatch
import logging
import math
from typing import Any

import numpy as np

from live_action_aov.io.channels import CH_N_X, CH_N_Y, CH_N_Z
from live_action_aov.shared.optical_flow.cache import FlowCache

_log = logging.getLogger(__name__)

MODES = ("median", "mean", "blend", "median_mean")
# Mean weights of the `median_mean` second step, by |offset| (0 = the frame).
_MM_WEIGHTS = (1.0, 0.6, 0.2, 0.1)
_NORMAL_TRIPLET = (CH_N_X, CH_N_Y, CH_N_Z)
# Never touched even when a pattern matches them: they describe the run, not
# the image (flow, confidences, IDs).
_NEVER = ("motion.", "back.", "forward.", "backward.", "flow.", "crypto", "CryptoObject")


def channel_kind(name: str) -> str:
    """`depth`, `normal`, `matte` or `other` for one channel name."""
    if name in ("Z", "Z_raw") or name.endswith(".Z"):
        return "depth"
    if name in _NORMAL_TRIPLET:
        return "normal"
    if name.startswith(("matte.", "mask", "key.")):
        return "matte"
    return "other"


def default_stabilisable(names: list[str]) -> list[str]:
    """Channels worth stabilising among a pass's declared outputs: the image
    ones (depth, normals, mattes, shading), not confidences or raw copies."""
    out = []
    for n in names:
        if n.startswith(_NEVER) or "confidence" in n or n.endswith("_raw"):
            continue
        if channel_kind(n) != "other" or n.startswith(("ao.", "albedo.", "irradiance.")):
            out.append(n)
    return out


class TemporalStabiliser:
    """Flow-warped N-frame median / mean / blend over any channel set."""

    name = "temporal_stabilise"
    algorithm = "flow_warped_window_v1"

    DEFAULT_PARAMS: dict[str, Any] = {
        "applied_to": [],  # channel names or patterns; [] = no-op
        "window": 5,  # odd: 3, 5 or 7 (frames, centred on t)
        "mode": "median",  # median | mean | blend
        "fb_threshold_px": 1.0,  # round-trip error that rejects a warp step
        # Spread reject (how far a neighbour may sit from the robust centre):
        "spread_depth": 0.15,  # log units (~15 % depth ratio)
        "spread_normal_deg": 20.0,  # degrees
        "spread_matte": 0.25,  # alpha units
        "spread_other": 0.15,  # relative to |value|
        "soft_edges": False,  # `blend` only: fade neighbours out, no hard switch
        "device": "auto",  # auto | cpu | cuda
        # `median_mean` only:
        "photo_threshold": 0.04,  # plate luma difference that refuses a step (0 = off)
        "thin_guard": True,  # keep the raw matte where it is confident and t±1 is refused
        "thin_guard_alpha": 0.9,  # "confident" = raw alpha at or above this
    }

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params: dict[str, Any] = dict(self.DEFAULT_PARAMS)
        if params:
            self.params.update(params)
        self.stats: dict[str, Any] = {}

    @property
    def needs_plate(self) -> bool:
        """True when the executor should hand over the plate reader."""
        return (
            str(self.params.get("mode")) == "median_mean"
            and float(self.params.get("photo_threshold") or 0.0) > 0.0
            and bool(self.params.get("applied_to"))
        )

    # ------------------------------------------------------------------
    def apply(
        self,
        per_frame_channels: dict[int, dict[str, np.ndarray]],
        flow_cache: FlowCache,
        shot_id: str,
        **_kwargs: Any,
    ) -> dict[int, dict[str, np.ndarray]]:
        """Return a new per-frame dict with the selected channels stabilised.

        The input dict is not mutated.
        """
        patterns: list[str] = list(self.params.get("applied_to") or [])
        if not patterns:
            return per_frame_channels
        window = int(self.params["window"])
        if window < 3 or window % 2 == 0:
            raise ValueError(f"temporal_stabilise: window must be odd and >= 3, got {window}")
        mode = str(self.params["mode"])
        if mode not in MODES:
            raise ValueError(f"temporal_stabilise: mode must be one of {MODES}, got {mode!r}")
        radius = window // 2
        soft = bool(self.params.get("soft_edges")) and mode == "blend"

        import torch

        dev = str(self.params.get("device", "auto"))
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(dev)

        if mode == "median_mean":
            return self._apply_median_mean(
                per_frame_channels,
                flow_cache,
                shot_id,
                patterns,
                radius,
                device,
                _kwargs.get("plate_reader"),
            )

        out: dict[int, dict[str, np.ndarray]] = {
            f: dict(channels) for f, channels in per_frame_channels.items()
        }
        frames = sorted(per_frame_channels)
        frame_set = set(frames)
        replaced = 0
        total = 0
        for t in frames:
            names = _expand(patterns, per_frame_channels[t])
            if not names:
                continue
            groups = _groups(names)
            shape = per_frame_channels[t][names[0]].shape
            chains = _build_chains(
                flow_cache, shot_id, t, radius, frame_set, shape, self.params, device, soft=soft
            )
            if not chains:
                continue
            for group in groups:
                if soft:
                    arrs = _soft_blend_group(
                        group, t, chains, per_frame_channels, radius, self.params, device
                    )
                    if arrs is not None:
                        out[t].update(zip(group, arrs, strict=True))
                    continue
                res = _stabilise_group(
                    group, t, chains, per_frame_channels, mode, radius, self.params, device
                )
                if res is None:
                    continue
                values, n_rep, n_px = res
                for ch, arr in zip(group, values, strict=True):
                    out[t][ch] = arr
                replaced += n_rep
                total += n_px
        self.stats = {"pixels": total, "centre_replaced": replaced}
        if total:
            _log.info(
                "temporal_stabilise (%s, %d frames) on %s: %.2f%% of pixels were pops "
                "and got replaced.",
                mode,
                window,
                ",".join(patterns),
                100.0 * replaced / total,
            )
        return out

    # ------------------------------------------------------------------
    def _apply_median_mean(
        self,
        per_frame_channels: dict[int, dict[str, np.ndarray]],
        flow_cache: FlowCache,
        shot_id: str,
        patterns: list[str],
        radius: int,
        device: Any,
        plate_reader: Any,
    ) -> dict[int, dict[str, np.ndarray]]:
        """Median of the window, then a weighted mean of the medians."""
        frames = sorted(per_frame_channels)
        frame_set = set(frames)
        photo = float(self.params.get("photo_threshold") or 0.0)
        luma = _LumaCache(plate_reader, device, 2 * radius + 3) if plate_reader and photo else None
        if photo and luma is None:
            _log.info("temporal_stabilise median_mean: no plate, photometric check skipped.")
        guard_on = bool(self.params.get("thin_guard", True))
        guard_alpha = float(self.params.get("thin_guard_alpha", 0.9))

        def chains_for(t: int, shape: tuple[int, ...]) -> list[tuple[int, Any, Any]]:
            return _build_chains(
                flow_cache,
                shot_id,
                t,
                radius,
                frame_set,
                shape,
                self.params,
                device,
                rule="relative",
                luma=luma,
            )

        # Step 1: median (refused neighbours vote for the frame's own value).
        med: dict[int, dict[str, np.ndarray]] = {
            f: dict(channels) for f, channels in per_frame_channels.items()
        }
        work: dict[int, tuple[list[tuple[str, ...]], tuple[int, ...]]] = {}
        for t in frames:
            names = _expand(patterns, per_frame_channels[t])
            if not names:
                continue
            shape = per_frame_channels[t][names[0]].shape
            chains = chains_for(t, shape)
            if not chains:
                continue
            groups = _groups(names)
            work[t] = (groups, shape)
            for group in groups:
                res = _mm_step(group, t, chains, per_frame_channels, None, device)
                if res is not None:
                    for ch, arr in zip(group, res, strict=True):
                        med[t][ch] = arr

        # Step 2: weighted mean of the medians, then the thin-part guard.
        out: dict[int, dict[str, np.ndarray]] = {
            f: dict(channels) for f, channels in per_frame_channels.items()
        }
        guarded = 0
        total = 0
        for t, (groups, shape) in work.items():
            chains = chains_for(t, shape)
            nearest_refused = None
            if guard_on:
                near = [v for off, _, v in chains if abs(off) == 1]
                if near:
                    import torch

                    nearest_refused = (~torch.stack(near)).any(dim=0).cpu().numpy()
            for group in groups:
                res = _mm_step(group, t, chains, med, _MM_WEIGHTS, device)
                if res is None:
                    continue
                kind = "normal" if len(group) == 3 else channel_kind(group[0])
                for ch, arr in zip(group, res, strict=True):
                    if kind == "matte" and nearest_refused is not None:
                        raw = per_frame_channels[t][ch]
                        keep = nearest_refused & (raw >= guard_alpha)
                        if keep.any():
                            arr = np.where(keep, raw, arr).astype(np.float32, copy=False)
                            guarded += int(keep.sum())
                    out[t][ch] = arr
                    total += arr.size
        self.stats = {"pixels": total, "thin_guard_kept": guarded}
        if total:
            _log.info(
                "temporal_stabilise (median_mean, %d frames) on %s: thin-part guard kept "
                "%.3f%% of pixels raw.",
                2 * radius + 1,
                ",".join(patterns),
                100.0 * guarded / total,
            )
        return out


# ----------------------------------------------------------------------
# Channel selection
# ----------------------------------------------------------------------


def _expand(patterns: list[str], channels: dict[str, np.ndarray]) -> list[str]:
    names: list[str] = []
    for p in patterns:
        hits = [p] if p in channels else sorted(fnmatch.filter(channels.keys(), p))
        for h in hits:
            if h not in names and not h.startswith(_NEVER) and "confidence" not in h:
                names.append(h)
    return names


def _groups(names: list[str]) -> list[tuple[str, ...]]:
    """One group per channel, except a complete normal triplet (one vector)."""
    has_triplet = all(c in names for c in _NORMAL_TRIPLET)
    groups: list[tuple[str, ...]] = []
    if has_triplet:
        groups.append(_NORMAL_TRIPLET)
    for n in names:
        if has_triplet and n in _NORMAL_TRIPLET:
            continue
        groups.append((n,))
    return groups


# ----------------------------------------------------------------------
# Warp chains
# ----------------------------------------------------------------------


def _flow(
    cache: FlowCache, shot_id: str, f: int, direction: str, shape: tuple[int, ...], device: Any
) -> Any:
    """(2, H, W) torch flow at `shape`, rescaled if the cache holds another size."""
    import torch

    arr = cache.get(shot_id, f, direction)  # type: ignore[arg-type]
    if arr is None:
        return None
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)
    h, w = int(shape[0]), int(shape[1])
    if t.shape[1:] != (h, w):
        sy, sx = h / t.shape[1], w / t.shape[2]
        t = torch.nn.functional.interpolate(
            t[None], size=(h, w), mode="bilinear", align_corners=False
        )[0]
        t = torch.stack([t[0] * sx, t[1] * sy])
    return t


def _sample(img: Any, pos: Any) -> Any:
    """Bilinear sample of `img` (N, C, H, W) at pixel positions `pos` (N, H, W, 2)."""
    import torch

    h, w = img.shape[-2:]
    grid = torch.stack(
        [pos[..., 0] / max(w - 1, 1) * 2 - 1, pos[..., 1] / max(h - 1, 1) * 2 - 1], dim=-1
    )
    return torch.nn.functional.grid_sample(
        img, grid, mode="bilinear", padding_mode="border", align_corners=True
    )


def _build_chains(
    cache: FlowCache,
    shot_id: str,
    t: int,
    radius: int,
    frame_set: set[int],
    shape: tuple[int, ...],
    params: dict[str, Any],
    device: Any,
    *,
    rule: str = "absolute",
    luma: Any = None,
    soft: bool = False,
) -> list[tuple[int, Any, Any]]:
    """[(offset, pos (H, W, 2), valid (H, W) bool)] for every reachable neighbour.

    The chain for t+k samples frame t+k at the position frame-t pixel p lands
    on after k forward steps (k backward steps for t-k). A step is trusted
    where the opposite flow brings it back within `fb_threshold_px`
    (`rule="absolute"`), or within a tolerance that grows with the motion
    (`rule="relative"`). With `luma` (frame -> (H, W) plate luma) a step is
    also refused where the plate does not warp onto itself.

    With `soft`, `valid` is a float weight 0-1 instead: it fades out around
    the round-trip limit and towards the frame border.
    """
    import torch

    thr = float(params["fb_threshold_px"])
    h, w = int(shape[0]), int(shape[1])
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32, device=device),
        torch.arange(w, dtype=torch.float32, device=device),
        indexing="ij",
    )
    base = torch.stack([xx, yy], dim=-1)
    photo = float(params.get("photo_threshold") or 0.0)
    chains: list[tuple[int, Any, Any]] = []
    for sign, step_dir, back_dir in ((-1, "backward", "forward"), (1, "forward", "backward")):
        pos = base.clone()
        valid = torch.ones((h, w), dtype=torch.float32 if soft else torch.bool, device=device)
        for k in range(1, radius + 1):
            src = t + sign * (k - 1)
            dst = t + sign * k
            if dst not in frame_set:
                break
            step = _flow(cache, shot_id, src, step_dir, shape, device)
            back = _flow(cache, shot_id, dst, back_dir, shape, device)
            if step is None or back is None:
                break
            f = _sample(step[None], pos[None])[0]  # (2, H, W) at the chain position
            nxt = pos + f.permute(1, 2, 0)
            b = _sample(back[None], nxt[None])[0]
            if soft:
                err = torch.sqrt((f[0] + b[0]) ** 2 + (f[1] + b[1]) ** 2)
                x, y = nxt[..., 0], nxt[..., 1]
                border = torch.minimum(torch.minimum(x, w - 1 - x), torch.minimum(y, h - 1 - y))
                valid = valid * _fade(err, 0.5 * thr, 1.5 * thr) * (border / 4).clamp(0.0, 1.0)
                pos = nxt
                chains.append((sign * k, pos.clone(), valid.clone()))
                continue
            if rule == "relative":
                s2 = (f[0] + b[0]) ** 2 + (f[1] + b[1]) ** 2
                fb_ok = s2 < 0.01 * ((f**2).sum(dim=0) + (b**2).sum(dim=0)) + 0.5
            else:
                err = torch.sqrt((f[0] + b[0]) ** 2 + (f[1] + b[1]) ** 2)
                fb_ok = err < thr
            inside = (
                (nxt[..., 0] >= 0)
                & (nxt[..., 0] <= w - 1)
                & (nxt[..., 1] >= 0)
                & (nxt[..., 1] <= h - 1)
            )
            valid = valid & fb_ok & inside
            if luma is not None and photo > 0:
                l_src = luma.get(src, (h, w))
                l_dst = luma.get(dst, (h, w))
                if l_src is not None and l_dst is not None:
                    a = l_src if k == 1 else _sample(l_src[None, None], pos[None])[0, 0]
                    bb = _sample(l_dst[None, None], nxt[None])[0, 0]
                    valid = valid & ((a - bb).abs() < photo)
            pos = nxt
            chains.append((sign * k, pos.clone(), valid.clone()))
    return chains


# ----------------------------------------------------------------------
# Stack, reject, combine
# ----------------------------------------------------------------------


def _stabilise_group(
    group: tuple[str, ...],
    t: int,
    chains: list[tuple[int, Any, Any]],
    frames: dict[int, dict[str, np.ndarray]],
    mode: str,
    radius: int,
    params: dict[str, Any],
    device: Any,
) -> tuple[list[np.ndarray], int, int] | None:
    import torch

    kind = "normal" if len(group) == 3 else channel_kind(group[0])
    centre_np = [frames[t][c] for c in group]
    shape = centre_np[0].shape
    if any(a.shape != shape for a in centre_np) or len(shape) != 2:
        return None
    usable = [
        (off, pos, val)
        for off, pos, val in chains
        if all(c in frames.get(t + off, {}) and frames[t + off][c].shape == shape for c in group)
    ]
    if not usable:
        return None

    def to_space(arrs: list[np.ndarray]) -> Any:
        x = torch.from_numpy(np.stack(arrs).astype(np.float32, copy=False)).to(device)
        if kind == "depth":
            x = torch.where(x > 0, torch.log(torch.clamp(x, min=1e-12)), torch.nan)
        return torch.where(torch.isfinite(x), x, torch.nan)

    centre = to_space(centre_np)  # (C, H, W)
    neigh = torch.stack([to_space([frames[t + off][c] for c in group]) for off, _, _ in usable])
    pos = torch.stack([p for _, p, _ in usable])
    valid = torch.stack([v for _, _, v in usable])
    # NaN-aware sampling: sample the values with NaN zeroed plus a finite
    # mask, and reject a sample that touched any non-finite texel.
    fin = torch.isfinite(neigh).all(dim=1, keepdim=True).float()
    warped = _sample(torch.nan_to_num(neigh, nan=0.0), pos)
    touched = _sample(fin, pos)[:, 0] > 0.999
    valid = valid & touched
    warped = torch.where(valid[:, None], warped, torch.nan)

    stack = torch.cat([centre[None], warped], dim=0)  # (K, C, H, W), K = 1 + neighbours
    offsets = [0] + [off for off, _, _ in usable]
    tol = _tolerance(kind, params)
    ref0 = _robust_centre(stack, kind)
    d_all = _distance(stack, ref0, kind)  # (K, H, W)
    ok = torch.isfinite(d_all) & (d_all <= _tol_map(tol, ref0, kind))
    side = torch.tensor(offsets, device=device)
    past = (ok & (side < 0)[:, None, None]).any(dim=0)
    future = (ok & (side > 0)[:, None, None]).any(dim=0)
    centre_ok = ok[0]
    centre_fin = torch.isfinite(stack[0]).all(dim=0)
    use_med = centre_ok | (past & future)
    ref = torch.where(use_med[None], ref0, stack[0])
    d_ref = _distance(stack, ref, kind)
    keep = torch.isfinite(d_ref) & (d_ref <= _tol_map(tol, ref, kind))
    keep[0] = keep[0] | ~use_med  # the frame's own value always counts when it is the reference
    keep = keep & torch.isfinite(stack).all(dim=1)

    if mode == "median":
        res = _median(stack, keep, kind)
    else:
        if mode == "mean":
            wts = torch.ones(len(offsets), device=device)
        else:  # blend: triangular weights, the frame itself heaviest
            wts = torch.tensor([radius + 1 - abs(o) for o in offsets], device=device).float()
        wk = keep.float() * wts[:, None, None]
        num = (torch.nan_to_num(stack, nan=0.0) * wk[:, None]).sum(dim=0)
        den = wk.sum(dim=0).clamp(min=1e-12)
        res = num / den[None]
    # Where the frame's own value is not usable (sky in log space, NaN), keep it.
    res = torch.where(centre_fin[None] & keep.any(dim=0)[None], res, stack[0])
    n_rep = int((centre_fin & ~keep[0]).sum().item())

    if kind == "depth":
        res = torch.exp(res)
    elif kind == "normal":
        res = res / torch.linalg.vector_norm(res, dim=0, keepdim=True).clamp(min=1e-6)
    elif kind == "matte":
        res = res.clamp(0.0, 1.0)
    res_np = res.cpu().numpy().astype(np.float32, copy=False)
    outs = []
    for i, raw in enumerate(centre_np):
        r = res_np[i]
        if kind == "depth":
            # Non-positive / non-finite depth (sky codes, holes) passes through.
            r = np.where(np.isfinite(raw) & (raw > 0), r, raw)
        else:
            r = np.where(np.isfinite(raw), r, raw)
        outs.append(r.astype(np.float32, copy=False))
    return outs, n_rep, int(shape[0] * shape[1])


def _soft_blend_group(
    group: tuple[str, ...],
    t: int,
    chains: list[tuple[int, Any, Any]],
    frames: dict[int, dict[str, np.ndarray]],
    radius: int,
    params: dict[str, Any],
    device: Any,
) -> list[np.ndarray] | None:
    """`blend` with `soft_edges` for one channel group at frame t: the frame's
    own value plus every neighbour weighted by how far its motion is trusted
    and how close its value is, both faded and feathered."""
    import torch

    kind = "normal" if len(group) == 3 else channel_kind(group[0])
    centre_np = [frames[t][c] for c in group]
    shape = centre_np[0].shape
    if any(a.shape != shape for a in centre_np) or len(shape) != 2:
        return None

    def to_space(arrs: list[np.ndarray]) -> Any:
        x = torch.from_numpy(np.stack(arrs).astype(np.float32, copy=False)).to(device)
        if kind == "depth":
            x = torch.where(x > 0, torch.log(torch.clamp(x, min=1e-12)), torch.nan)
        return torch.where(torch.isfinite(x), x, torch.nan)

    centre = to_space(centre_np)  # (C, H, W)
    centre_fin = torch.isfinite(centre).all(dim=0)
    base = torch.nan_to_num(centre, nan=0.0)
    tol = _tol_map(1.5 * _tolerance(kind, params), base, kind)
    num = base * (radius + 1)
    den = torch.full(shape, float(radius + 1), device=device)
    for off, pos, trust in chains:
        src = frames.get(t + off, {})
        if not all(c in src and src[c].shape == shape for c in group):
            continue
        neigh = to_space([src[c] for c in group])
        fin = torch.isfinite(neigh).all(dim=0).float()
        warped = _sample(torch.nan_to_num(neigh, nan=0.0)[None], pos[None])[0]
        touched = _sample(fin[None, None], pos[None])[0, 0] > 0.999
        near = _fade(_distance(warped[None], base, kind)[0], 0.5 * tol, tol)
        wk = _feather(trust * near * touched) * touched * (radius + 1 - abs(off))
        num = num + warped * wk[None]
        den = den + wk
    # Where the frame's own value is not usable (sky in log space, NaN), keep it.
    res = torch.where(centre_fin[None], num / den[None], centre)

    if kind == "depth":
        res = torch.exp(res)
    elif kind == "normal":
        res = res / torch.linalg.vector_norm(res, dim=0, keepdim=True).clamp(min=1e-6)
    elif kind == "matte":
        res = res.clamp(0.0, 1.0)
    res_np = res.cpu().numpy().astype(np.float32, copy=False)
    outs = []
    for r, raw in zip(res_np, centre_np, strict=True):
        usable = np.isfinite(raw) & (raw > 0) if kind == "depth" else np.isfinite(raw)
        outs.append(np.where(usable, r, raw).astype(np.float32, copy=False))
    return outs


def _fade(x: Any, lo: Any, hi: Any) -> Any:
    """1 up to `lo`, 0 from `hi` on, a smooth ramp in between."""
    y = ((hi - x) / (hi - lo)).clamp(0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def _feather(weight: Any) -> Any:
    """Shrink a (H, W) weight map a little, then blur it: no hard edge, and
    nothing leaks into the refused side. 1 px at 2K, more on larger frames."""
    import torch

    k = max(1.0, max(weight.shape) / 1920.0)
    r = int(k + 0.5)
    m = -torch.nn.functional.max_pool2d(-weight[None, None], 2 * r + 1, stride=1, padding=r)
    half = int(3 * k)
    x = torch.arange(-half, half + 1, device=weight.device, dtype=torch.float32)
    g = torch.exp(-(x**2) / (2 * k * k))
    g = g / g.sum()
    m = torch.nn.functional.pad(m, (half,) * 4, mode="replicate")
    m = torch.nn.functional.conv2d(m, g[None, None, None])
    return torch.nn.functional.conv2d(m, g[None, None, :, None])[0, 0]


def _mm_step(
    group: tuple[str, ...],
    t: int,
    chains: list[tuple[int, Any, Any]],
    frames: dict[int, dict[str, np.ndarray]],
    weights: tuple[float, ...] | None,
    device: Any,
) -> list[np.ndarray] | None:
    """One `median_mean` step for one channel group at frame t.

    `weights` None = median, where a refused neighbour counts as the frame's
    own value; else the weighted mean of the accepted samples (by |offset|).
    """
    import torch

    kind = "normal" if len(group) == 3 else channel_kind(group[0])
    centre_np = [frames[t][c] for c in group]
    shape = centre_np[0].shape
    if any(a.shape != shape for a in centre_np) or len(shape) != 2:
        return None
    usable = [
        (off, pos, val)
        for off, pos, val in chains
        if all(c in frames.get(t + off, {}) and frames[t + off][c].shape == shape for c in group)
    ]
    if not usable:
        return None

    def to_space(arrs: list[np.ndarray]) -> Any:
        x = torch.from_numpy(np.stack(arrs).astype(np.float32, copy=False)).to(device)
        if kind == "depth":
            x = torch.where(x > 0, torch.log(torch.clamp(x, min=1e-12)), torch.nan)
        return torch.where(torch.isfinite(x), x, torch.nan)

    centre = to_space(centre_np)
    neigh = torch.stack([to_space([frames[t + off][c] for c in group]) for off, _, _ in usable])
    pos = torch.stack([p for _, p, _ in usable])
    valid = torch.stack([v for _, _, v in usable])
    fin = torch.isfinite(neigh).all(dim=1, keepdim=True).float()
    warped = _sample(torch.nan_to_num(neigh, nan=0.0), pos)
    valid = valid & (_sample(fin, pos)[:, 0] > 0.999)
    centre_fin = torch.isfinite(centre).all(dim=0)

    if weights is None:
        samples = torch.where(valid[:, None], warped, centre[None])
        stack = torch.cat([centre[None], samples], dim=0)
        res = _median(stack, torch.isfinite(stack).all(dim=1), kind)
    else:
        offs = [abs(off) for off, _, _ in usable]
        w = torch.tensor(
            [weights[o] if o < len(weights) else 0.0 for o in offs], device=device
        ).float()
        wk = valid.float() * w[:, None, None]
        num = torch.nan_to_num(centre, nan=0.0) * weights[0] + (
            torch.nan_to_num(warped, nan=0.0) * wk[:, None]
        ).sum(dim=0)
        den = (wk.sum(dim=0) + weights[0]).clamp(min=1e-12)
        res = num / den[None]
    res = torch.where(centre_fin[None], res, centre)

    if kind == "depth":
        res = torch.exp(res)
    elif kind == "normal":
        res = res / torch.linalg.vector_norm(res, dim=0, keepdim=True).clamp(min=1e-6)
    elif kind == "matte":
        res = res.clamp(0.0, 1.0)
    res_np = res.cpu().numpy().astype(np.float32, copy=False)
    outs = []
    for i, raw in enumerate(centre_np):
        r = res_np[i]
        if kind == "depth":
            r = np.where(np.isfinite(raw) & (raw > 0), r, raw)
        else:
            r = np.where(np.isfinite(raw), r, raw)
        outs.append(r.astype(np.float32, copy=False))
    return outs


class _LumaCache:
    """Plate luma (display values, 3x3 gaussian) per frame, a few frames kept."""

    def __init__(self, reader: Any, device: Any, keep: int) -> None:
        self.reader = reader
        self.device = device
        self.keep = max(3, keep)
        self._c: dict[int, Any] = {}

    def get(self, f: int, shape: tuple[int, int]) -> Any:
        import torch

        if f in self._c:
            return self._c[f]
        try:
            img = np.asarray(self.reader.read_frame(f)[0], dtype=np.float32)
        except Exception:  # a frame the reader cannot give: no photometric check there
            _log.debug("temporal_stabilise: plate frame %d unreadable", f, exc_info=True)
            return None
        if img.ndim == 2:
            img = img[..., None]
        rgb = img[..., :3] if img.shape[-1] >= 3 else np.repeat(img[..., :1], 3, axis=-1)
        lum = np.clip(rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32), 0.0, 1.0)
        x = torch.from_numpy(np.ascontiguousarray(lum)).to(self.device)[None, None]
        if tuple(x.shape[-2:]) != tuple(shape):
            x = torch.nn.functional.interpolate(x, size=tuple(shape), mode="area")
        k1 = torch.tensor([0.25, 0.5, 0.25], device=self.device)
        x = torch.nn.functional.pad(x, (1, 1, 1, 1), mode="reflect")
        x = torch.nn.functional.conv2d(x, (k1[:, None] * k1[None, :])[None, None])
        out = x[0, 0]
        if len(self._c) >= self.keep:
            self._c.pop(next(iter(self._c)))
        self._c[f] = out
        return out


def _tolerance(kind: str, params: dict[str, Any]) -> float:
    if kind == "depth":
        return float(params["spread_depth"])
    if kind == "normal":
        return math.radians(float(params["spread_normal_deg"]))
    if kind == "matte":
        return float(params["spread_matte"])
    return float(params["spread_other"])


def _tol_map(tol: float, ref: Any, kind: str) -> Any:
    import torch

    if kind == "other":
        return tol * torch.clamp(ref.abs()[0], min=1e-3)
    return torch.full_like(ref[0], tol)


def _distance(stack: Any, ref: Any, kind: str) -> Any:
    """(K, H, W) distance of every sample to `ref` (C, H, W)."""
    import torch

    if kind == "normal":
        a = stack / torch.linalg.vector_norm(stack, dim=1, keepdim=True).clamp(min=1e-6)
        b = ref / torch.linalg.vector_norm(ref, dim=0, keepdim=True).clamp(min=1e-6)
        cos = (a * b[None]).sum(dim=1).clamp(-1.0, 1.0)
        return torch.acos(cos)
    return (stack - ref[None]).abs().amax(dim=1)


def _robust_centre(stack: Any, kind: str) -> Any:
    """Per-pixel, per-component median of the finite samples (C, H, W)."""
    import torch

    return _median(stack, torch.isfinite(stack).all(dim=1), kind)


def _median(stack: Any, keep: Any, kind: str) -> Any:
    """Median of the kept samples per pixel and component; the mean of the two
    middle values for an even count. (C, H, W); NaN where nothing is kept."""
    import torch

    k = keep[:, None].expand_as(stack)
    x = torch.where(k, stack, torch.inf)
    x, _ = torch.sort(x, dim=0)
    n = k.sum(dim=0)  # (C, H, W)
    lo = ((n - 1).clamp(min=0) // 2)[None]
    hi = (n // 2).clamp(max=stack.shape[0] - 1)[None]
    a = torch.gather(x, 0, lo)[0]
    b = torch.gather(x, 0, hi)[0]
    med = 0.5 * (a + b)
    med = torch.where(n > 0, med, torch.nan)
    if kind == "normal":
        med = med / torch.linalg.vector_norm(med, dim=0, keepdim=True).clamp(min=1e-6)
    return med


__all__ = ["MODES", "TemporalStabiliser", "channel_kind", "default_stabilisable"]
