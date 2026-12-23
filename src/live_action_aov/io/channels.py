# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Channel naming contract (design §5.1).

The comper-visible, load-bearing truth for sidecar EXR channel names. Passes
return `{channel_name: array}` from `postprocess()`; the writer packs those
into the EXR using exactly these names, in this order. Changing anything
here is a pipeline-wide breaking change.

Channel sets are exposed as frozen tuples so they can be used in sets /
hashed / iterated without accidental mutation.
"""

from __future__ import annotations

import re

# --- Depth ---
CH_Z = "Z"
CH_Z_RAW = "Z_raw"
# Per-frame MoGe-3 depth kept next to a steady Z (metric reference, own layer).
CH_Z_MOGE = "moge.Z"
CH_DEPTH_CONFIDENCE = "depth.confidence"
DEPTH_CHANNELS = (CH_Z, CH_Z_RAW, CH_DEPTH_CONFIDENCE)

# --- Normals (camera-space, [-1,1], unit-length per pixel) ---
CH_N_X = "N.x"
CH_N_Y = "N.y"
CH_N_Z = "N.z"
CH_NORMALS_CONFIDENCE = "normals.confidence"
NORMAL_CHANNELS = (CH_N_X, CH_N_Y, CH_N_Z, CH_NORMALS_CONFIDENCE)

# --- Position (camera-space, metres when depth is metric, else relative) ---
# Derived from Z + intrinsics via the `PositionFromDepth` post-processor —
# runs automatically whenever a depth pass is in the job. Pinhole math:
#   P.x = (u - cx) / fx * Z
#   P.y = (v - cy) / fy * Z
#   P.z = Z
# Consumed by relight gizmos, envRelight, 3DGS export, etc.
CH_P_X = "P.x"
CH_P_Y = "P.y"
CH_P_Z = "P.z"
POSITION_CHANNELS = (CH_P_X, CH_P_Y, CH_P_Z)

# --- Flow (pixels at plate resolution) ---
# The spec (§5.1) locks motion.x/y + back.x/y as the canonical names. Nuke's
# VectorBlur and the wider VFX ecosystem expect the "forward/backward .u/.v"
# convention, so we also emit those as aliases — Nuke then auto-wires its
# motion nodes without the comp artist picking channels manually.
# Axis convention: motion.* / back.* are image space (x right, y DOWN, like
# numpy rows); forward.* / backward.* follow Nuke (u right, v UP), so
# forward.u == motion.x and forward.v == -motion.y (same for backward/back).
CH_MOTION_X = "motion.x"
CH_MOTION_Y = "motion.y"
CH_BACK_X = "back.x"
CH_BACK_Y = "back.y"
CH_FLOW_CONFIDENCE = "flow.confidence"
# Explicit occlusion is `1 - flow.confidence`. `flow.confidence` alone
# works as a mask but compers kept asking "which one is occlusion?" —
# this gives them the obvious answer without an invert step.
CH_FLOW_OCCLUSION = "flow.occlusion"
CH_FORWARD_U = "forward.u"
CH_FORWARD_V = "forward.v"
CH_BACKWARD_U = "backward.u"
CH_BACKWARD_V = "backward.v"
FLOW_CHANNELS = (
    CH_MOTION_X,
    CH_MOTION_Y,
    CH_BACK_X,
    CH_BACK_Y,
    CH_FLOW_CONFIDENCE,
    CH_FLOW_OCCLUSION,
    CH_FORWARD_U,
    CH_FORWARD_V,
    CH_BACKWARD_U,
    CH_BACKWARD_V,
)

# Forward-backward error of the flow (opt-in, `fb_residual` on the flow
# pass): for `motion` at frame f, motion(p) + back_{f+1}(p + motion(p)); for
# `back`, the same the other way. A vector in plate pixels, 0 where the two
# directions agree; its length is the error (large = occluded or unreliable).
CH_MOTION_FB_X = "motion_fb.x"
CH_MOTION_FB_Y = "motion_fb.y"
CH_BACK_FB_X = "back_fb.x"
CH_BACK_FB_Y = "back_fb.y"
FLOW_FB_CHANNELS = (CH_MOTION_FB_X, CH_MOTION_FB_Y, CH_BACK_FB_X, CH_BACK_FB_Y)

#: Every channel that holds a 2D displacement in pixels (scaled per axis
#: whenever the image is resampled): `.x` / `.u` = horizontal.
FLOW_VECTOR_CHANNELS = (
    CH_MOTION_X,
    CH_MOTION_Y,
    CH_BACK_X,
    CH_BACK_Y,
    CH_FORWARD_U,
    CH_FORWARD_V,
    CH_BACKWARD_U,
    CH_BACKWARD_V,
    *FLOW_FB_CHANNELS,
)

# --- Screen pull (classic chroma key: premult RGBA + alpha) ---
# The `screen_pull` pass keys the WHOLE plate against the green/blue
# screen (no SAM involvement): key.a = 1 everywhere that is not screen,
# key.rgb = despilled plate premultiplied by key.a. A comper drops this
# straight over a background.
CH_KEY_R = "key.r"
CH_KEY_G = "key.g"
CH_KEY_B = "key.b"
CH_KEY_A = "key.a"
KEY_CHANNELS = (CH_KEY_R, CH_KEY_G, CH_KEY_B, CH_KEY_A)

# --- Gaussian splat re-render (scene-linear, plate colourspace) ---
# The static scene re-rendered through the solved camera: the background
# where SAM 3 objects were excluded from training, plus the splat's own
# multi-view-consistent depth (camera-space Z, camera-track units; 0 where
# splat.A = 0). Nuke shows them as layer "splat".
CH_SPLAT_R = "splat.R"
CH_SPLAT_G = "splat.G"
CH_SPLAT_B = "splat.B"
CH_SPLAT_A = "splat.A"
CH_SPLAT_Z = "splat.Z"
SPLAT_CHANNELS = (CH_SPLAT_R, CH_SPLAT_G, CH_SPLAT_B, CH_SPLAT_A, CH_SPLAT_Z)

# --- Head track (a fitted 3D head drawn through the plate's lens) ---
# `head_N` is its own layer, not `head.N.x`: Nuke drops an EXR channel with
# two dots in its name. Same convention as `N` (camera space, +X right,
# +Y up, +Z toward the camera, unit length). `head_uv` = UDIM texture
# coordinates; never a layer called `uv`, which collides with the flow.
CH_HEAD_ALPHA = "head.alpha"
CH_HEAD_Z = "head.Z"
CH_HEAD_N_X = "head_N.x"
CH_HEAD_N_Y = "head_N.y"
CH_HEAD_N_Z = "head_N.z"
CH_HEAD_UV_X = "head_uv.x"
CH_HEAD_UV_Y = "head_uv.y"
HEAD_CHANNELS = (
    CH_HEAD_ALPHA,
    CH_HEAD_Z,
    CH_HEAD_N_X,
    CH_HEAD_N_Y,
    CH_HEAD_N_Z,
    CH_HEAD_UV_X,
    CH_HEAD_UV_Y,
)

# --- Hero mattes (top-4 soft alpha) ---
CH_MATTE_R = "matte.r"
CH_MATTE_G = "matte.g"
CH_MATTE_B = "matte.b"
CH_MATTE_A = "matte.a"
MATTE_CHANNELS = (CH_MATTE_R, CH_MATTE_G, CH_MATTE_B, CH_MATTE_A)

# --- Ambient occlusion (derived, SSAO post-processor) ---
# Named under the `ao.` layer so Nuke groups it with its future
# siblings (ao.bent_normal when we add it, etc.) instead of landing
# in the "other" catch-all bucket next to un-layered channels.
CH_AO = "ao.a"
AO_CHANNELS = (CH_AO,)

# --- Intrinsics (albedo / irradiance, intrinsic-decomposition passes) ---
# Albedo = view-independent base colour (lighting removed); irradiance =
# the incident-light / shading term such that, in a Lambertian
# approximation, plate ≈ albedo * irradiance. Both are RGB triplets in a
# linear working space so a comper can divide the plate by albedo to
# recover shading, or relight by swapping irradiance. Layered under
# `albedo.` / `irradiance.` so Nuke groups each triplet. First consumer
# is the UniVidX intrinsic pass (Apache-2.0, Wan2.1 backbone).
CH_ALBEDO_R = "albedo.r"
CH_ALBEDO_G = "albedo.g"
CH_ALBEDO_B = "albedo.b"
ALBEDO_CHANNELS = (CH_ALBEDO_R, CH_ALBEDO_G, CH_ALBEDO_B)

CH_IRRADIANCE_R = "irradiance.r"
CH_IRRADIANCE_G = "irradiance.g"
CH_IRRADIANCE_B = "irradiance.b"
IRRADIANCE_CHANNELS = (CH_IRRADIANCE_R, CH_IRRADIANCE_G, CH_IRRADIANCE_B)


# --- Semantic masks (dynamic — one per detected concept) ---
MASK_PREFIX = "mask."
"""Dynamic channels follow the `mask.<concept>` convention, e.g.
`mask.person`, `mask.vehicle`. They're declared at runtime by the matte
pass and written as-is by the ExrSidecarWriter."""


def mask_channel(label: str) -> str:
    """`mask.<label>` with the label made channel-safe: anything but
    letters, digits and `_` becomes `_` (`"brick wall"` -> `mask.brick_wall`).
    Nuke does the same on read, so a raw space would leave our comp script
    pointing at a channel that does not exist."""
    safe = re.sub(r"[^0-9A-Za-z_]+", "_", label.strip()).strip("_")
    return f"{MASK_PREFIX}{safe or 'object'}"


OBJECT_LAYER = "mask_object"
"""Layer of the per-object soft mattes (`mask_object.<object>`), one channel
per tracked object, named like its Cryptomatte object (`person_1`)."""


def object_channel(name: str) -> str:
    """`mask_object.<name>` for a Cryptomatte object name (`person_1`), made
    channel-safe the same way as `mask_channel`."""
    safe = re.sub(r"[^0-9A-Za-z_]+", "_", name.strip()).strip("_")
    return f"{OBJECT_LAYER}.{safe or 'object'}"


def is_mask_channel(name: str) -> bool:
    """True if `name` follows the `mask.<concept>` semantic-mask convention."""
    return name.startswith(MASK_PREFIX) and len(name) > len(MASK_PREFIX)


# --- Cryptomatte (per-object ID mattes, Psyop spec) ---
# Industry-standard "click any object" matte. The `cryptomatte` pass turns
# SAM 3's tracked per-instance masks into ranked (hash-id, coverage) pairs
# Nuke's Cryptomatte node reads natively. Layout: a colour preview
# (`<type>.RGB`) + `levels` ranked channel-groups (`<type>NN.R/G/B/A` =
# id0/cov0/id1/cov1). MUST be written float32 — the ids carry exact hash
# bit-patterns half-float would corrupt. The manifest (name->hex) + the
# `cryptomatte/<keyhash>/*` header keys are stamped by the executor.
CRYPTOMATTE_TYPENAME = "CryptoObject"
CRYPTOMATTE_LEVELS = 3  # 6 ranks; matches Nuke's default


def _cryptomatte_channels(typename: str, levels: int) -> tuple[str, ...]:
    chans = [f"{typename}.{c}" for c in "RGB"]  # colour preview
    for lvl in range(levels):
        chans += [f"{typename}{lvl:02d}.{c}" for c in "RGBA"]  # ranked id/cov pairs
    return tuple(chans)


CRYPTOMATTE_CHANNELS = _cryptomatte_channels(CRYPTOMATTE_TYPENAME, CRYPTOMATTE_LEVELS)


#: EXR layer/channel ordering that Nuke and most EXR viewers expect (design
#: §11.3, trap 8). Writers sort channels against this order before
#: emitting; unknown channels follow in insertion order.
CANONICAL_CHANNEL_ORDER: tuple[str, ...] = (
    *DEPTH_CHANNELS,
    *POSITION_CHANNELS,
    *NORMAL_CHANNELS,
    *AO_CHANNELS,
    *ALBEDO_CHANNELS,
    *IRRADIANCE_CHANNELS,
    *FLOW_CHANNELS,
    *FLOW_FB_CHANNELS,
    *MATTE_CHANNELS,
    *KEY_CHANNELS,
    *SPLAT_CHANNELS,
    *HEAD_CHANNELS,
    *CRYPTOMATTE_CHANNELS,
)


__all__ = [
    "ALBEDO_CHANNELS",
    "AO_CHANNELS",
    "CANONICAL_CHANNEL_ORDER",
    "CH_ALBEDO_B",
    "CH_ALBEDO_G",
    "CH_ALBEDO_R",
    "CH_AO",
    "CH_BACKWARD_U",
    "CH_BACKWARD_V",
    "CH_BACK_FB_X",
    "CH_BACK_FB_Y",
    "CH_BACK_X",
    "CH_BACK_Y",
    "CH_DEPTH_CONFIDENCE",
    "CH_FLOW_CONFIDENCE",
    "CH_FLOW_OCCLUSION",
    "CH_FORWARD_U",
    "CH_FORWARD_V",
    "CH_HEAD_ALPHA",
    "CH_HEAD_N_X",
    "CH_HEAD_N_Y",
    "CH_HEAD_N_Z",
    "CH_HEAD_UV_X",
    "CH_HEAD_UV_Y",
    "CH_HEAD_Z",
    "CH_IRRADIANCE_B",
    "CH_IRRADIANCE_G",
    "CH_IRRADIANCE_R",
    "CH_KEY_A",
    "CH_KEY_B",
    "CH_KEY_G",
    "CH_KEY_R",
    "CH_MATTE_A",
    "CH_MATTE_B",
    "CH_MATTE_G",
    "CH_MATTE_R",
    "CH_MOTION_FB_X",
    "CH_MOTION_FB_Y",
    "CH_MOTION_X",
    "CH_MOTION_Y",
    "CH_NORMALS_CONFIDENCE",
    "CH_N_X",
    "CH_N_Y",
    "CH_N_Z",
    "CH_P_X",
    "CH_P_Y",
    "CH_P_Z",
    "CH_SPLAT_A",
    "CH_SPLAT_B",
    "CH_SPLAT_G",
    "CH_SPLAT_R",
    "CH_SPLAT_Z",
    "CH_Z",
    "CH_Z_MOGE",
    "CH_Z_RAW",
    "CRYPTOMATTE_CHANNELS",
    "CRYPTOMATTE_LEVELS",
    "CRYPTOMATTE_TYPENAME",
    "DEPTH_CHANNELS",
    "FLOW_CHANNELS",
    "FLOW_FB_CHANNELS",
    "FLOW_VECTOR_CHANNELS",
    "HEAD_CHANNELS",
    "IRRADIANCE_CHANNELS",
    "KEY_CHANNELS",
    "MASK_PREFIX",
    "MATTE_CHANNELS",
    "NORMAL_CHANNELS",
    "OBJECT_LAYER",
    "POSITION_CHANNELS",
    "SPLAT_CHANNELS",
    "is_mask_channel",
    "mask_channel",
    "object_channel",
]
