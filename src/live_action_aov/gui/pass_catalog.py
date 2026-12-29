"""The user-facing catalog of models the GUI Passes section exposes.

Central registry so adding a new model to the tool is a one-line edit
in this file. The Inspector reads the catalog and auto-generates a
section + checkboxes; the submit worker reads it to know which
"virtual" entries (matte combos) need to be expanded into multiple
`PassConfig` entries for the executor.

Separating this from the plugin registry itself is deliberate: the
registry knows every pass class that's installed; the catalog knows
which of those should be exposed to the user, how to group them,
what license label to show, and which are composite.

`expansion` is what the submit worker sends to the executor. A plain
single-plugin model expands to one name; matte combos expand to two
(detector + refiner) so the Matte UX stays a single checkbox instead
of asking the user to pair them manually.
"""

from __future__ import annotations

from dataclasses import dataclass

from live_action_aov.licences import STABILITY, Terms


@dataclass(frozen=True)
class ModelEntry:
    key: str  # stored in ShotState.enabled_models — stable identifier
    label: str  # rendered in the inspector
    # The licence shown in the tooltip: each expanded plugin's `License.spdx`,
    # joined with " / " (tests/test_gui/test_licence_labels.py keeps them in
    # sync). An entry whose submit adds more passes may append " + <note>".
    license_tag: str
    commercial: bool  # False = research only: hidden by default, asks at Run
    expansion: tuple[str, ...]  # concrete plugin names fed to the executor
    # Hidden entries stay resolvable (legacy sessions expand fine) but are
    # not rendered — the old per-engine Matte combos live on this way.
    hidden: bool = False
    # Params this entry sets on its last plugin, for entries that are two
    # settings of one pass (the head track's landmark model).
    params: tuple[tuple[str, object], ...] = ()
    # A tick box under the entry, on by default: off runs `option_off` (the
    # key of a hidden entry) instead of this one.
    option: str = ""
    option_off: str = ""
    # One line under the entry, when the label is not enough.
    note: str = ""
    # A line shown only on a card under `core.hardware.SMALL_CARD_GB`.
    small_card_note: str = ""
    # Paid work is fine on these conditions: a line under the entry, a note the
    # first time it is used. Same words as the pass's `License.conditions`.
    terms: Terms | None = None


# Grouped by category; rendering order inside a category is the list
# order, so the commercial-safe default sits at the top of each group.
PASS_CATALOG: dict[str, list[ModelEntry]] = {
    # "Motion" (not "Flow") to match VFX terminology and the
    # `motion.x/y` channel names the executor actually emits. The
    # plugin name stays `flow` — only the user-facing label changed.
    "Motion": [
        ModelEntry("flow", "RAFT", "BSD-3-Clause", True, ("flow",)),
        # Large-displacement / textureless-robust alternative; ~5x slower
        # than RAFT and ~6 GB VRAM at 952 px. Bench: see passes/flow/megaflow.py.
        ModelEntry(
            "flow_megaflow",
            "MegaFlow (large motion, slower)",
            "Apache-2.0",
            True,
            ("flow_megaflow",),
            small_card_note="Can be very slow on this card. RAFT is the lighter one.",
        ),
    ],
    "Depth": [
        # VDA Small's steadiness, fitted to MoGe-3's metres: Z in metres that
        # does not move frame to frame, P from it with MoGe-3's FOV.
        ModelEntry(
            "video_depth_steady",
            "Video Depth Anything - steadier, softer",
            "Apache-2.0 / MIT",
            True,
            ("video_depth_steady",),
            option="Real metres (off: near / far only, no unit)",
            option_off="video_depth_anything",
        ),
        ModelEntry(
            "depth_anything_v2",
            "Depth Anything v2 - relative, per frame",
            "Apache-2.0",
            True,
            ("depth_anything_v2",),
        ),
        # MoGe-3 serves the Depth and the Normals slot from ONE pass: both
        # entries expand to `moge3`, the submit worker tells it which outputs
        # to write (so it never overwrites another depth/normals backend).
        ModelEntry(
            "moge3_depth",
            "MoGe-3 - metres, sharp, per frame",
            "MIT",
            True,
            ("moge3",),
        ),
        ModelEntry(
            "video_depth_anything",
            "Video Depth Anything, relative",
            "Apache-2.0",
            True,
            ("video_depth_anything",),
            hidden=True,  # "Real metres" off, on the first entry
        ),
        ModelEntry(
            "depthcrafter",
            "DepthCrafter - relative, steady",
            "LicenseRef-DepthCrafter-Tencent-NC",
            False,
            ("depthcrafter",),
        ),
        ModelEntry(
            "depthpro",
            "DepthPro - metres, sharp",
            "Apple-ML-Research",
            False,
            ("depthpro",),
            note="Works frame by frame.",
        ),
        # Bridge to an EXTERNAL env (A:/AI/marigold-v2): 20B backbone, per-
        # image, ~17 GB VRAM at 1024. Sees THROUGH glass/water.
        ModelEntry(
            "marigold_v2_depth_seethrough",
            "Marigold V2 - relative, through glass",
            "Apache-2.0",
            True,
            ("marigold_v2_depth_seethrough",),
            note="Heavy: slow, and it wants a big card.",
        ),
    ],
    "Albedo": [
        ModelEntry(
            "marigold_v2_albedo",
            "Marigold V2 albedo (heavy)",
            "Apache-2.0",
            True,
            ("marigold_v2_albedo",),
        ),
    ],
    "Normals": [
        ModelEntry("moge3_normals", "MoGe-3 - sharp, per frame", "MIT", True, ("moge3",)),
        ModelEntry("dsine", "DSINE", "LicenseRef-DSINE-Imperial-NC", False, ("dsine",)),
        ModelEntry(
            "normalcrafter",
            "NormalCrafter - steady, whole clip",
            "MIT+Apache-2.0+SVD-Community",
            True,
            ("normalcrafter",),
            note="Wants a big card (32 GB class); not tested on smaller ones.",
            terms=STABILITY,
        ),
    ],
    "Matte": [
        # ONE switch (field feedback: five engine combos were confusing).
        # The default engine is a dropdown next to it; per-object engines
        # are set on the Masks tab. Expansion carries only the detector —
        # the submit worker appends the engine passes.
        ModelEntry(
            "sam3_matte_on",
            "Matte (SAM + soft-edge engine)",
            "SAM-License-1.0 + the engine's own licence",
            True,
            ("sam3_matte",),
        ),
        # --- legacy combos: resolvable for old sessions, not rendered ---
        ModelEntry(
            "sam3_rvm",
            "SAM3 + RVM",
            "SAM-License-1.0 / GPL-3.0-only",
            True,
            ("sam3_matte", "rvm_refiner"),
            hidden=True,
        ),
        ModelEntry(
            "sam3_birefnet",
            "SAM3 + BiRefNet (soft edges)",
            "SAM-License-1.0 / MIT",
            True,
            ("sam3_matte", "birefnet_refiner"),
            hidden=True,
        ),
        ModelEntry(
            "sam3_vitmatte",
            "SAM3 + ViTMatte (trimap soft edges)",
            "SAM-License-1.0 / MIT+Apache-2.0",
            True,
            ("sam3_matte", "vitmatte_refiner"),
            hidden=True,
        ),
        ModelEntry(
            "sam3_chromakey",
            "SAM3 + Chroma Key (green/blue screen)",
            "SAM-License-1.0 / BUSL-1.1",
            True,
            ("sam3_matte", "chroma_key"),
            hidden=True,
        ),
        # Compare mode: run ALL refiners side by side. Each lands in its own
        # layer (matte_rvm.* / matte_birefnet.* / matte_vitmatte.*, and
        # mask_<engine>.<name> in all-masks mode) so the comper picks the
        # best algorithm per shot in Nuke. ~3x refiner time.
        ModelEntry(
            "sam3_all_refiners",
            "SAM3 + ALL refiners (compare, 3x slower)",
            "SAM-License-1.0 / GPL-3.0-only / MIT / MIT+Apache-2.0 / BUSL-1.1",
            True,
            ("sam3_matte", "rvm_refiner", "birefnet_refiner", "vitmatte_refiner", "chroma_key"),
            hidden=True,
        ),
        # SAM3 + MatAnyone2 intentionally withheld from the GUI
        # catalog until the MatAnyone2 refiner's `_refine_instance`
        # is implemented (currently a stub that raises
        # NotImplementedError). CLI users with `--refiner matanyone2`
        # still get a clear error pointing at the stub; GUI users
        # shouldn't have a broken option staring at them. Add back
        # once the real torch.hub load + recurrent forward lands.
    ],
    # Cryptomatte — one checkbox, two plugins: SAM 3 detects/tracks every
    # instance, the cryptomatte encoder packs them into Nuke's click-any-
    # object ID format. Commercial follows SAM 3 (SAM-License, military
    # carve-out); the encoder itself is MIT.
    "Key": [
        # The KEYER product (distinct from the SAM-bounded chroma_key roto):
        # keys the WHOLE plate against the green/blue screen. Emits key.rgba
        # = despilled premultiplied plate + screen-pull alpha. Standalone —
        # no SAM, no models; auto-detects green vs blue.
        ModelEntry(
            "screen_pull",
            "Screen pull (RGBA + despill)",
            "BUSL-1.1",
            True,
            ("screen_pull",),
        ),
    ],
    # Camera track: classical SfM (pycolmap, CPU). Writes camera/
    # (Nuke .nk camera + JSON + sparse .ply + COLMAP model), no EXR channels.
    # With Matte on in the same job, every SAM 3 object is masked out of
    # the features (matchmove garbage matte for free).
    "Camera": [
        ModelEntry(
            "camera_pycolmap",
            "Camera + point cloud",
            "BSD-3-Clause",
            True,
            ("camera_pycolmap",),
            note="The solved shot camera and a point cloud of the set, ready for Nuke.",
        ),
        # Gaussian splat of the static scene on top of the camera solve:
        # background (SAM 3 objects excluded) + multi-view depth. Expands
        # to the camera track too, so ticking it alone is enough. Needs the
        # gsplat wheel (docs/gaussian_splat.md).
        ModelEntry(
            "splat_gsplat",
            "Camera + point cloud + 3D background",
            "BSD-3-Clause / Apache-2.0",
            True,
            ("camera_pycolmap", "splat_gsplat"),
            note="All of the above, plus the set behind the people as a Gaussian splat (slower).",
        ),
        # What a run added to an earlier one makes ("Start from").
        ModelEntry(
            "splat_only", "3D background only", "Apache-2.0", True, ("splat_gsplat",), hidden=True
        ),
    ],
    # A 3D head that follows the actor (Google GNM), in its own environment
    # (`liveaov setup-head`) and on the CPU. Never in the recommended set.
    "Head": [
        ModelEntry(
            "head_track",
            "Head track",
            "Apache-2.0",
            True,
            ("head_track",),
            params=(("landmark_model", "small"),),
            note="Matte, 3D mesh, normals and UVs of the head. Slow: it runs on the CPU, the graphics card stays free.",
        ),
        ModelEntry(
            "head_track_large",
            "Head track, hard shots",
            "Apache-2.0",
            True,
            ("head_track",),
            params=(("landmark_model", "large"),),
            note="The same passes, follows better through motion blur. Much slower.",
        ),
    ],
    "Cryptomatte": [
        ModelEntry(
            "cryptomatte",
            "Cryptomatte (object IDs)",
            "SAM-License-1.0 / BUSL-1.1",
            True,
            ("sam3_matte", "cryptomatte"),
        ),
    ],
}


#: Normals that "Steady normals" works on: the per-frame ones (NormalCrafter
#: already looks at the whole clip). Catalog key -> plugin.
STEADY_NORMALS = {"moge3_normals": "moge3", "dsine": "dsine"}


def find_entry(key: str) -> ModelEntry | None:
    for entries in PASS_CATALOG.values():
        for e in entries:
            if e.key == key:
                return e
    return None


def shown_as(key: str) -> tuple[str, bool]:
    """(the entry the app shows for `key`, is its option ticked): a hidden
    "option off" key belongs to the entry that carries the tick box."""
    for entries in PASS_CATALOG.values():
        for e in entries:
            if e.option_off == key:
                return e.key, False
    return key, True


def expand_models(keys: list[str]) -> list[str]:
    """Turn a list of catalog keys into the concrete plugin-name
    sequence the executor receives. Duplicates collapsed in order (a
    user who enabled both `sam3_rvm` and some other SAM3-based model
    doesn't run SAM3 twice).
    """
    out: list[str] = []
    seen: set[str] = set()
    for k in keys:
        entry = find_entry(k)
        targets = entry.expansion if entry else (k,)
        for t in targets:
            if t not in seen:
                out.append(t)
                seen.add(t)
    return out


def entry_params(keys: list[str], plugin: str) -> dict[str, object]:
    """The params the enabled entries set on `plugin` (`ModelEntry.params`)."""
    out: dict[str, object] = {}
    for k in keys:
        e = find_entry(k)
        if e is not None and e.params and e.expansion[-1] == plugin:
            out.update(dict(e.params))
    return out


#: Plugins with no catalog entry of their own (or several), in artist words.
_PLUGIN_LABEL = {
    "sam3_matte": "Object masks (SAM)",
    "ltx_alpha_refiner": "LTX Alpha mattes",
    "vitmatte_refiner": "ViTMatte mattes",
    "birefnet_refiner": "BiRefNet mattes",
    "rvm_refiner": "RVM mattes",
    "chroma_key": "Chroma key mattes",
    "head_track": "Head track",
    "moge3": "MoGe-3 (depth / normals)",
    "splat_gsplat": "Gaussian splat (background)",
    "video_depth_steady": "Video Depth Anything (metres)",
    "video_depth_anything": "Video Depth Anything (relative)",
}


def pass_label(plugin: str) -> str:
    """What the artist calls a plugin: its catalog label, else its name."""
    if plugin in _PLUGIN_LABEL:
        return _PLUGIN_LABEL[plugin]
    for entries in PASS_CATALOG.values():
        for e in entries:
            if not e.hidden and e.expansion[-1] == plugin:
                return e.label
    return plugin


def has_noncommercial(keys: list[str]) -> list[ModelEntry]:
    """Return the subset of enabled models that are research-only — used by
    the question before a run, which lists them by name.
    """
    out: list[ModelEntry] = []
    for k in keys:
        e = find_entry(k)
        if e is not None and not e.commercial:
            out.append(e)
    return out


def recommended_models(steady_depth: bool = True) -> list[str]:
    """The set we run daily: mattes + Cryptomatte, steady depth in metres,
    MoGe-3 normals, RAFT motion, camera track with the Gaussian splat
    background. `steady_depth=False` gives the previous set (MoGe-3 depth,
    per frame). Falls back to the camera alone when gsplat is not installed
    (it needs a compiled wheel), so the click never selects a pass that
    cannot run."""
    import importlib.util

    camera = "splat_gsplat" if importlib.util.find_spec("gsplat") else "camera_pycolmap"
    depth = "video_depth_steady" if steady_depth else "moge3_depth"
    return ["sam3_matte_on", "cryptomatte", depth, "moge3_normals", "flow", camera]


__all__ = [
    "PASS_CATALOG",
    "STEADY_NORMALS",
    "ModelEntry",
    "entry_params",
    "expand_models",
    "find_entry",
    "has_noncommercial",
    "pass_label",
    "recommended_models",
    "shown_as",
]
