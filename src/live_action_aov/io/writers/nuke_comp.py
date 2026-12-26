# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Comp starter script (`<shot>.comp.nk`): every output of a run, wired up.

Open it in Nuke and everything the tool wrote is already there:

- the plate, and one Read per utility EXR (one multi-layer Read, or one per
  pass folder with the per-pass layout), all relative to the script folder
  so the output folder can be moved or copied to another machine;
- one Shuffle2 per pass, labelled (each mask on its own, depth/normals/flow
  to RGB, mattes and the splat background to RGBA), inside a backdrop per
  pass;
- the camera track (Camera2) with its point cloud (ReadGeo2) in a Scene and
  a ScanlineRender over the plate - the usual matchmove check;
- with a splat + masks: a Keymix that swaps the first masked object for the
  splat background, as a ready example of the clean-up;
- with a head track: the fitted head in 3D, seen by its own plate camera, as
  a wireframe over the plate (`HeadGeo`), next to its passes;
- the matte nodes say which engine made them (`MatteInfo`: LTX Alpha whole
  frame, ViTMatte, ...; SAM hard masks or soft edges), so "where is my LTX
  matte" is answered by reading the node graph.

Nuke quirks this has to follow (each one verified with Nuke 16 `-t`):

- our `mask.*` layer collides with Nuke's built-in `mask` layer, so Nuke
  shows it as `mask_extra.*`; likewise `motion.x/y` -> `motion_extra`,
  `depth.confidence` -> `depth_extra`, a bare `Z_raw` -> `other.Z_raw`;
- channel suffixes r/g/b/a (and R/G/B/A) read as red/green/blue/alpha;
- custom layers must be declared with `add_layer` at the top, or a Shuffle2
  parsed before its Read is evaluated drops its mappings to black.

Nothing here needs Nuke installed: the script is plain text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# Nuke's built-in layers and their channels. A channel of ours in one of
# these layers that is NOT a built-in channel lands in `<layer>_extra`.
_BUILTIN: dict[str, tuple[str, ...]] = {
    "rgba": ("red", "green", "blue", "alpha"),
    "rgb": ("red", "green", "blue"),
    "alpha": ("alpha",),
    "depth": ("Z",),
    "motion": ("u", "v"),
    "forward": ("u", "v"),
    "backward": ("u", "v"),
    "mask": ("a",),
}
_SUFFIX = {"r": "red", "g": "green", "b": "blue", "a": "alpha"}
_RGBA = ("red", "green", "blue", "alpha")

#: Pass folder (per-pass layout) and backdrop group for each EXR layer.
_GROUP_OF_LAYER = {
    "Z": "depth",
    "Z_raw": "depth",
    "moge": "depth",
    "depth": "depth",
    "N": "normals",
    "normals": "normals",
    "P": "position",
    "motion": "flow",
    "back": "flow",
    "forward": "flow",
    "backward": "flow",
    "flow": "flow",
    "ao": "ao",
    "albedo": "intrinsic",
    "irradiance": "intrinsic",
    "splat": "splat",
    "head": "head",
    "head_N": "head",
    "head_uv": "head",
    "key": "matte",
    "matte": "matte",
    "mask": "matte",
    "foreground": "matte",  # LTX whole-frame: foreground that belongs to no object
}

#: Left-to-right order of the pass groups in the DAG.
_GROUP_ORDER = ("matte", "depth", "normals", "position", "ao", "flow", "splat", "intrinsic", "head")

#: What the Shuffle says under its node (the node NAME keeps the raw layer
#: so scripts that look nodes up by name keep working).
_PRETTY_LABEL = {
    "matte": "matte (hero RGBA)",
    # LTX whole frame: everything LTX saw as foreground, owned or not.
    "foreground": "foreground: all LTX foreground\n(owned or not)",
    "depth Z": "Z (depth)",
    "other Z_raw": "Z raw",
    "moge Z": "MoGe-3 Z (per frame)",
    "depth_extra confidence": "depth confidence",
    "N": "N (normals)",
    "P": "P (position, camera space)",
    "ao": "ao (SSAO)",
    "motion_extra": "motion x,y (px)",
    "back": "back x,y (px)",
    "forward": "forward u,v",
    "backward": "backward u,v",
    "flow confidence": "flow confidence",
    "flow occlusion": "flow occlusion",
    "splat": "splat background (RGBA)",
    "splat Z": "splat background Z",
    "head": "head matte",
    "head Z": "head Z (metres)",
    "head_N": "head normals\n(+ head matte in alpha:\nready for a relight)",
    "head_uv": "head texture\ncoordinates (UDIM)",
    "albedo": "albedo",
    "irradiance": "irradiance",
}


def _pretty(label: str) -> str:
    return _PRETTY_LABEL.get(label, label)


#: Pass name / run-report engine -> the name an artist knows.
_ENGINE_NAME = {
    "ltx_alpha_refiner": "LTX Alpha",
    "ltx": "LTX Alpha",
    "vitmatte_refiner": "ViTMatte",
    "vitmatte": "ViTMatte",
    "rvm_refiner": "RVM",
    "matanyone2": "MatAnyone 2",
    "birefnet_refiner": "BiRefNet",
    "chroma_key": "chroma key",
    "sam3_matte": "SAM 3",
    "sam3": "SAM 3",
    "sam3.1": "SAM 3.1",
}
_MODE_NAME = {"whole_frame": "whole frame", "per_object": "per object"}


def engine_name(name: str) -> str:
    return _ENGINE_NAME.get(name, name)


def matte_engine_label(
    refiner: str, engine: str = "", mode: str = "", partial: bool = False
) -> str:
    """What made `matte.rgba`, e.g. "LTX Alpha (whole frame)".

    `refiner` is the pass that ran; `engine` what the run report says it
    really used (LTX falls back to ViTMatte when ComfyUI is not there);
    `mode` the LTX mode; `partial` = some objects were matted another way.
    """
    wanted = engine_name(refiner)
    used = engine_name(engine) if engine else wanted
    if used != wanted:
        return f"{used} ({wanted} did not run)"
    label = f"{used} ({_MODE_NAME.get(mode, mode)})" if mode else used
    return label + ("\nsome objects: fallback, see run report" if partial else "")


@dataclass
class MatteInfo:
    """Which engines made the mattes, for the node labels (all optional)."""

    matte: str = ""  # matte.rgba engine, `matte_engine_label()`
    detector: str = ""  # who made mask.* ("SAM 3.1")
    soft_masks: bool = False  # mask.* refined by the matte engine (all masks)

    def mask_note(self) -> str:
        if self.soft_masks and self.matte:
            return f"soft edge: {self.matte.splitlines()[0]}"
        return f"{self.detector} hard mask" if self.detector else ""


_GROUP_COLOR = {
    "matte": 0x7F4C4CFF,
    "depth": 0x4C5F7FFF,
    "normals": 0x5F4C7FFF,
    "position": 0x5F4C7FFF,
    "flow": 0x4C7F6AFF,
    "splat": 0x7F6A4CFF,
    "intrinsic": 0x7F7F4CFF,
    "cryptomatte": 0x6A6A6AFF,
    "camera": 0x4C6A7FFF,
    "head": 0x7F5A3CFF,
    "head_track 3D": 0x7F5A3CFF,
}


def pass_group(channel: str) -> str:
    """Which pass a sidecar channel belongs to (per-pass folder name)."""
    layer = channel.split(".", 1)[0]
    if layer.lower().startswith("crypto"):
        return "cryptomatte"
    if layer.startswith("mask") or layer.startswith("matte"):
        return "matte"
    return _GROUP_OF_LAYER.get(layer, layer if "." in channel else "other")


def nuke_channel(channel: str) -> str:
    """Our EXR channel name -> the name Nuke gives it on read."""
    layer, dot, chan = channel.partition(".")
    if not dot:
        return "depth.Z" if channel == "Z" else f"other.{channel}"
    chan = _SUFFIX.get(chan.lower(), chan) if len(chan) == 1 else chan
    builtin = _BUILTIN.get(layer)
    if builtin is not None and chan not in builtin:
        layer = f"{layer}_extra"
    return f"{layer}.{chan}"


#: Our colourspace names -> the names in Nuke's own (nuke-default) config.
#: Nuke's Read only undoes the curve: a camera log plate comes out linear in
#: the camera's own gamut, exactly as when an artist picks it by hand.
_NUKE_COLORSPACE = {
    "linear": "linear",
    "lin_rec709": "linear",
    "acescg": "linear",
    "aces2065_1": "linear",
    "srgb_display": "sRGB",
    "rec709_display": "rec709",
    "arri_logc3": "AlexaV3LogC",
    "arri_logc4": "ARRILogC4",
    "sony_slog3": "SLog3",
    "sony_slog3_cine": "SLog3",
    "sony_slog3_venice": "SLog3",
    "sony_slog3_venice_cine": "SLog3",
}


def plate_read_colorspace(colorspace: str | None, plate_pattern: str) -> str | None:
    """The `colorspace` a Nuke Read of the plate needs, or None to leave the
    knob alone: a linear EXR is what Nuke assumes anyway, and a name we do not
    know is better left to the artist than turned into a Read error."""
    name = _NUKE_COLORSPACE.get(str(colorspace or "").strip().lower())
    if name == "linear" and plate_pattern.lower().endswith(".exr"):
        return None
    return name


@dataclass
class CompRead:
    """One utility Read: a path relative to the script and its channels."""

    group: str  # backdrop / folder label ("all passes", "depth", ...)
    rel_pattern: str  # e.g. "shot.utility.####.exr" or "depth/shot.depth.####.exr"
    channels: list[str] = field(default_factory=list)  # OUR channel names


@dataclass
class HeadGeo:
    """The head track's geometry: camera space, so it needs only its camera."""

    camera: str  # a `Camera2 {...}` node (`head_geo.nuke_camera`)
    #: The OBJ sequence (`...head.####.obj`). Not the USD: a ReadGeo2 that
    #: comes from a script opens a USD with none of its objects selected.
    rel_path: str
    made_by: str = ""  # "large model", for the label


def _q(s: str) -> str:
    return s.replace("\\", "/").replace('"', '\\"').replace("\n", "\\n")


def _node_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


class _Script:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.n = 0

    def node(self, cls: str, knobs: list[str], *, inputs: int | None = None) -> None:
        self.lines.append(f"{cls} {{")
        if inputs is not None:
            self.lines.append(f" inputs {inputs}")
        self.lines.extend(f" {k}" for k in knobs)
        self.lines.append("}")

    def set_var(self, var: str) -> None:
        self.lines.append(f"set {var} [stack 0]")

    def push(self, var: str | None) -> None:
        self.lines.append(f"push ${var}" if var else "push 0")


def _shuffles_for(channels: list[str]) -> list[tuple[str, str, list[tuple[str, str]]]]:
    """(label, in1 layer, [(src, dst)]) for every view worth a Shuffle2."""
    by_layer: dict[str, list[str]] = {}
    for ch in channels:
        n = nuke_channel(ch)
        by_layer.setdefault(n.split(".", 1)[0], []).append(n)
    out: list[tuple[str, str, list[tuple[str, str]]]] = []
    for layer, chans in by_layer.items():
        if layer.lower().startswith("crypto"):
            continue  # the Cryptomatte node reads those
        if layer.startswith("mask"):
            # One view per object: its matte in all four channels.
            for c in chans:
                out.append((c.split(".", 1)[1], layer, [(c, f"rgba.{d}") for d in _RGBA]))
            continue
        names = {c.split(".", 1)[1]: c for c in chans}
        rgba = [names[d] for d in _RGBA if d in names]
        rest = [c for c in chans if c not in rgba]
        if rgba == [names.get("alpha")]:
            # Alpha only (foreground.a, ao.a): in all four channels, like a
            # mask, or the Viewer shows black RGB and the matte looks missing.
            out.append((layer, layer, [(rgba[0], f"rgba.{d}") for d in _RGBA]))
        elif rgba:
            out.append((layer, layer, [(c, f"rgba.{c.split('.', 1)[1]}") for c in rgba]))
        if len(rest) > 1 and not rgba:
            out.append(
                (layer, layer, [(c, f"rgba.{d}") for c, d in zip(rest, _RGBA[:3], strict=False)])
            )
        else:
            for c in rest:
                out.append((c.replace(".", " "), layer, [(c, f"rgba.{d}") for d in _RGBA[:3]]))
    return out


def _add_layers(channels: list[str]) -> list[str]:
    """`add_layer` lines for every non-built-in layer we reference."""
    layers: dict[str, list[str]] = {}
    for ch in channels:
        n = nuke_channel(ch)
        layer = n.split(".", 1)[0]
        if layer in _BUILTIN:
            continue
        layers.setdefault(layer, [])
        if n not in layers[layer]:
            layers[layer].append(n)
    return [f"add_layer {{{layer} {' '.join(chs)}}}" for layer, chs in layers.items()]


def _mappings(
    pairs: list[tuple[str, str]], in_layer_order: list[str], alpha_from: list[str] | None = None
) -> str:
    """`alpha_from`: the second input layer's channels; its alpha goes to rgba.alpha."""
    items = []
    for src, dst in pairs:
        src_idx = in_layer_order.index(src) if src in in_layer_order else 0
        dst_idx = _RGBA.index(dst.split(".", 1)[1])
        items.append(f"{src} 0 {src_idx} {dst} 0 {dst_idx}")
    # Unmapped rgba outputs go black (Shuffle2 always lists all four).
    mapped = {dst for _, dst in pairs}
    if alpha_from:
        src = next(c for c in alpha_from if c.endswith(".alpha"))
        items.append(f"{src} 1 {alpha_from.index(src)} rgba.alpha 0 3")
        mapped.add("rgba.alpha")
    for d in _RGBA:
        if f"rgba.{d}" not in mapped:
            items.append(f"black -1 -1 rgba.{d} 0 {_RGBA.index(d)}")
    return f'"{len(items)} ' + " ".join(items) + '"'


def render_comp_script(
    *,
    shot_name: str,
    plate_pattern: str,
    frame_range: tuple[int, int],
    resolution: tuple[int, int],
    pixel_aspect: float,
    reads: list[CompRead],
    camera_nk: Path | None = None,
    points_obj_rel: str | None = None,
    points_tex_rel: str | None = None,
    crypto_rel_pattern: str | None = None,
    matte_info: MatteInfo | None = None,
    plate_colorspace: str | None = None,
    head_geo: HeadGeo | None = None,
    note: str = "",
) -> str:
    info = matte_info or MatteInfo()
    first, last = int(frame_range[0]), int(frame_range[1])
    w, h = int(resolution[0]), int(resolution[1])
    fmt = f"{w} {h} 0 0 {w} {h} {pixel_aspect:g} LiveActionAOV_{_node_name(shot_name)}"
    here = "[file dirname [value root.name]]"
    all_channels = [c for r in reads for c in r.channels]
    plate_cs = plate_read_colorspace(plate_colorspace, plate_pattern)
    s = _Script()
    s.lines += [
        "#! nuke",
        "# Generated by LiveActionAOV: every output of this run, wired up.",
        "# Paths are relative to this script - keep it inside the output folder.",
        "Root {",
        " inputs 0",
        f" first_frame {first}",
        f" last_frame {last}",
        # A geometry sequence is read at the script's frame on opening.
        *([f" frame {first}"] if head_geo is not None else []),
        f' format "{fmt}"',
        # The plate's colourspace name belongs to Nuke's own config: under
        # another one (a studio's OCIO default) the Read would not find it.
        *([" colorManagement Nuke", " OCIO_config nuke-default"] if plate_cs else []),
        "}",
        *_add_layers(all_channels),
    ]

    read_knobs = [
        f'format "{w} {h} 0 0 {w} {h} {pixel_aspect:g} "',
        f"first {first}",
        f"last {last}",
        f"origfirst {first}",
        f"origlast {last}",
        "origset true",
    ]
    # --- plate ---
    s.node(
        "Read",
        [
            f'file "{_q(plate_pattern)}"',
            *read_knobs,
            *([f"colorspace {plate_cs}"] if plate_cs else []),
            "name Plate",
            "label PLATE",
            "xpos 0",
            "ypos -400",
        ],
        inputs=0,
    )
    s.set_var("Nplate")

    x = 250
    mask_var: str | None = None
    splat_var: str | None = None
    backdrops: list[tuple[str, int, int, int, int]] = []
    for ri, rd in enumerate(reads):
        rname = f"Read_{_node_name(rd.group)}"
        s.node(
            "Read",
            [
                f'file "{here}/{_q(rd.rel_pattern)}"',
                *read_knobs,
                "raw true",  # data passes: never colour-convert
                f"name {rname}",
                f'label "{_q(rd.group)}"',
                f"xpos {x}",
                "ypos -400",
            ],
            inputs=0,
        )
        rvar = f"Nread{ri}"
        s.set_var(rvar)
        order: dict[str, list[str]] = {}
        for ch in rd.channels:
            n = nuke_channel(ch)
            order.setdefault(n.split(".", 1)[0], []).append(n)
        # Shuffles grouped per pass (matte | depth | normals | ... | splat),
        # left to right, one backdrop per group: a multi-layer EXR reads
        # like the per-pass layout instead of one long strip of nodes.
        group_of_layer: dict[str, str] = {}
        for ch in rd.channels:
            group_of_layer.setdefault(nuke_channel(ch).split(".", 1)[0], pass_group(ch))
        by_group: dict[str, list[tuple[str, str, list[tuple[str, str]]]]] = {}
        for sh in _shuffles_for(rd.channels):
            by_group.setdefault(group_of_layer.get(sh[1], "other"), []).append(sh)
        masks = [n for n in (nuke_channel(c) for c in rd.channels) if n.startswith("mask")]
        if masks and mask_var is None:
            by_group.setdefault("matte", [])
        groups = sorted(
            by_group.items(),
            key=lambda kv: _GROUP_ORDER.index(kv[0]) if kv[0] in _GROUP_ORDER else 99,
        )
        sx = x
        k = 0
        for g, items in groups:
            gx = sx
            for label, layer, pairs in items:
                if k:
                    s.push(rvar)
                k += 1
                sname = _node_name(f"{layer}_{label}")
                text = _pretty(label)
                if layer == "matte" and info.matte:
                    text += f"\n{info.matte}\nr g b a = heroes 1-4"
                elif layer == "mask_extra" and info.mask_note():
                    text += f"\n{info.mask_note()}"  # canonical mask.*, not a compare suffix
                # The head's normals carry its matte: one node a relight can use.
                alpha = order.get("head") if layer == "head_N" else None
                alpha = alpha if alpha and "head.alpha" in alpha else None
                s.node(
                    "Shuffle2",
                    [
                        "fromInput1 {{0} B}",
                        f"in1 {layer}",
                        "fromInput2 {{0} B}",
                        *(["in2 head"] if alpha else []),
                        f"mappings {_mappings(pairs, order.get(layer, []), alpha)}",
                        f"name {sname}",
                        f'label "{_q(text)}"',
                        f"xpos {sx}",
                        "ypos -250",
                    ],
                )
                if (
                    layer == "splat"
                    and any(d == "rgba.alpha" for _, d in pairs)
                    and splat_var is None
                ):
                    splat_var = "Nsplat"
                    s.set_var(splat_var)
                sx += 110
            # All objects in one matte (max of every mask): handy on its own
            # and the mask of the splat-fill example below.
            if g == "matte" and masks and mask_var is None:
                if k:
                    s.push(rvar)
                k += 1
                expr = masks[0]
                mask_label = info.mask_note()
                all_label = f"every mask (max)\n{mask_label}" if mask_label else "every mask (max)"
                for m in masks[1:]:
                    expr = f"max({expr}, {m})"
                s.node(
                    "Expression",
                    [
                        *(f'expr{i} "{expr}"' for i in range(4)),
                        "name All_objects_matte",
                        f'label "{_q(all_label)}"',
                        f"xpos {sx}",
                        "ypos -250",
                    ],
                )
                mask_var = "Nmask"
                s.set_var(mask_var)
                sx += 110
            gw = max(sx - gx, 110)
            # The backdrop of the first group also covers the Read above it.
            top = -460 if gx == x else -310
            backdrops.append((g, gx - 20, top, gw + 20, 260 if gx == x else 110))
            sx += 50
        width = max(sx - 50 - x, 110)
        x += width + 60

    # --- cryptomatte (lossless sibling file, or inside the multi-layer EXR) ---
    if crypto_rel_pattern:
        s.node(
            "Read",
            [
                f'file "{here}/{_q(crypto_rel_pattern)}"',
                *read_knobs,
                "raw true",
                "name Read_cryptomatte",
                f"xpos {x}",
                "ypos -400",
            ],
            inputs=0,
        )
        s.node("Cryptomatte", ["name Cryptomatte_objects", f"xpos {x}", "ypos -250"])
        backdrops.append(("cryptomatte", x - 20, -460, 130, 260))
        x += 190

    # --- splat clean-up example: plate with the first masked object swapped
    # for the splat background ---
    if splat_var and mask_var:
        s.push(mask_var)
        s.push(splat_var)
        s.push("Nplate")
        s.node(
            "Keymix",
            [
                "channels rgba",
                "name SplatFill_example",
                'label "plate with every masked object\\nreplaced by the splat background\\n(check splat.alpha: unseen areas are empty)"',
                "xpos 0",
                "ypos -50",
            ],
            inputs=3,
        )

    # --- camera track + point cloud + matchmove check ---
    if camera_nk is not None and camera_nk.exists():
        cam_text = camera_nk.read_text(encoding="utf-8")
        start = cam_text.find("Camera2 {")
        if start >= 0:
            cx = x
            cam = cam_text[start:].rstrip()
            cam = re.sub(r"\n xpos [^\n]*|\n ypos [^\n]*", "", cam)
            cam = cam[:-1].rstrip() + f"\n xpos {cx + 220}\n ypos -250\n}}"
            s.lines.append(cam)
            s.set_var("Ncam")
            scene_in = 0
            if points_obj_rel:
                if points_tex_rel:
                    # The cloud made for looking at: small quads, their colours
                    # in an atlas the geometry reads as its texture.
                    s.node(
                        "Read",
                        [
                            f'file "{here}/{_q(points_tex_rel)}"',
                            "origset true",
                            "name PointCloud_colours",
                            'label "colours of the point cloud"',
                            f"xpos {cx}",
                            "ypos -520",
                        ],
                        inputs=0,
                    )
                s.node(
                    "ReadGeo2",
                    [
                        f'file "{here}/{_q(points_obj_rel)}"',
                        "name PointCloud",
                        'label "the set as a point cloud\\n(look at it in the 3D viewer)"'
                        if points_tex_rel
                        else 'label "camera track points"',
                        f"xpos {cx}",
                        "ypos -400",
                    ],
                    inputs=1 if points_tex_rel else 0,
                )
                scene_in = 1
            s.node("Scene", ["name Scene_track", f"xpos {cx + 10}", "ypos -280"], inputs=scene_in)
            s.set_var("Nscene")
            s.push("Ncam")
            s.push("Nscene")
            s.push("Nplate")
            s.node(
                "ScanlineRender",
                [
                    "name Render_track_check",
                    'label "plate + tracked camera\\n(add Cards/geo to the Scene)"',
                    f"xpos {cx}",
                    "ypos -150",
                ],
                inputs=3,
            )
            if points_tex_rel:
                # A dense cloud hides the plate it is rendered over: half and
                # half is the view that shows whether the track holds.
                s.set_var("Ncheck")
                s.push("Nplate")
                s.push("Ncheck")
                s.node(
                    "Merge2",
                    [
                        "operation copy",
                        "mix 0.5",
                        "name Track_check_half",
                        'label "the cloud at 50% over the plate:\\ndoes it stick?"',
                        f"xpos {cx}",
                        "ypos -70",
                    ],
                    inputs=2,
                )
            backdrops.append(
                (
                    "camera",
                    cx - 20,
                    -580 if points_tex_rel else -460,
                    340,
                    600 if points_tex_rel else 380,
                )
            )

            x += 380

    # --- head track: the fitted head through its own camera, over the plate ---
    if head_geo is not None:
        hx = x
        made_by = f"\\n{_q(head_geo.made_by)}" if head_geo.made_by else ""
        s.lines.append(head_geo.camera.rstrip())
        s.lines[-1] = re.sub(
            r"\n xpos [^\n]*\n ypos [^\n]*", f"\n xpos {hx + 220}\n ypos -250", s.lines[-1]
        )
        s.set_var("Nheadcam")
        s.node(
            "ReadGeo2",
            [
                f'file "{here}/{_q(head_geo.rel_path)}"',
                f"range_first {first}",
                f"range_last {last}",
                "display wireframe",
                "render_mode wireframe",
                "name Head_mesh",
                f'label "the tracked head{made_by}\\n(camera space, metres)"',
                f"xpos {hx}",
                "ypos -400",
            ],
            inputs=0,
        )
        s.node("Scene", ["name Scene_head", f"xpos {hx + 10}", "ypos -280"], inputs=1)
        s.set_var("Nheadscene")
        s.push("Nheadcam")
        s.push("Nheadscene")
        s.push("Nplate")
        s.node(
            "ScanlineRender",
            [
                "name Head_over_plate",
                'label "the head over the plate:\\ndoes it stick?\\n(frames to check: run report)"',
                f"xpos {hx}",
                "ypos -150",
            ],
            inputs=3,
        )
        backdrops.append(("head_track 3D", hx - 20, -460, 340, 400))

    if note:
        s.node(
            "StickyNote",
            [
                "name Note_versions",
                f'label "{_q(note).replace(chr(10), chr(92) + "n")}"',
                "note_font_size 24",
                "xpos 0",
                "ypos -620",
            ],
            inputs=0,
        )

    bd_lines: list[str] = []
    for i, (label, bx, by, bw, bh) in enumerate(backdrops):
        title = f"matte: {info.matte.splitlines()[0]}" if label == "matte" and info.matte else label
        bd_lines += [
            "BackdropNode {",
            " inputs 0",
            f" name Backdrop_{i}_{_node_name(label)}",
            f" tile_color 0x{_GROUP_COLOR.get(label.split('/')[0], 0x555555FF):08x}",
            f' label "<center><b>{_q(title)}</b>"',
            " note_font_size 24",
            f" xpos {bx}",
            f" ypos {by}",
            f" bdwidth {bw}",
            f" bdheight {bh}",
            "}",
        ]
    # Backdrops first so they sit behind the nodes in the DAG.
    head_end = s.lines.index("}") + 1 + len(_add_layers(all_channels))
    s.lines[head_end:head_end] = bd_lines
    return "\n".join(s.lines) + "\n"


def write_comp_script(path: Path, **kwargs: object) -> Path:
    path.write_text(render_comp_script(**kwargs), encoding="utf-8")  # type: ignore[arg-type]
    return path


__all__ = [
    "CompRead",
    "HeadGeo",
    "MatteInfo",
    "engine_name",
    "matte_engine_label",
    "nuke_channel",
    "pass_group",
    "plate_read_colorspace",
    "render_comp_script",
    "write_comp_script",
]
