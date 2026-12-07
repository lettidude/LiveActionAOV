# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Focal prior for the camera solve from the plate's lens metadata.

A focal length in mm only becomes a focal in pixels with the width of the
sensor area the plate shows. That width comes from, in order:

1. the OpenEXR 3.2 camera attributes (`sensorAcquisitionRectangle` x
   `sensorPhotositePitch`, or `sensorOverallDimensions`);
2. a known ARRI sensor (photosite pitch by camera model) times the source
   width the converter recorded (`nuke/input/width`, e.g. ARRIRAW open gate
   scaled to a 4K EXR) - only when its aspect matches the plate;
3. the film back the artist typed (`haperture_mm`), when they typed one.

Nothing found = no prior: a wrong film back would make a wrong prior, which
is worse than none. Pure helpers, no pycolmap here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

#: Photosite pitch (micrometres) of ARRI sensors, matched on the lower-case
#: camera model string with spaces / dashes removed. ALEV III (8.25 um):
#: ALEXA / XT / SXT / Mini / Mini LF / LF / 65, AMIRA. ALEV 4 (6.075 um):
#: ALEXA 35.
_ARRI_PITCH_UM: tuple[tuple[str, float], ...] = (
    ("alexa35", 6.075),
    ("alexa65", 8.25),
    ("minilf", 8.25),
    ("alexalf", 8.25),
    ("alexamini", 8.25),
    ("alexasxt", 8.25),
    ("alexaxt", 8.25),
    ("amira", 8.25),
    ("alexa", 8.25),
)


@dataclass(frozen=True)
class LensPrior:
    """Lens focal (mm) and the sensor width (mm) the plate spans."""

    focal_mm: float
    sensor_width_mm: float
    source: str  # where the sensor width came from (log / report)

    def focal_px(self, width_px: float) -> float:
        """Focal in pixels for an image `width_px` wide."""
        return self.focal_mm / self.sensor_width_mm * float(width_px)

    def fov_x_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.sensor_width_mm / (2.0 * self.focal_mm)))


def _attr(attrs: dict[str, Any], *suffixes: str) -> Any:
    """First attribute whose key ends with one of `suffixes` (case-insensitive)."""
    low = {str(k).lower(): v for k, v in (attrs or {}).items()}
    for suf in suffixes:
        s = suf.lower()
        for k, v in low.items():
            if k == s or k.endswith("/" + s) or k.endswith(":" + s):
                return v
    return None


def _floats(v: Any) -> list[float]:
    if v is None:
        return []
    if isinstance(v, int | float):
        return [float(v)]
    try:
        return [float(x) for x in v]
    except (TypeError, ValueError):
        pass
    try:  # "(6560, 3100)" / "6560 3100"
        txt = str(v).strip("()[] ").replace(",", " ")
        return [float(x) for x in txt.split()]
    except ValueError:
        return []


def _positive(v: Any) -> float | None:
    vals = _floats(v)
    return vals[0] if vals and vals[0] > 0 else None


def sensor_width_mm(
    attrs: dict[str, Any], plate_wh: tuple[int, int], user_haperture_mm: float | None = None
) -> tuple[float | None, str]:
    """(width of the sensor area the plate shows in mm, where it came from);
    (None, why) when the header does not say and the artist gave no film back."""
    pw, ph = plate_wh
    # 1. OpenEXR 3.2 standard camera attributes.
    pitch = _positive(_attr(attrs, "sensorPhotositePitch"))  # micrometres
    rect = _floats(_attr(attrs, "sensorAcquisitionRectangle"))
    if pitch and len(rect) == 4:
        photosites = abs(rect[2] - rect[0]) + 1.0  # box2i: inclusive min / max
        if photosites > 1:
            return photosites * pitch / 1000.0, "EXR sensorAcquisitionRectangle x photosite pitch"
    overall = _floats(_attr(attrs, "sensorOverallDimensions"))
    if overall and overall[0] > 0:
        return overall[0], "EXR sensorOverallDimensions"
    # 2. A known ARRI sensor times the source width the converter recorded.
    model = _attr(attrs, "CameraModel")
    if model is not None:
        key = "".join(ch for ch in str(model).lower() if ch.isalnum())
        arri_pitch = next((p for name, p in _ARRI_PITCH_UM if name in key), None)
        src_w = _positive(_attr(attrs, "input/width"))
        src_h = _positive(_attr(attrs, "input/height"))
        if arri_pitch and src_w and src_h and pw > 0 and ph > 0:
            if abs(src_w / src_h - pw / ph) <= 0.01 * (pw / ph):
                return (
                    src_w * arri_pitch / 1000.0,
                    f"{model} sensor ({arri_pitch:g} um photosites x {src_w:.0f} source px)",
                )
    # 3. The film back the artist typed.
    if user_haperture_mm and user_haperture_mm > 0:
        return float(user_haperture_mm), "haperture_mm (film back set by the artist)"
    return None, "no sensor size in the header and no film back set (haperture_mm)"


def lens_focal_from_attrs(attrs: dict[str, Any]) -> float | None:
    """Lens focal length (mm): ARRI `.../FocalLength`, or the OpenEXR 3.2
    `nominalFocalLength` / `effectiveFocalLength`."""
    for key in ("effectiveFocalLength", "nominalFocalLength", "FocalLength"):
        mm = _positive(_attr(attrs, key))
        if mm and 1.0 < mm < 2000.0:
            return mm
    return None


def lens_prior(
    attrs: dict[str, Any], plate_wh: tuple[int, int], user_haperture_mm: float | None = None
) -> tuple[LensPrior | None, str]:
    """(prior, why) from a plate frame's header; (None, why) without one."""
    focal = lens_focal_from_attrs(attrs)
    if focal is None:
        return None, "no lens focal length in the plate metadata"
    width, source = sensor_width_mm(attrs, plate_wh, user_haperture_mm)
    if width is None:
        return None, f"lens {focal:g} mm in the metadata, but {source}"
    return LensPrior(focal_mm=focal, sensor_width_mm=width, source=source), ""


def focal_range_mm(focal_mm: float, tolerance: float) -> tuple[float, float]:
    """The clamp around the lens focal: (focal / (1 + tol), focal * (1 + tol))."""
    t = max(0.0, float(tolerance))
    return focal_mm / (1.0 + t), focal_mm * (1.0 + t)
