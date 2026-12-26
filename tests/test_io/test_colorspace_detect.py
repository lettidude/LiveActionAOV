"""Tests for colorspace auto-detection + provenance.

The GUI surfaces the `reason` field verbatim to the user, so these
tests pin each branch of the detection ladder to a specific reason
string prefix. If those strings change the UI copy changes with them,
which is fine — but it should be a deliberate change, not a silent one.
"""

from __future__ import annotations

import numpy as np
import pytest

from live_action_aov.io.colorspace_detect import (
    SUPPORTED_COLORSPACES,
    detect_colorspace,
)


def test_explicit_header_wins_over_everything():
    attrs = {
        "colorspace": "lin_rec709",
        "chromaticities": [0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767],
    }
    d = detect_colorspace(attrs)
    assert d.detected == "lin_rec709"
    assert d.confident is True
    assert "header" in d.reason
    assert "colorspace" in d.reason  # the attribute name is in the reason


def test_oiio_header_variant_detected():
    # OIIO writes `oiio:ColorSpace` — the exact case the ACTIONVFX pack
    # uses, and the one the user needs to see called out in the UI.
    attrs = {"oiio:ColorSpace": "lin_rec709"}
    d = detect_colorspace(attrs)
    assert d.detected == "lin_rec709"
    assert "oiio:ColorSpace" in d.reason


def test_srgb_variants_normalize():
    for spelling in ("srgb", "sRGB", "srgb_texture", "sRGB_encoded"):
        attrs = {"colorspace": spelling}
        d = detect_colorspace(attrs)
        assert d.detected == "srgb_display", f"spelling {spelling!r} did not normalize"


def test_linear_rec709_spellings_normalize():
    for spelling in ("linear_rec709", "lin_rec709", "Rec709 Linear", "Linear Rec.709"):
        attrs = {"colorspace": spelling}
        d = detect_colorspace(attrs)
        assert d.detected == "lin_rec709", f"spelling {spelling!r} did not normalize"


def test_acescg_chromaticities_infer_when_no_explicit_tag():
    # ACES AP1 primaries, no explicit colorspace name.
    attrs = {
        "chromaticities": [0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767],
    }
    d = detect_colorspace(attrs)
    assert d.detected == "acescg"
    assert d.confident is True
    assert "ACES AP1" in d.reason


def test_rec709_chromaticities_infer_when_no_explicit_tag():
    attrs = {
        "chromaticities": [0.640, 0.330, 0.300, 0.600, 0.150, 0.060, 0.3127, 0.3290],
    }
    d = detect_colorspace(attrs)
    assert d.detected == "lin_rec709"
    assert "Rec.709" in d.reason


def test_fallback_when_no_header_no_pixels():
    # Zero signal — default to lin_rec709 with `confident=False` so the
    # UI can flag it as "tool is guessing".
    d = detect_colorspace({})
    assert d.detected == "lin_rec709"
    assert d.confident is False
    assert "defaulting" in d.reason


def test_pixel_range_flags_display_referred_on_lying_tag():
    # Synthesize display-referred-looking pixels: all in [0, 0.8], no
    # super-whites, median ~0.4. With no header tag, the pixel heuristic
    # should flip to srgb_display and mark itself as not-confident so
    # the UI warns the user.
    rng = np.random.default_rng(0)
    pixels = rng.uniform(0.05, 0.75, size=(64, 64, 3)).astype(np.float32)
    d = detect_colorspace({}, sample_pixels=pixels)
    assert d.detected == "srgb_display"
    assert d.confident is False
    assert "pixel range" in d.reason


def test_pixel_range_flags_scene_linear_on_super_whites():
    # Scene-linear with super-whites (exposure headroom). The p99 will
    # be > 1.2 so the heuristic flips to lin_rec709.
    rng = np.random.default_rng(0)
    pixels = rng.uniform(0.0, 1.5, size=(64, 64, 3)).astype(np.float32)
    d = detect_colorspace({}, sample_pixels=pixels)
    assert d.detected == "lin_rec709"
    assert d.confident is False
    assert "scene-linear" in d.reason


def test_explicit_tag_beats_pixel_heuristic():
    # Even if the pixels look display-referred, an explicit tag should
    # win — we report what the file SAYS, not what the pixels look like.
    # The user visually compares and overrides if needed; that's the
    # whole point of the provenance UI.
    rng = np.random.default_rng(0)
    pixels = rng.uniform(0.05, 0.75, size=(32, 32, 3)).astype(np.float32)
    attrs = {"colorspace": "lin_rec709"}
    d = detect_colorspace(attrs, sample_pixels=pixels)
    assert d.detected == "lin_rec709"
    assert d.confident is True
    assert "header" in d.reason


def test_unknown_colorspace_name_passes_through_verbatim():
    # An exotic / studio-specific tag we don't recognise: don't drop it
    # and don't silently remap — surface it verbatim so the user can
    # see what the plate is claiming and decide.
    attrs = {"colorspace": "my_studio_internal_space"}
    d = detect_colorspace(attrs)
    assert d.detected == "my_studio_internal_space"
    assert "my_studio_internal_space" in d.reason


def test_supported_list_includes_auto_sentinel():
    # The UI dropdown includes an `auto` entry meaning "use whatever the
    # detector picked". Confirm the sentinel is in the list.
    assert SUPPORTED_COLORSPACES[0] == "auto"
    assert "lin_rec709" in SUPPORTED_COLORSPACES
    assert "srgb_display" in SUPPORTED_COLORSPACES
    assert "acescg" in SUPPORTED_COLORSPACES


def test_supported_list_includes_log_colorspaces():
    # LogC3/LogC4/SLog3 are the capture spaces the tool needs to accept
    # in the UI dropdown — without them the user has no way to tell the
    # preview "these pixels are log".
    for name in ("arri_logc3", "arri_logc4", "sony_slog3"):
        assert name in SUPPORTED_COLORSPACES


# ---------------------------------------------------------------------------
# Camera-metadata detection — the lying-tag fix
# ---------------------------------------------------------------------------


def test_arri_logc4_detected_from_arri_raw_gamma_value():
    # Alexa 35 plates direct-converted via ARRI Reference Tool carry a
    # grab-bag of metadata under the `Arri Raw.*` namespace. The
    # authoritative one for capture-space is `Gamma Value`.
    attrs = {
        "oiio:ColorSpace": "lin_rec709",  # lying header, a la ACTIONVFX / ART exports
        "Arri Raw.Gamma Value:": "AWG4 D65 LOGC4",
    }
    d = detect_colorspace(attrs)
    assert d.detected == "arri_logc4"
    assert d.confident is True
    assert "camera metadata" in d.reason
    assert "Gamma Value" in d.reason


def test_arri_logc4_detected_from_unicolor_gamma():
    # uniColor.gamma = "Arri LogC4" is what the ARRI Reference Tool v4+
    # writes under the "uniColor" attr family.
    attrs = {
        "oiio:ColorSpace": "lin_rec709",
        "uniColor.gamma:": "Arri LogC4",
    }
    d = detect_colorspace(attrs)
    assert d.detected == "arri_logc4"
    assert "camera metadata" in d.reason


def test_arri_logc4_detected_from_tech_details():
    # Some pipelines write a single consolidated `tech_details_color_space`
    # attr with "LogC4 AWG4" — the CAT plate from the project's test
    # fixtures does this.
    attrs = {
        "oiio:ColorSpace": "lin_rec709",
        "tech_details_color_space": "LogC4 AWG4",
    }
    d = detect_colorspace(attrs)
    assert d.detected == "arri_logc4"


def test_arri_logc3_detected_over_logc4_when_only_logc3_marker_present():
    # Make sure "logc3" wins when that's what the metadata says. Order
    # of checks in `_CAMERA_METADATA_MARKERS` has LogC4 first (so a
    # "LogC4 AWG4" string doesn't match a generic "logc" rule), but a
    # plain "LOGC3" string still needs to be routed to LogC3.
    attrs = {"Arri Raw.Gamma Value:": "AWG3 D65 LOGC3"}
    d = detect_colorspace(attrs)
    assert d.detected == "arri_logc3"


def test_sony_slog3_detected_from_camera_color_space():
    # Sony Venice / FX-series X-OCN exports typically write
    # `CameraColorSpace` or similar with "S-Log3 S-Gamut3.Cine".
    attrs = {
        "oiio:ColorSpace": "lin_rec709",
        "CameraColorSpace": "S-Log3 S-Gamut3.Cine",
    }
    d = detect_colorspace(attrs)
    assert d.detected == "sony_slog3_cine"


def test_camera_metadata_wins_over_lying_oiio_header():
    # Core promise of the new detection ladder: when the header says
    # lin_rec709 but the camera metadata says log, the camera wins.
    # Without this, AgX tonemapping was being applied to log pixels
    # and the preview was visually wrong for every ARRI/Sony plate
    # that went through the ART default export path.
    attrs = {
        "oiio:ColorSpace": "lin_rec709",
        "uniColor.gamma:": "Arri LogC4",
        "cameraMake": "ARRI",
    }
    d = detect_colorspace(attrs)
    assert d.detected == "arri_logc4", (
        "Camera metadata should win over a lying oiio:ColorSpace header."
    )


def test_clean_oiio_header_still_works_without_camera_metadata():
    # Make sure we didn't regress the common case: a Nuke / Resolve
    # export with no camera metadata and a correct `oiio:ColorSpace`
    # header still goes through the header path.
    attrs = {"oiio:ColorSpace": "lin_rec709"}
    d = detect_colorspace(attrs)
    assert d.detected == "lin_rec709"
    assert "header" in d.reason


def test_acescg_chromaticities_beat_oiio_default_stamp():
    """OIIO stamps lin_rec709 on every EXR; an ACEScg plate that carries AP1
    chromaticities must still come out ACEScg (field report 2026-10-28)."""
    attrs = {
        "oiio:ColorSpace": "lin_rec709",
        "chromaticities": [0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767],
    }
    d = detect_colorspace(attrs)
    assert d.detected == "acescg" and d.confident is True


def test_aces_container_and_ap0_are_aces2065():
    assert detect_colorspace({"acesImageContainerFlag": 1}).detected == "aces2065_1"
    ap0 = [0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.0770, 0.32168, 0.33767]
    assert detect_colorspace({"chromaticities": ap0}).detected == "aces2065_1"


def test_oiio_default_stamp_is_not_confident():
    d = detect_colorspace({"oiio:ColorSpace": "lin_rec709"})
    assert d.confident is False
    assert detect_colorspace({"oiio:ColorSpace": "ACEScg"}).confident is True


# --- The plate's own name -------------------------------------------------

STAMP = {"oiio:ColorSpace": "lin_rec709"}  # OpenImageIO's default: says nothing


@pytest.mark.parametrize(
    ("name", "space"),
    [
        ("shot_ACEScg.####.exr", "acescg"),
        ("plateACEScg.####.exr", "acescg"),
        ("shot_lin_ap1.####.exr", "acescg"),
        ("shot_ACES_AP1.####.exr", "acescg"),  # the longer word settles "ACES"
        ("shot-ACES2065-1.####.exr", "aces2065_1"),
        ("shot_AP0.####.exr", "aces2065_1"),
        ("shot_LogC4.####.exr", "arri_logc4"),
        ("shot_LogC3_EI800.####.exr", "arri_logc3"),
        ("shot_LogC_4K.####.exr", "arri_logc3"),  # 4K is a size
        ("shot_S-Log3_S-Gamut3.Cine.####.exr", "sony_slog3_cine"),
        ("shot_venice_slog3.####.exr", "sony_slog3_venice"),
    ],
)
def test_the_name_is_a_guess_when_the_header_says_nothing(name: str, space: str) -> None:
    for attrs in (STAMP, {}):
        d = detect_colorspace(attrs, names=(name, "plates"))
        assert d.detected == space and not d.confident and not d.choices
        assert d.short_label() == f"auto: {space}? (from the name)"
    assert detect_colorspace(STAMP, names=("shot.####.exr", name)).detected == space  # folder


@pytest.mark.parametrize(
    "name",
    ["shot_REC709.####.exr", "shot_sRGB.####.exr", "snap10.####.exr", "places.####.exr", ""],
)
def test_names_that_must_not_change_an_exr(name: str) -> None:
    assert detect_colorspace(STAMP, names=(name,)) == detect_colorspace(STAMP)


def test_bare_aces_asks_the_artist() -> None:
    d = detect_colorspace(STAMP, names=("shot_ACES.####.exr", "shot"))
    assert d.choices == ("acescg", "aces2065_1") and d.detected == "lin_rec709"
    assert "please choose" in d.short_label()
    # Two different answers in one name are no answer either.
    assert detect_colorspace(STAMP, names=("logc4_to_acescg.####.exr",)).choices


def test_real_tags_and_camera_metadata_beat_the_name() -> None:
    names = ("shot_ACEScg.####.exr", "shot_ACEScg")
    for attrs, space in (
        ({"camera_gamma": "LogC4", **STAMP}, "arri_logc4"),
        ({"oiio:ColorSpace": "srgb"}, "srgb_display"),
        ({"acesImageContainerFlag": 1}, "aces2065_1"),
    ):
        d = detect_colorspace(attrs, names=names)
        assert d.detected == space and d.confident
        assert "?" not in d.short_label()


def test_a_log_name_on_a_picture_too_bright_for_log_asks() -> None:
    names = ("shot_LogC4.####.exr",)
    dim = np.full((32, 32, 3), 0.4, dtype=np.float32)
    assert detect_colorspace(STAMP, dim, names=names).detected == "arri_logc4"
    d = detect_colorspace(STAMP, dim * 10, names=names)
    assert d.choices == ("arri_logc4", "lin_rec709") and d.detected == "lin_rec709"


def test_the_name_is_not_read_for_stills() -> None:
    d = detect_colorspace(
        {"oiio:ColorSpace": "sRGB"}, image_format="png", names=("shot_ACEScg.####.png",)
    )
    assert d.detected == "srgb_display"
