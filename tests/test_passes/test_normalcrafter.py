"""NormalCrafterPass — VIDEO_CLIP contract tests with a bypassed model.

Verifies the unit-length + axis-convert + upscale paths without touching
diffusers or the vendored NormalCrafter pipeline. The fake model returns
synthetic camera-space normals of a known shape/direction so we can
reason about the output.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
# normalcrafter.py imports cv2 at module level for the upscale step;
# `cv2` rides in via the `[video_depth_anything]` extra (and any other
# extra that pulls opencv-python). On a slim install (just the dev
# extras) it's missing, so skip the whole file rather than crashing
# with `ModuleNotFoundError: cv2` during test collection.
pytest.importorskip("cv2")

from live_action_aov.io.channels import CH_N_X, CH_N_Y, CH_N_Z  # noqa: E402
from live_action_aov.passes.normals.normalcrafter import NormalCrafterPass  # noqa: E402


class _FakeNormalCrafter(NormalCrafterPass):
    """Returns a deterministic (N, H, W, 3) normals array.

    Every frame returns +X unit normals in OpenCV camera space — trivially
    unit-length, and makes the axis-convention test easy (OpenCV +X maps
    to OpenGL +X, both unchanged; OpenCV +Y/+Z flip).
    """

    def _load_model(self) -> None:  # type: ignore[override]
        # Skip the real diffusers loader entirely.
        self._pipeline = object()
        self._device = torch.device("cpu")
        self._dtype = torch.float32

    def _infer_clip(self, frames_pil):  # type: ignore[override]
        # frames_pil is a list of PIL.Image. Use the first to learn the
        # inference-time spatial shape, then emit +X everywhere.
        w, h = frames_pil[0].size
        n = len(frames_pil)
        normals = np.zeros((n, h, w, 3), dtype=np.float32)
        normals[..., 0] = 1.0  # +X everywhere
        return normals


class _FakeReader:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._first = 1

    def read_frame(self, idx: int) -> tuple[np.ndarray, dict]:
        return self._frames[idx - self._first], {}


def _flat_frames(n: int, h: int = 16, w: int = 24) -> list[np.ndarray]:
    return [np.full((h, w, 3), 0.5, dtype=np.float32) for _ in range(n)]


def test_license_allows_paid_work_with_conditions() -> None:
    lic = NormalCrafterPass.declared_license()
    assert lic.commercial_use is True and lic.level == "conditions"
    assert lic.spdx == "MIT+Apache-2.0+SVD-Community"
    assert "Stable Video Diffusion" in lic.notes


def test_overlap_geq_window_rejected() -> None:
    with pytest.raises(ValueError, match="overlap"):
        NormalCrafterPass({"window": 14, "overlap": 14})


def test_run_shot_produces_unit_length_normals_per_frame() -> None:
    """Spec §10.3 + trap 2: every pixel in the returned clip must have
    |N| = 1, even after axis conversion and upscale."""
    frames = _flat_frames(n=30)
    pass_ = _FakeNormalCrafter({"max_res": 1024})
    out = pass_.run_shot(_FakeReader(frames), frame_range=(1, 30))

    assert sorted(out) == list(range(1, 31))
    for f in out:
        nx = out[f][CH_N_X]
        ny = out[f][CH_N_Y]
        nz = out[f][CH_N_Z]
        assert nx.shape == ny.shape == nz.shape == (16, 24)
        assert nx.dtype == np.float32
        mag = np.sqrt(nx**2 + ny**2 + nz**2)
        assert np.allclose(mag, 1.0, atol=1e-4)


def test_default_passthrough_does_not_flip_normals() -> None:
    """The real NormalCrafter output is already OpenGL-space (first
    CAT_070_0030 run revealed this), so the pass default is
    input_axes=output_axes=opengl → identity. A fake emitting +X in that
    frame should come out as +X unchanged."""
    frames = _flat_frames(n=8)
    pass_ = _FakeNormalCrafter({"max_res": 1024})
    out = pass_.run_shot(_FakeReader(frames), frame_range=(1, 8))
    for f in out:
        assert np.allclose(out[f][CH_N_X], 1.0, atol=1e-4)
        assert np.allclose(out[f][CH_N_Y], 0.0, atol=1e-4)
        assert np.allclose(out[f][CH_N_Z], 0.0, atol=1e-4)


def test_axis_conversion_flips_y_and_z_when_explicitly_requested() -> None:
    """Users who want OpenCV-output normals (legacy DSINE-compatible) can
    opt in with `output_axes="opencv"`. The conversion helper flips Y and
    Z; verify by feeding a fake +Z OpenGL normal and asking for OpenCV."""

    class _FakeZ(_FakeNormalCrafter):
        def _infer_clip(self, frames_pil):  # type: ignore[override]
            w, h = frames_pil[0].size
            n = len(frames_pil)
            normals = np.zeros((n, h, w, 3), dtype=np.float32)
            normals[..., 2] = 1.0  # +Z
            return normals

    frames = _flat_frames(n=5)
    # Default input_axes=opengl; explicit output=opencv → flip Y and Z.
    pass_ = _FakeZ({"output_axes": "opencv", "max_res": 1024})
    out = pass_.run_shot(_FakeReader(frames), frame_range=(1, 5))
    for f in out:
        assert np.allclose(out[f][CH_N_Z], -1.0, atol=1e-4)

    # Default axes → identity → +Z stays +Z.
    pass2 = _FakeZ({"max_res": 1024})
    out2 = pass2.run_shot(_FakeReader(frames), frame_range=(1, 5))
    for f in out2:
        assert np.allclose(out2[f][CH_N_Z], 1.0, atol=1e-4)


def test_smoothable_channels_is_empty_for_video_clip() -> None:
    assert NormalCrafterPass.smoothable_channels == []


@pytest.mark.parametrize(
    ("frames", "windows"), [(1, 1), (5, 1), (13, 1), (14, 1), (15, 2), (48, 5)]
)
def test_every_clip_length_gets_its_windows(frames: int, windows: int) -> None:
    """The vendored pipeline's own windowing, with fake networks: a clip shorter
    than the window is one window, a longer one is covered to its last frame."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from types import SimpleNamespace as Ns

    from PIL import Image

    from live_action_aov.vendored.normalcrafter.normal_crafter_ppl import NormalCrafterPipeline

    seen: list[int] = []

    class _Networks(NormalCrafterPipeline):
        _execution_device = torch.device("cpu")
        unet = Ns(config=Ns(in_channels=8))
        vae = Ns(dtype=torch.float32, config=Ns(force_upcast=False))
        video_processor = Ns(postprocess_video=lambda video, output_type: video)

        def __init__(self) -> None: ...

        def check_inputs(self, *_a: object, **_k: object) -> None: ...

        def maybe_free_model_hooks(self) -> None: ...

        def _get_add_time_ids(self, *_a: object, **_k: object) -> object:
            return torch.zeros(1, 3)

        def _encode_image(self, images: list, *_a: object, **_k: object) -> object:
            return torch.zeros(len(images), 1, 4)

        def ecnode_video_vae(self, images: list, chunk_size: int) -> object:
            return torch.zeros(len(images), 4, 2, 2)

        def generate(self, *a: object, **_k: object) -> object:
            embeddings = a[7]
            seen.append(len(embeddings))  # type: ignore[arg-type]
            return torch.zeros(1, len(embeddings), 4, 2, 2)  # type: ignore[arg-type]

        def decode_latents(self, latents: object, *_a: object) -> object:
            return np.zeros((1, latents.shape[1], 64, 64, 3), np.float32)  # type: ignore[attr-defined]

    pass_ = NormalCrafterPass()
    pass_._pipeline, pass_._device = _Networks(), "cpu"
    out = pass_._infer_clip([Image.new("RGB", (64, 64))] * frames)
    assert out.shape[0] == frames
    assert len(seen) == windows and set(seen) == {min(frames, 14)}
