# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""PNG / JPG / TIFF sequences via OpenImageIO, next to the EXR reader.

Same frame-pattern rules as `OIIOExrReader` (`shot.####.png`, `%04d`).
8-bit and 16-bit files are read as float 0..1 (OpenImageIO normalises the
integer codes); the pixels are NOT colour converted here, the display
transform does that from the shot's colourspace like for any plate.

The passes see RGB: alpha is dropped from what they read (like EXR plates),
greyscale is repeated to three channels. The file keeps its alpha; the
viewer and inspect tools read the full channel set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from live_action_aov.io.readers.base import ImageSequenceReader
from live_action_aov.io.readers.oiio_exr import OIIOExrReader


class OIIOImageSequenceReader(OIIOExrReader):
    extensions = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

    def read_frame(self, frame: int) -> tuple[np.ndarray, dict[str, Any]]:
        pixels, attrs = super().read_frame(frame)
        if pixels.ndim == 3 and pixels.shape[-1] < 3:
            # Grey (1) or grey + alpha (2): the grey channel to R, G and B.
            pixels = np.repeat(pixels[..., :1], 3, axis=-1)
        return pixels, attrs

    def pixel_aspect(self) -> float:
        par = super().pixel_aspect()
        return par if par > 0 else 1.0


def reader_for(folder: Path, sequence_pattern: str) -> ImageSequenceReader:
    """The reader for a plate pattern: EXR plates keep `OIIOExrReader`
    exactly as before; PNG / JPG / TIFF go through `OIIOImageSequenceReader`."""
    suffix = Path(sequence_pattern).suffix.lower()
    if suffix in OIIOImageSequenceReader.extensions:
        return OIIOImageSequenceReader(folder, sequence_pattern)
    return OIIOExrReader(folder, sequence_pattern)


__all__ = ["OIIOImageSequenceReader", "reader_for"]
