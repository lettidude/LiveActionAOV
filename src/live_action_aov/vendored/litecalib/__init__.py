"""LiteCalib - the lens (field of view) from one image, vendored for the `da3_metric` pass.

Source: https://github.com/kocurvik/litecalib, PyPI 0.2.1
License: Apache-2.0 (see LICENSE and NOTICE); the vision transformer is Meta's DINOv2,
through AnyCalib, Apache-2.0.

`vision_transformer.py` and `dinov2_layers/` are verbatim. `network.py` keeps the
released field model of LiteCalib's `model.py`; `pinhole.py` is the fit of its
calibrator for the one case used here (a pinhole, square pixels, centred), in numpy:
upstream compiles it with Numba for every camera model.
"""
