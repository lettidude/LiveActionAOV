"""Depth Anything 3 (ByteDance) - the metric depth model, vendored for the `da3_metric` pass.

Source: https://github.com/ByteDance-Seed/Depth-Anything-3 @ 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
License: Apache-2.0 (see LICENSE); `dinov2` is Meta's DINOv2, Apache-2.0.

Only the inference path of DA3METRIC-LARGE is kept: `dpt.py`, `head_utils.py` and
`dinov2/`, with the imports rewritten and the parts for several views at once
(reference view, camera tokens) taken out. `metric.py` is ours: it builds the
network of the released config without omegaconf / addict. Vendored instead of
installed because the upstream package pulls a web app, a 3D viewer and more.
"""
