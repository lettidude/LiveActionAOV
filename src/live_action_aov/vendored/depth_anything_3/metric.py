# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)
"""DA3METRIC-LARGE: the network of the released `config.json`, and its loader."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .dinov2.vision_transformer import vit_large
from .dpt import DPT

PATCH = 14
#: The sky head's output below this is NOT sky (upstream's threshold).
SKY_THRESHOLD = 0.3
#: metres = focal length in pixels (of the image the network sees) x output / this.
FOCAL_DIVISOR = 300.0


class _Backbone(nn.Module):
    out_layers = (4, 11, 17, 23)

    def __init__(self) -> None:
        super().__init__()
        self.pretrained = vit_large(
            img_size=518, patch_size=PATCH, ffn_layer="mlp", cat_token=False
        )

    def forward(self, x: torch.Tensor):
        return self.pretrained.get_intermediate_layers(x, self.out_layers)[0]


class DA3Metric(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _Backbone()
        self.head = DPT(dim_in=1024, output_dim=1, features=256, out_channels=(256, 512, 1024, 1024))

    @classmethod
    def from_pretrained(cls, path: str | Path) -> DA3Metric:
        from safetensors.torch import load_file

        net = cls()
        sd = {k.removeprefix("model."): v for k, v in load_file(str(path)).items()}
        net.load_state_dict(sd, strict=True)
        return net.eval()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ImageNet-normalised (B, 3, H, W), sides multiples of 14 -> the raw
        depth and the sky score, (B, H, W) each. Sky pixels carry the depth of
        the far end of the picture, so an edge against the sky stays clean when
        the map is resized."""
        h, w = x.shape[-2:]
        feats = self.backbone(x[:, None])
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = self.head(feats, h, w, patch_start_idx=0)
        depth, sky = out["depth"][:, 0].float(), out["sky"][:, 0].float()
        for d, s in zip(depth, sky, strict=True):
            ground = s < SKY_THRESHOLD
            if ground.sum() > 10 and (~ground).sum() > 10:
                d[~ground] = torch.quantile(d[ground], 0.99)
        return depth, sky
