"""The released LiteCalib network (from litecalib/model.py, the `field` profile only)."""

import json
import math
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .vision_transformer import vit_large

PATCH_SIZE = 14
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sinusoidal(v: Tensor, num_freqs: int = 16) -> Tensor:
    """Sinusoidal encoding of a scalar: sin/cos of ``2^i pi v``. (..., 2F)"""
    freqs = 2 ** torch.arange(num_freqs, device=v.device, dtype=v.dtype) * math.pi
    x = v.unsqueeze(-1) * freqs
    return torch.cat((x.sin(), x.cos()), dim=-1)


def field_values(points: Tensor) -> Tensor:
    """(..., K^2, 2) ``(phi_x, phi_y)`` per grid point -> (..., 2 K^2) field values."""
    return torch.cat((points[..., 0], points[..., 1]), dim=-1)


def _sdpa_attention_forward(self, x: Tensor, attn_bias=None) -> Tensor:
    """DINOv2's `Attention.forward` through `scaled_dot_product_attention` (same result, less memory)."""
    assert attn_bias is None, "attention bias (nested tensors) is not used here"
    b, n, c = x.shape
    qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    x = x.transpose(1, 2).reshape(b, n, c)
    return self.proj_drop(self.proj(x))


class Backbone(nn.Module):
    """DINOv2 ViT-L/14 returning the last layer's patch tokens and class token (inputs in [0, 1])."""

    def __init__(self):
        super().__init__()
        self.model = vit_large(
            img_size=518,
            patch_size=PATCH_SIZE,
            init_values=1.0,
            ffn_layer="mlp",
            block_chunks=0,
            num_register_tokens=0,
            interpolate_antialias=False,
            interpolate_offset=0.1,
        )
        self.embed_dim = 1024
        for block in self.model.blocks:
            block.attn.forward = types.MethodType(_sdpa_attention_forward, block.attn)
        self.register_buffer("image_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """(B, 3, H, W) in [0, 1] -> (B, N, D) patch tokens and (B, D) class token."""
        x = (x - self.image_mean) / self.image_std
        x = self.model.prepare_tokens_with_masks(x)
        for blk in self.model.blocks:
            x = blk(x)
        x = self.model.norm(x)
        return x[:, 1:], x[:, 0]


class DecoderLayer(nn.Module):
    """Pre-norm self-attention over the queries, cross-attention to the tokens, MLP."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: int = 4):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_q2 = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim)
        )

    def forward(self, q: Tensor, memory: Tensor) -> Tensor:
        h = self.norm_q(q)
        q = q + self.self_attn(h, h, h, need_weights=False)[0]
        kv = self.norm_kv(memory)
        q = q + self.cross_attn(self.norm_q2(q), kv, kv, need_weights=False)[0]
        return q + self.mlp(self.norm_mlp(q))


class LiteCalibNet(nn.Module):
    """Backbone + position-aware tokens + query decoder: the FoV field at a ``k x k`` grid."""

    num_freqs = 16

    def __init__(self, k: int, layers: int = 2, num_heads: int = 8):
        super().__init__()
        self.backbone = Backbone()
        dim = self.backbone.embed_dim
        n = k * k
        self.k = k
        self.layers = nn.ModuleList(DecoderLayer(dim, num_heads) for _ in range(layers))
        self.norm_out = nn.LayerNorm(dim)
        self.token_radius = nn.Linear(4 * self.num_freqs, dim)
        self.query_radius = nn.Linear(4 * self.num_freqs, dim)
        self.knot_embed = nn.Parameter(torch.zeros(n, dim))
        self.knot_head = nn.Linear(dim, 4)
        self.z_bias = nn.Parameter(torch.zeros(2 * n))
        self.logb_bias = nn.Parameter(torch.zeros(2 * n))
        v = torch.linspace(-1.0, 1.0, k)
        yy, xx = torch.meshgrid(v, v, indexing="ij")
        pos = torch.stack((xx, yy), dim=-1).reshape(n, 2)
        self.register_buffer("knot_pos", pos.contiguous(), persistent=False)

    @classmethod
    def from_pretrained(cls, weights: str | Path, config: str | Path) -> "LiteCalibNet":
        from safetensors.torch import load_file

        cfg = json.loads(Path(config).read_text(encoding="utf-8"))
        want = {"arch": "litecalib", "backbone": "vitl14", "profile": "field", "field_repr": "fov"}
        if any(cfg.get(key) != v for key, v in want.items()) or cfg.get("q_dim") is not None:
            raise ValueError(f"{config}: not the LiteCalib ViT-L field model ({cfg})")
        net = cls(int(cfg["K"]), int(cfg["decoder_layers"]), int(cfg["attn_heads"]))
        state = {k: v for k, v in load_file(str(weights)).items() if not k.startswith("dense.")}
        net.load_state_dict(state, strict=True)
        return net.eval()

    def _patch_xy(self, h: int, w: int, like: Tensor) -> Tensor:
        """Normalized ``(x, y)`` in ``[-1, 1]`` of every patch center, row-major. (N, 2)"""
        p = PATCH_SIZE
        ys = ((torch.arange(h // p, dtype=like.dtype) + 0.5) * p - 0.5 * h) / (0.5 * h)
        xs = ((torch.arange(w // p, dtype=like.dtype) + 0.5) * p - 0.5 * w) / (0.5 * w)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack((xx, yy), dim=-1).reshape(-1, 2).to(like.device)

    def forward(self, image: Tensor) -> Tensor:
        """(B, 3, H, W) images in [0, 1] -> (B, 2 K^2) FoV field values (radians)."""
        tokens, cls = self.backbone(image)
        xy = self._patch_xy(*image.shape[-2:], tokens)
        tokens = tokens + self.token_radius(sinusoidal(xy, self.num_freqs).flatten(-2))
        memory = torch.cat((tokens, cls.unsqueeze(1)), dim=1)
        q = self.knot_embed + self.query_radius(
            sinusoidal(self.knot_pos.to(self.knot_embed.dtype), self.num_freqs).flatten(-2)
        )
        q = q.unsqueeze(0).expand(len(tokens), -1, -1)
        for layer in self.layers:
            q = layer(q, memory)
        knots = self.knot_head(self.norm_out(q))
        return field_values(knots[..., :2]) + self.z_bias
