# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""A small z-buffer renderer for one mesh, numpy only.

The head track draws its passes with this instead of OpenGL, so the pass
needs no graphics driver and takes nothing from the card. Pixels are sampled
at their centre; the image's corner is (0, 0) and pixel (0, 0) covers 0..1,
the convention of GNM, COLMAP and Nuke.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEAR = 0.05  # metres: anything closer is behind the lens for a head
_MAX_SAMPLES = 4_000_000  # per batch: bounds the memory of one batch


@dataclass
class Hits:
    """Every pixel the mesh covers, nearest surface first."""

    pixel: np.ndarray  # (N,) flat index into (h, w)
    tri: np.ndarray  # (N,) triangle
    bary: np.ndarray  # (N, 3) perspective-correct weights of its corners
    depth: np.ndarray  # (N,) distance along the optical axis


def rasterise(uv: np.ndarray, z: np.ndarray, tris: np.ndarray, h: int, w: int) -> Hits:
    """`uv`: (V, 2) pixels; `z`: (V,) depth, positive in front; `tris`: (T, 3)."""
    p = np.asarray(uv, np.float64)[tris]  # (T, 3, 2)
    d = np.asarray(z, np.float64)[tris]
    front = (d > NEAR).all(1)
    lo = np.ceil(np.where(front[:, None], p.min(1), 0.0) - 0.5)
    hi = np.floor(np.where(front[:, None], p.max(1), -1.0) - 0.5)
    x0, y0 = np.maximum(lo[:, 0], 0).astype(np.int64), np.maximum(lo[:, 1], 0).astype(np.int64)
    x1, y1 = np.minimum(hi[:, 0], w - 1), np.minimum(hi[:, 1], h - 1)
    bw = np.maximum(x1.astype(np.int64) - x0 + 1, 0)
    bh = np.maximum(y1.astype(np.int64) - y0 + 1, 0)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    count = bw * bh * (front & (np.abs(area) > 1e-12))
    todo = np.flatnonzero(count)

    pix, tri, bar, dep = [], [], [], []
    ends = np.cumsum(count[todo])
    start = 0
    while start < len(todo):
        base = ends[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(ends, base + _MAX_SAMPLES, "right")))
        t = todo[start:stop]
        start = stop
        n = count[t]
        ti = np.repeat(t, n)
        k = np.arange(len(ti)) - np.repeat(np.cumsum(n) - n, n)  # sample number in its box
        x = x0[ti] + k % bw[ti]
        y = y0[ti] + k // bw[ti]
        dx, dy = x + 0.5 - p[ti, 0, 0], y + 0.5 - p[ti, 0, 1]
        b1 = (dx * e2[ti, 1] - dy * e2[ti, 0]) / area[ti]
        b2 = (dy * e1[ti, 0] - dx * e1[ti, 1]) / area[ti]
        b0 = 1.0 - b1 - b2
        inside = (b0 >= -1e-9) & (b1 >= -1e-9) & (b2 >= -1e-9)
        ti = ti[inside]
        b = np.stack([b0[inside], b1[inside], b2[inside]], 1) / d[ti]
        inv = b.sum(1)
        pix.append(y[inside] * w + x[inside])
        tri.append(ti)
        bar.append(b / inv[:, None])
        dep.append(1.0 / inv)
    if not pix:
        return Hits(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0))
    pixel, tris_, bary, depth = (np.concatenate(a) for a in (pix, tri, bar, dep))
    order = np.lexsort((depth, pixel))
    first = np.ones(len(order), bool)
    first[1:] = pixel[order][1:] != pixel[order][:-1]
    keep = order[first]
    return Hits(pixel[keep], tris_[keep], bary[keep], depth[keep])


def coverage(
    uv: np.ndarray, z: np.ndarray, tris: np.ndarray, hits: Hits, h: int, w: int, ss: int = 4
) -> np.ndarray:
    """Antialiased (h, w) matte: the share of `ss` x `ss` samples covered.
    Only the outline is supersampled; inside it is 1."""
    import cv2

    solid = np.zeros(h * w, np.uint8)
    solid[hits.pixel] = 1
    solid = solid.reshape(h, w)
    k = np.ones((5, 5), np.uint8)
    # Outside the image counts as "same as the edge": a head cut by the frame
    # keeps a full matte there.
    grown, core = cv2.dilate(solid, k), cv2.erode(solid, k, borderValue=[1.0])
    band = (grown > 0) & (core == 0)
    # A mesh thinner than a pixel leaves no centre hit at all: its own box.
    out = solid.astype(np.float32)
    if not band.any():
        return out
    p = np.asarray(uv, np.float64)[tris]
    d = np.asarray(z)[tris]
    sums = np.zeros((h + 1, w + 1), np.int64)
    sums[1:, 1:] = np.cumsum(np.cumsum(band, 0), 1)
    ok = (d > NEAR).all(1)
    p = np.where(ok[:, None, None], p, 0.0)
    x0 = np.clip(np.floor(p[..., 0].min(1)), 0, w).astype(np.int64)
    x1 = np.clip(np.ceil(p[..., 0].max(1)), 0, w).astype(np.int64)
    y0 = np.clip(np.floor(p[..., 1].min(1)), 0, h).astype(np.int64)
    y1 = np.clip(np.ceil(p[..., 1].max(1)), 0, h).astype(np.int64)
    touches = ok & (sums[y1, x1] - sums[y0, x1] - sums[y1, x0] + sums[y0, x0] > 0)
    ys, xs = np.nonzero(band)
    oy, ox = int(ys.min()), int(xs.min())
    bh, bw = int(ys.max()) - oy + 1, int(xs.max()) - ox + 1
    fine = rasterise(
        (np.asarray(uv, np.float64) - (ox, oy)) * ss, z, tris[touches], bh * ss, bw * ss
    )
    hit = np.zeros(bh * ss * bw * ss, np.float32)
    hit[fine.pixel] = 1.0
    share = hit.reshape(bh, ss, bw, ss).mean((1, 3))
    b = band[oy : oy + bh, ox : ox + bw]
    out[oy : oy + bh, ox : ox + bw][b] = share[b]
    return out


def vertex_normals(v: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Unit area-weighted normals, (V, 3)."""
    n = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    out = np.zeros((len(v), 3), np.float64)
    for c in range(3):
        for a in range(3):
            out[:, a] += np.bincount(tris[:, c], n[:, a], len(v))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


__all__ = ["Hits", "coverage", "rasterise", "vertex_normals"]
