# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Build `src/live_action_aov/models/models_manifest.json` (maintainer tool).

The manifest lists every model file a pass loads: where it comes from (a
Hugging Face repo pinned to a revision, a torch.hub checkpoint URL, a
torch.hub code repo), its size, its sha256, its licence, and whether it is
in the default (commercial-safe) set.

How the numbers are filled, per file:
  1. from the local cache (HF_HOME / TORCH_HOME), at the revision written in
     MODELS, else the one the cache's `refs/main` points to: size + sha256 computed here (read only);
  2. else from the Hugging Face API metadata (size + the LFS sha256); a
     small non-LFS file the API gives no sha256 for keeps `sha256: null`.
Nothing is downloaded.

Usage:
    uv run python scripts/build_models_manifest.py            # write the file
    uv run python scripts/build_models_manifest.py --check    # exit 1 if stale

Add a model: one entry in MODELS below, then run the script and commit the
JSON. `tests/test_models_manifest.py` fails while a weight-loading pass has
no entry.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "live_action_aov" / "models" / "models_manifest.json"

# --------------------------------------------------------------------------
# Licences (id -> what the artist reads). `commercial`: may the outputs be
# used in paid work. `copyleft`: GPL-style terms on the code/weights.
# `conditions`: what paid work asks for first (same words as
# live_action_aov/licences); `folder`: the licence copy that ships with the app.
# --------------------------------------------------------------------------
LICENCES: dict[str, dict[str, Any]] = {
    "CC-BY-NC-SA-4.0": {
        "name": "Creative Commons BY-NC-SA 4.0 (non-commercial)",
        "url": "https://huggingface.co/microsoft/moge-3-vitl",
        "commercial": False,
        "copyleft": False,
        "note": "Microsoft's licence for the MoGe-3 weights since 11 December 2026. The copy "
        "fetched here was published earlier, with an MIT label. The code is MIT.",
    },
    "Apache-2.0": {
        "name": "Apache License 2.0",
        "url": "https://www.apache.org/licenses/LICENSE-2.0",
        "commercial": True,
        "copyleft": False,
    },
    "MIT": {
        "name": "MIT License",
        "url": "https://opensource.org/license/mit",
        "commercial": True,
        "copyleft": False,
    },
    "BSD-3-Clause": {
        "name": "BSD 3-Clause (torchvision weights)",
        "url": "https://github.com/pytorch/vision/blob/main/LICENSE",
        "commercial": True,
        "copyleft": False,
    },
    "SAM-License-1.0": {
        "name": "SAM License",
        "url": "https://huggingface.co/facebook/sam3/blob/main/LICENSE",
        "commercial": True,
        "copyleft": False,
        "note": "Commercial use allowed; the licence excludes military and some other uses.",
    },
    "GPL-3.0-only": {
        "name": "GNU GPL v3",
        "url": "https://www.gnu.org/licenses/gpl-3.0.html",
        "commercial": True,
        "copyleft": True,
        "note": "The mattes it makes may be delivered in paid work; the code and weights "
        "are GPL-3.0 and are never bundled with LiveActionAOV.",
    },
    "LicenseRef-DSINE-Imperial-NC": {
        "name": "DSINE licence (Imperial College London, non-commercial)",
        "url": "https://github.com/baegwangbin/DSINE/blob/main/LICENSE",
        "commercial": False,
        "copyleft": False,
    },
    "LicenseRef-DepthCrafter-Tencent-NC": {
        "name": "DepthCrafter licence (Tencent)",
        "url": "https://huggingface.co/tencent/DepthCrafter/blob/main/LICENSE",
        "commercial": False,
        "copyleft": False,
        "note": "Tencent allows academic, research and education use only.",
    },
    "LicenseRef-Stability-AI-Community": {
        "name": "Stability AI Community License",
        "url": "https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt/blob/main/LICENSE.md",
        "commercial": True,
        "copyleft": False,
        "note": "NormalCrafter's own page is labelled Apache-2.0. Its base model, Stable Video "
        "Diffusion, follows the Stability AI terms.",
        "conditions": "Paid work: free under US$1M yearly revenue, after free registration with "
        "Stability AI",
        "terms_url": "https://stability.ai/community-license",
        "attribution": "Powered by Stability AI",
        "folder": "stability_ai_community",
    },
    "LicenseRef-MegaFlow-Apache-2.0": {
        "name": "Apache License 2.0 (as labelled by MegaFlow's authors)",
        "url": "https://github.com/cvg/megaflow/blob/main/LICENSE",
        "commercial": True,
        "copyleft": False,
        "conditions": "Labelled Apache-2.0 by its authors. Check with them before paid work",
        "terms_url": "https://github.com/cvg/megaflow",
        "attribution": "MegaFlow by the Computer Vision and Geometry Lab, ETH Zurich",
        "folder": "megaflow",
    },
    # Only used here as a part of DepthCrafter, which is research-only.
    "LicenseRef-SVD-NC": {
        "name": "Stability AI Community License (here only as a part of DepthCrafter)",
        "url": "https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt/blob/main/LICENSE.md",
        "commercial": False,
        "copyleft": False,
    },
    "Apple-ML-Research": {
        "name": "Apple Machine Learning Research Model licence (non-commercial)",
        "url": "https://huggingface.co/apple/DepthPro/blob/main/LICENSE",
        "commercial": False,
        "copyleft": False,
    },
    "NTU-S-Lab-1.0": {
        "name": "NTU S-Lab License 1.0 (non-commercial)",
        "url": "https://github.com/pq-yang/MatAnyone/blob/main/LICENSE",
        "commercial": False,
        "copyleft": False,
    },
    "LicenseRef-LTX-2-Community": {
        "name": "LTX-2.x Community License",
        "url": "https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x",
        "commercial": True,
        "copyleft": False,
        "note": "Free under the revenue limit the licence sets; above it a paid licence.",
    },
}

# --------------------------------------------------------------------------
# Models. `files: None` on an HF source = every file of the cached snapshot.
# --------------------------------------------------------------------------
MODELS: list[dict[str, Any]] = [
    {
        "id": "raft_large",
        "label": "RAFT large (motion)",
        "passes": ["flow"],
        "licence": "BSD-3-Clause",
        "default_set": True,
        "source": {
            "kind": "torch_checkpoint",
            "url": "https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth",
        },
        "files": ["raft_large_C_T_SKHT_V2-ff5fadd5.pth"],
    },
    {
        "id": "megaflow",
        "label": "MegaFlow (large motion)",
        "passes": ["flow_megaflow"],
        "licence": "LicenseRef-MegaFlow-Apache-2.0",
        "default_set": False,
        "source": {"kind": "hf", "repo": "Kristen-Z/MegaFlow"},
        "files": ["megaflow-flow.safetensors"],
    },
    {
        "id": "resnet34_imagenet",
        "label": "ResNet-34 backbone (MegaFlow)",
        "passes": ["flow_megaflow"],
        "licence": "BSD-3-Clause",
        "default_set": False,
        "source": {
            "kind": "torch_checkpoint",
            "url": "https://download.pytorch.org/models/resnet34-b627a593.pth",
        },
        "files": ["resnet34-b627a593.pth"],
    },
    {
        "id": "depth_anything_v2_small",
        "label": "Depth Anything V2 Small",
        "passes": ["depth_anything_v2"],
        "licence": "Apache-2.0",
        "default_set": True,
        "source": {"kind": "hf", "repo": "depth-anything/Depth-Anything-V2-Small-hf"},
        "files": None,
    },
    {
        "id": "video_depth_anything_small",
        "label": "Video Depth Anything Small",
        "passes": ["video_depth_anything", "video_depth_steady"],
        "licence": "Apache-2.0",
        "default_set": True,
        "source": {"kind": "hf", "repo": "depth-anything/Video-Depth-Anything-Small"},
        "files": ["video_depth_anything_vits.pth"],
    },
    {
        "id": "metric_video_depth_anything_small",
        "label": "Video Depth Anything Small, metric",
        "passes": ["video_depth_anything", "video_depth_steady"],
        "licence": "Apache-2.0",
        "default_set": False,
        "note": "Only when the metric source is chosen.",
        "source": {"kind": "hf", "repo": "depth-anything/Metric-Video-Depth-Anything-Small"},
        "files": ["metric_video_depth_anything_vits.pth"],
    },
    {
        "id": "da3metric_large",
        "label": "Depth Anything 3, metric (depth in metres)",
        "passes": ["da3_metric", "video_depth_steady"],
        "licence": "Apache-2.0",
        "default_set": True,
        "source": {
            "kind": "hf",
            "repo": "depth-anything/DA3METRIC-LARGE",
            "revision": "4010e39f3634a45bc60553321fb49fb760bd594e",
        },
        "files": ["model.safetensors"],
    },
    {
        "id": "litecalib_vitl",
        "label": "LiteCalib (the lens, for depth in metres)",
        "passes": ["da3_metric", "video_depth_steady"],
        "licence": "Apache-2.0",
        "default_set": True,
        "source": {
            "kind": "hf",
            "repo": "LiteCalib/litecalib-vitl",
            "revision": "ebb4d3cff19d94bc6cc80a227a12a8f40dcbbede",
        },
        "files": ["config.json", "model.safetensors"],
    },
    {
        "id": "moge3_vitl",
        "label": "MoGe-3 ViT-L (depth, normals, P)",
        "passes": ["moge3"],
        "licence": "CC-BY-NC-SA-4.0",
        "default_set": False,
        # The revision with the file: `main` lost it.
        "source": {
            "kind": "hf",
            "repo": "Ruicheng/moge-3-vitl",
            "revision": "184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be",
        },
        "files": ["model.pt"],
    },
    {
        "id": "sam3",
        "label": "SAM 3 (mattes, Cryptomatte)",
        "passes": ["sam3_matte"],
        "licence": "SAM-License-1.0",
        "default_set": True,
        "source": {"kind": "hf", "repo": "facebook/sam3"},
        "files": None,
    },
    {
        "id": "sam3_1",
        "label": "SAM 3.1 multiplex (mattes, when SAM 3.1 is set up)",
        "passes": ["sam3_matte"],
        "licence": "SAM-License-1.0",
        "default_set": False,
        "note": "Used by the matte pass only after `liveaov setup-sam31`.",
        "source": {"kind": "hf", "repo": "facebook/sam3.1"},
        "files": ["sam3.1_multiplex.pt"],
    },
    {
        "id": "birefnet_portrait",
        "label": "BiRefNet portrait (soft edges)",
        "passes": ["birefnet_refiner", "vitmatte_refiner"],
        "licence": "MIT",
        "default_set": True,
        "source": {"kind": "hf", "repo": "ZhengPeng7/BiRefNet-portrait"},
        "files": None,
    },
    {
        "id": "vitmatte_base",
        "label": "ViTMatte base (trimap soft edges)",
        "passes": ["vitmatte_refiner"],
        "licence": "MIT",
        "default_set": True,
        "source": {"kind": "hf", "repo": "hustvl/vitmatte-base-composition-1k"},
        "files": ["config.json", "preprocessor_config.json", "pytorch_model.bin"],
    },
    {
        "id": "rvm_mobilenetv3",
        "label": "Robust Video Matting (MobileNetV3)",
        "passes": ["rvm_refiner"],
        "licence": "GPL-3.0-only",
        "default_set": False,
        "source": {
            "kind": "torch_checkpoint",
            "url": "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3.pth",
            "hub_repo": "PeterL1n/RobustVideoMatting",
            "hub_ref": "master",
        },
        "files": ["rvm_mobilenetv3.pth"],
    },
    {
        "id": "dsine",
        "label": "DSINE (normals)",
        "passes": ["dsine"],
        "licence": "LicenseRef-DSINE-Imperial-NC",
        "default_set": False,
        "source": {
            "kind": "torch_checkpoint",
            "url": "https://huggingface.co/camenduru/DSINE/resolve/eb7c7991e19351cef4ead99811fc1117595b6bff/dsine.pt",
            "hub_repo": "baegwangbin/DSINE",
            "hub_ref": "main",
        },
        "files": ["dsine.pt"],
    },
    {
        "id": "dsine_efficientnet_b5",
        "label": "EfficientNet-B5 AP backbone (DSINE)",
        "passes": ["dsine"],
        "licence": "LicenseRef-DSINE-Imperial-NC",
        "default_set": False,
        "note": "Backbone weights are Apache-2.0 (timm); listed under DSINE's licence because "
        "only DSINE uses them.",
        "source": {
            "kind": "torch_checkpoint",
            "url": "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/tf_efficientnet_b5_ap-9e82fae8.pth",
        },
        "files": ["tf_efficientnet_b5_ap-9e82fae8.pth"],
    },
    {
        "id": "depthcrafter",
        "label": "DepthCrafter UNet",
        "passes": ["depthcrafter"],
        "licence": "LicenseRef-DepthCrafter-Tencent-NC",
        "default_set": False,
        "source": {"kind": "hf", "repo": "tencent/DepthCrafter"},
        "files": None,
    },
    {
        "id": "svd_xt",
        "label": "Stable Video Diffusion XT (DepthCrafter base)",
        "passes": ["depthcrafter"],
        "licence": "LicenseRef-SVD-NC",
        "default_set": False,
        "source": {"kind": "hf", "repo": "stabilityai/stable-video-diffusion-img2vid-xt"},
        "files": None,
    },
    {
        "id": "normalcrafter",
        "label": "NormalCrafter - steady, whole clip",
        "passes": ["normalcrafter"],
        "licence": "LicenseRef-Stability-AI-Community",
        "default_set": False,
        "note": "Wants a big card (32 GB class); not tested on smaller ones.",
        "source": {"kind": "hf", "repo": "Yanrui95/NormalCrafter"},
        "files": None,
    },
    {
        "id": "depthpro",
        "label": "DepthPro",
        "passes": ["depthpro"],
        "licence": "Apple-ML-Research",
        "default_set": False,
        "pinned": False,
        "note": "The pass's default model id holds the original checkpoint, not the "
        "transformers files the pass loads: not downloadable from here yet.",
        "source": {"kind": "hf", "repo": "apple/DepthPro"},
        "files": [],
    },
    {
        "id": "matanyone",
        "label": "MatAnyone (refiner, not finished)",
        "passes": ["matanyone2"],
        "licence": "NTU-S-Lab-1.0",
        "default_set": False,
        "pinned": False,
        "note": "The pass is a stub: nothing to download.",
        "source": {"kind": "torch_hub_repo", "hub_repo": "pq-yang/MatAnyone"},
        "files": [],
    },
    {
        "id": "ltx_alpha",
        "label": "LTX-2.5 Alpha (in your ComfyUI)",
        "passes": ["ltx_alpha_refiner"],
        "licence": "LicenseRef-LTX-2-Community",
        "default_set": False,
        "source": {
            "kind": "external",
            "where": "Your ComfyUI models folder (Models > ComfyUI for LTX Alpha).",
        },
        "files": [],
    },
    {
        "id": "marigold_v2",
        "label": "Marigold V2 (its own environment)",
        "passes": ["marigold_v2_albedo", "marigold_v2_depth_seethrough", "marigold_v2_normals"],
        "licence": "Apache-2.0",
        "default_set": False,
        "source": {
            "kind": "external",
            "where": "The separate Marigold V2 environment (LAAOV_MARIGOLD_V2_DIR).",
        },
        "note": "43 GB of models, not part of the default set, and a card with 24 GB of memory. "
        "docs/passes.md has the steps.",
        "files": [],
    },
]

#: Registered passes with a `_load_model` that loads no weights (pure maths).
NO_WEIGHTS: dict[str, str] = {
    "chroma_key": "pure maths, no model",
    "screen_pull": "pure maths, no model",
}


# --------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hf_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    return Path(home) / "hub"


def _torch_hub() -> Path:
    home = os.environ.get("TORCH_HOME") or str(Path.home() / ".cache" / "torch")
    return Path(home) / "hub"


def _hf_entry(m: dict[str, Any]) -> dict[str, Any]:
    repo = m["source"]["repo"]
    repo_dir = _hf_cache() / ("models--" + repo.replace("/", "--"))
    ref = repo_dir / "refs" / "main"
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, files_metadata=True)
    gated = bool(info.gated)
    if m.get("pinned") is False:
        m["source"]["revision"] = None
        m["gated"] = gated
        m["files"] = []
        return m
    rev = m["source"].get("revision") or (
        ref.read_text().strip() if ref.is_file() else str(info.sha)
    )
    snap = repo_dir / "snapshots" / rev
    if m["files"] is None:
        if not snap.is_dir():
            raise SystemExit(f"{repo}: no cached snapshot to list; give `files` explicitly")
        names = sorted(
            p.relative_to(snap).as_posix() for p in snap.rglob("*") if p.is_file() or p.is_symlink()
        )
    else:
        names = list(m["files"])
    api_files: dict[str, Any] = {}
    if rev != info.sha:
        info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    for s in info.siblings or []:
        api_files[s.rfilename] = s
    files = []
    for name in names:
        local = snap / name
        if local.exists():
            files.append({"path": name, "bytes": local.stat().st_size, "sha256": _sha256(local)})
            print(f"  hashed {repo}/{name}")
            continue
        s = api_files.get(name)
        if s is None:
            raise SystemExit(f"{repo}@{rev}: {name} is neither cached nor in the repo")
        sha = s.lfs.sha256 if s.lfs else None
        files.append({"path": name, "bytes": s.size, "sha256": sha})
    m["source"]["revision"] = rev
    m["gated"] = gated
    m["files"] = files
    return m


def _torch_entry(m: dict[str, Any]) -> dict[str, Any]:
    files = []
    for name in m["files"]:
        local = _torch_hub() / "checkpoints" / name
        if not local.is_file():
            raise SystemExit(f"{name}: not in {local.parent}; download it once, then rebuild")
        files.append({"path": name, "bytes": local.stat().st_size, "sha256": _sha256(local)})
        print(f"  hashed checkpoints/{name}")
    m["files"] = files
    m["gated"] = False
    return m


def build() -> dict[str, Any]:
    out_models = []
    for spec in MODELS:
        m = json.loads(json.dumps(spec))  # deep copy
        kind = m["source"]["kind"]
        print(f"{m['id']} ({kind})")
        if kind == "hf":
            m = _hf_entry(m)
        elif kind == "torch_checkpoint":
            m = _torch_entry(m)
        else:
            m["gated"] = False
            m["files"] = []
        m.setdefault("pinned", kind in ("hf", "torch_checkpoint"))
        m.setdefault("note", "")
        out_models.append(m)
    return {
        "format": "laov.models_manifest/1",
        "generated": _dt.date.today().isoformat(),
        "licences": LICENCES,
        "no_weights": NO_WEIGHTS,
        "models": out_models,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the file differs")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    data = build()
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    if a.check:
        old = json.loads(a.out.read_text(encoding="utf-8"))
        old["generated"] = data["generated"]
        same = json.dumps(old, indent=1, ensure_ascii=False) + "\n" == text
        print("up to date" if same else "STALE")
        return 0 if same else 1
    a.out.write_text(text, encoding="utf-8", newline="\n")
    n_files = sum(len(m["files"]) for m in data["models"])
    print(f"wrote {a.out} ({len(data['models'])} models, {n_files} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
