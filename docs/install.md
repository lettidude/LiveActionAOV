# Install

## TL;DR

**Windows** — double-click `install.bat` in Explorer, or from a terminal:
- PowerShell: `.\install.bat` (the `.\` prefix is required — PowerShell doesn't run scripts from the current directory by default).
- cmd.exe: either `install.bat` or `.\install.bat` works.

**Linux / macOS** — `./install.sh` from a terminal.

**To update** an already-installed copy later, run `.\update.bat` (Windows) or `./update.sh` (Linux/macOS) from the project root. Idempotent: no-op if nothing changed upstream.

Both scripts will:

1. Check for Git (Windows): two of the dependencies come straight from their git
   repository. Get it from [git-scm.com](https://git-scm.com/download/win).
   Then install `uv` (the dependency + venv manager) if missing.
2. Check for an NVIDIA driver.
3. Provision Python 3.11 in a project-local `.venv`.
4. Install all Python dependencies.
5. Install the **CUDA 12.8 torch wheel** (pinned in `pyproject.toml`
   via `[tool.uv.sources]`) so neural passes actually run on the GPU
   (see [Why CUDA matters](#why-cuda-matters)). cu128 covers RTX
   20/30/40 and the 50-series (Blackwell) — cu124 silently breaks
   on Blackwell so we standardised on cu128.
6. Run a smoke test and verify `torch.cuda.is_available()`.

When the script is done you should see `Installation complete.` On
Windows, double-click `login.bat` once (see
[Hugging Face authentication](#hugging-face-authentication-for-gated-models)),
then `launch.bat` to start the app. For the commands,
open a **new** terminal in this folder first (one that was already open
does not know `uv` yet):

```
uv run liveaov --help       # CLI
uv run liveaov-gui          # three-panel prep GUI
```

## Requirements

- **Python 3.11** (the installer provisions this via `uv`, no manual
  setup needed).
- **Disk space**: ~15 GB for the venv + torch + transformers cache.
  First-time model downloads add another 10–40 GB depending on which
  passes you run.
- **GPU**: NVIDIA with CUDA 12-capable driver. RTX 20-series and newer
  all work; RTX 30 / 40 / 50-series are covered by the `cu128` wheel.
  RTX 50-series (Blackwell) users: driver 570 or newer.
  NormalCrafter wants a big card (32 GB class); it has not been tested on
  smaller ones.
- **macOS (Apple Silicon)**: experimental, not yet tested on a real
  Mac. See [Apple Silicon](#apple-silicon-m1-to-m4-experimental). CPU
  is not a supported configuration — fp16 kernels don't exist there.

## Model cache (where the weights live, and disk)

Models download once from Hugging Face (and torch.hub) and are cached on
disk — they are **not** re-downloaded on later runs, and each model is
stored once. Total size depends on which passes you use:

- Default set (Depth Anything 3, LiteCalib, Video Depth Anything Small,
  Depth Anything V2 Small, SAM 3, ViTMatte, BiRefNet, RAFT): about 8 GB.
- Everything else (`liveaov prefetch --all`): more, depending on
  the backends. Research-only and GPL models (DepthCrafter, DepthPro, DSINE,
  RVM) are never fetched by `--all`: see *Models window* below.

`liveaov models list` shows every model file with its size, licence and
whether it is on this machine; the GUI shows the same in *Models > Models...*.

### MoGe-3 on a new install

Microsoft moved the MoGe-3 file on 11 December 2026. Version 0.13.0 can't
fetch it by itself any more: a run with the default depth or normals,
`liveaov prefetch` and *Models > Download all models* stop on it with a 404
error. Machines that already have the model keep working.

The Models window still works: it asks for the exact earlier copy, and that one
still answers (tried with an empty cache on 30 December 2026).

- **Before the first run:** open *Models > Models...* and download MoGe-3
  there, or run `uv run liveaov models download moge3_vitl`.
- **Already got the 404 error?** Close the app, delete the folder
  `models--Ruicheng--moge-3-vitl` in your Hugging Face cache (the place is
  just below), then download MoGe-3 as above. Without deleting it first, the
  error comes back.

Its licence changed too: [read this before paid work](../README.md#moge-3-changed-its-licence).

### Where the cache is

**Default location is your user profile on C:** —
`%USERPROFILE%\.cache\huggingface\hub` (Hugging Face) and
`%USERPROFILE%\.cache\torch\hub` (torch.hub); `~/.cache/...` on Linux/macOS.

**To put the cache on another drive** (a big `D:`, or a project share),
set these before launching, then re-run `liveaov prefetch`:

```powershell
setx HF_HOME    "D:\ai-cache\huggingface"
setx TORCH_HOME "D:\ai-cache\torch"
```

```bash
# Linux / macOS
export HF_HOME=/mnt/cache/huggingface
export TORCH_HOME=/mnt/cache/torch
```

Existing downloads can be moved into the new folder, or just re-fetched.

## Why CUDA matters

Every pass is a neural model:

- **fp16 passes** (DepthCrafter, NormalCrafter, SAM 3, ...) **hard-
  fail on CPU** — PyTorch doesn't implement fp16 kernels for CPU and
  the pipeline raises immediately.
- **fp32 passes** technically run but at ~1/100 of GPU speed. A
  single plate can take hours instead of seconds.

The default PyPI `pip install torch` gives you the **CPU-only wheel**
on Windows. This is the single most common "why won't it work?"
failure; the installer scripts detect and fix it automatically.

If you installed manually or suspect something's off:

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Expect `2.x+cu128 True`. If you see `2.x+cpu` or `False`, reinstall
torch (Windows and Linux):

```bash
uv sync --extra all --reinstall-package torch --reinstall-package torchvision
```

The GUI shows an amber banner and refuses to Submit when CUDA isn't
available — you won't discover the problem 20 minutes into a batch.

## Choosing an install: core vs. every pass

LiveActionAOV ships its heavy optional models behind **extras**. The
installer takes all of them; a smaller set is possible, but then a pass
can stop with `ModuleNotFoundError`.

The `install.bat` / `install.sh` scripts (see [TL;DR](#tldr)) default to
the `all` meta-extra, so every pass works immediately after a clean
checkout. For a slim dev environment, skip `--extra all` and name only
what you use, all in one command (`uv sync` removes what is not named):

```bash
uv sync --extra dev                                  # core only
uv sync --extra dev --extra video_depth_anything     # Apache-2.0
uv sync --extra dev --extra birefnet                 # MIT (soft-edge matte refiner)
uv sync --extra dev --extra normalcrafter            # paid work: free registration (Stability AI terms)
uv sync --extra dev --extra depthcrafter             # research only (Tencent licence)
uv sync --extra dev --extra depthpro                 # research only (Apple ML Research licence)
uv sync --extra dev --extra matanyone2               # research only (NTU S-Lab licence)
```

Back to everything:
`uv sync --extra dev --extra all`.

## Hugging Face authentication for gated models

Some of the models LiveActionAOV pulls from Hugging Face are **gated** —
the publisher (typically Meta) requires you to accept their license terms
before the weights are downloadable. The first model that needs this is
**SAM 3** (`facebook/sam3`), which the matte pass uses by default.

If you skip this step the matte pass fails on first use with:

```
OSError: You are trying to access a gated repo.
... 401 Client Error ...
Access to model facebook/sam3 is restricted.
```

It's a one-time setup, three steps:

**1. Request access** to each gated model you'll use. For SAM 3:

- Visit https://huggingface.co/facebook/sam3
- Click **"Agree and access repository"** at the top of the page.
- Approval is usually instant.

**2. Create a Hugging Face access token** at
https://huggingface.co/settings/tokens:

- Click **"Create new token"**.
- Pick the type **"Read"**, any name. No write/admin permissions needed.
- Copy the token string.

**3. Log in on this machine.** Being logged in in the browser is not
enough: this program needs its own login. On Windows, double-click
`login.bat` in the LiveActionAOV folder. On Linux, from the same folder:

```bash
uv run liveaov login
```

Paste the token when prompted (it stays hidden). The last line says
whether SAM 3 is open for your account. The login is cached at
`~/.cache/huggingface/token` and the next run downloads the weights
cleanly. Run it again at any time to check;
`uv run liveaov login --force` logs in again. It is the same login as Hugging Face's own
`hf auth login`, and it also works behind an antivirus or a company proxy
that checks secure connections.

Prefer environment variables over the cached file? Set
`HF_TOKEN=<your-token>` in your shell instead and skip step 3 — both
`transformers` and `huggingface_hub` pick it up automatically.

### Currently gated in the default stack

| Model | Pass | HF page |
|---|---|---|
| SAM 3 | matte | https://huggingface.co/facebook/sam3 |
| SAM 3.1 (optional) | matte | huggingface.co/facebook/sam3.1 |

Other models in the catalog (Depth Anything V2, DepthCrafter, NormalCrafter,
DSINE, MatAnyone 2, RVM, RAFT) are not currently gated. If a publisher
adds gating to one of them later, the same three-step flow applies — just
swap the URL in step 1.

### SAM 3.1 (recommended on a 24 GB card or bigger)

The matte pass uses Meta's **SAM 3.1 Object Multiplex** instead of SAM 3 when
it is installed (`detector: auto`, the default; `sam3` / `sam3.1` force one).
It tracks every instance of a concept jointly and keeps identities apart
where SAM 3 can swap two similar objects. It needs Python 3.12 and Meta's own
`sam3` package, so it lives in a separate environment; LiveActionAOV runs it
as a subprocess.

1. Request access to `facebook/sam3.1` on Hugging Face (same flow as above).
2. Build the environment (about 8 GB, needs `git`):

   ```powershell
   uv run liveaov setup-sam31
   ```

   It goes to a per-user folder (`%LOCALAPPDATA%\LiveActionAOV\sam31`) that
   the matte pass finds by itself. `--dir D:\somewhere` puts it elsewhere and
   stores the path in `LAOV_SAM31_PYTHON`. Running it again skips what is
   already there. `uv run liveaov doctor` then shows SAM 3.1 as OK.

By hand, the same steps (PowerShell, one line at a time; any folder):

1. Request access as above.
2. Create the environment:

   ```powershell
   uv venv sam31_env --python 3.12
   uv pip install --python sam31_env\Scripts\python.exe torch torchvision --torch-backend=cu128
   gh repo clone facebookresearch/sam3 sam3_repo
   git -C sam3_repo checkout f1647e8
   uv pip install --python sam31_env\Scripts\python.exe -e sam3_repo huggingface_hub einops
   uv pip install --python sam31_env\Scripts\python.exe triton-windows pycocotools psutil opencv-python scipy hydra-core omegaconf matplotlib pandas python-rapidjson
   ```

   The last line adds what Meta's package imports at load time but does not
   declare (Triton via the `triton-windows` wheel, the rest from its `dev`
   extras); without it `import sam3` fails. Check with
   `sam31_env\Scripts\python.exe -c "import sam3"`.

   Tested with sam3 at commit `f1647e8`, torch 2.11 + cu128, triton-windows
   3.9, on Windows (RTX 5090). The two Windows issues of that commit (no
   FLASH attention kernel, an unknown `offload_state_to_cpu` argument) are
   worked around by LiveActionAOV's worker, not by editing Meta's code.
3. Point LiveActionAOV at its interpreter: the `sam31_python` param, or

   ```powershell
   setx LAOV_SAM31_PYTHON "C:\path\to\sam31_env\Scripts\python.exe"
   ```

The checkpoint (`sam3.1_multiplex.pt`, ~3.5 GB) downloads to the Hugging Face
cache on the first run.

### Suggest names (optional)

*Suggest names* in the Masks tab looks at a few frames and proposes names for
the mattes. It uses a small vision model, **Qwen3.5 4B** (Apache-2.0, paid work
OK), that runs in **Ollama** on your own machine. Neither comes with
LiveActionAOV; without them the button is off and everything else works.

1. Install Ollama from [ollama.com/download](https://ollama.com/download) and
   start it. Its code is MIT; its website and app have their own
   [terms](https://ollama.com/terms).
2. Get the model once (3.4 GB):

   ```powershell
   ollama pull qwen3.5:4b
   ```

3. Open the Masks tab: the button turns on by itself.

- **Your plates stay on the machine.** LiveActionAOV only talks to the Ollama
  on the same computer, never to one on another address, and does not use
  Ollama's cloud models. To switch those off in Ollama altogether, set
  `OLLAMA_NO_CLOUD=1` and restart it.
- The check "found on 4 of 5 frames" needs SAM 3.1 (above). Without it you get
  the names, not the counts.
- Both models are unloaded before a run starts. If memory or the graphics card
  is too full, the app says so instead of trying.
- Tried on an RTX 5090 so far, not on smaller cards.
- A machine without internet: Ollama keeps its models in
  `C:\Users\<you>\.ollama\models` (`OLLAMA_MODELS` changes that). Get the model
  on another machine and copy that folder. We have not tried this ourselves.

## Alternate GPU configurations

The default pin (cu128 via `[tool.uv.sources]` in `pyproject.toml`)
covers every NVIDIA GPU from Turing onwards (RTX 20 / 30 / 40 / 50
series, T4, A100, H100, Blackwell). Other hardware needs a manual
override.

### Older NVIDIA GPUs (Pascal / Volta — GTX 10-series, Tesla P100/V100)

These don't support the cu128 wheel's compiled arches. Use cu121
instead, the same command on Windows and Linux:

```bash
uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Then set `UV_NO_SYNC=1` before you start the app, otherwise `uv` puts the
cu128 wheel back. `update.bat` / `update.sh` put it back too: run the command
again after an update. We have not tried these cards ourselves.

Note: Pascal/Volta don't have first-class fp16 support. Passes that
load fp16 by default (DepthCrafter, NormalCrafter) will be slow or
fall back to fp32. The other passes (RAFT, DA-V2, MoGe-3, SAM3,
ViTMatte) run fine.

### Apple Silicon (M1 to M4, experimental)

**Not yet tested on a real Mac.** What follows is what the code is
built to do; treat it as a preview until it has been run on Apple
hardware.

- `install.sh` uses the default PyPI torch wheel on macOS, which
  includes MPS (the Apple GPU). There is no CUDA swap to do.
- The passes pick their device in this order: an NVIDIA card, then
  the Apple GPU, then the CPU. On the Apple GPU they run in fp32
  (half precision stays NVIDIA-only), so expect them to be slower
  than on an RTX card.
- Expected to run on the Apple GPU: depth (Depth Anything v2, Video
  Depth Anything, Depth Pro), normals (DSINE), the matte refiners
  (ViTMatte, RVM, BiRefNet, MatAnyone2), motion (RAFT, MegaFlow). The
  camera solve (COLMAP), Cryptomatte, the chroma key and the screen
  pull have no GPU model and run on the CPU.
- SAM 3, which finds and tracks the objects for the mattes, runs on
  the CPU on a Mac for now: the Apple GPU is off for it, so mattes
  take longer there.
- Not on Mac yet: MoGe-3, the default normals (its refiner needs
  Triton, which has no Mac build), and with it the default steady
  depth in metres (it takes its metres from MoGe-3) and the
  camera's PnP fallback; the Gaussian splat background (its
  rasterizer needs CUDA); DepthCrafter and NormalCrafter (video
  diffusion); Marigold; the SAM 3.1 detector (its own CUDA
  environment; SAM 3 is used instead).
- `liveaov doctor --mac` prints this per pass. In the GUI, Submit
  stops when a queued shot uses a pass the Mac cannot run, and asks
  before running passes that have not been checked on a Mac yet.
- `LAOV_DEVICE` forces a device for every pass: `cpu`, `mps`,
  `cuda`, `cuda:1`, or `auto` (the default order). A device the
  machine or the pass does not have falls back to the default order
  with a warning. The SAM 3.1 detector follows it too: `cuda:1`
  runs it on that card, and on `cpu` or `mps` the matte pass uses
  SAM 3 instead (SAM 3.1 needs an NVIDIA card).

### AMD GPUs (ROCm)

**Not supported today.** ROCm torch wheels exist (from
`https://download.pytorch.org/whl/rocm6.2`) but we haven't tested
any pass against them. If you want to experiment, install manually
and expect rough edges:

```bash
uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2
export UV_NO_SYNC=1   # keeps uv from putting the default wheel back
```

File issues with the model + error output; we'll mark tested
combinations as supported over time.

### CPU-only

**Not a supported configuration.** fp16 kernels don't exist on CPU;
every fp16 pass will hard-fail. fp32 passes run at ~1/100 GPU speed,
which makes the tool impractical. If you only have CPU, use the CLI
for now and expect multi-hour runs on trivial plates, or wait until
you have GPU access.

## Model licences and paid work

Each model has its own licence. There are three cases:

- **licence OK**: fine for paid work. This is most of them, and all the
  defaults except MoGe-3: its weights are non-commercial since 11 December
  2026, and version 0.13.0 still shows it as MIT. See the
  [README](../README.md#moge-3-changed-its-licence). (LTX in your ComfyUI is free under USD 10M of yearly revenue.)
- **terms**: fine for paid work once you meet the conditions. Today that is
  NormalCrafter. Its own page is labelled Apache-2.0; its base model, Stable
  Video Diffusion, follows the
  [Stability AI Community License](https://stability.ai/community-license).
  Paid work is free up to US$1M of yearly revenue (yours and your affiliates'
  together), after a free registration with Stability AI. Above that, ask
  Stability AI for a licence. The app tells you once; the command line prints
  the line at each run, and the run report keeps it.
- **research only**: for research, not for paid work.
  DepthCrafter (Tencent licence), DepthPro (Apple ML Research licence),
  MatAnyone2 (NTU S-Lab licence) and DSINE (Imperial College licence). They
  are hidden until you turn on *Show research-only models* in the Models
  window, and the app asks before each run. On the command line add
  `--allow-noncommercial`.

The exact terms are on each model's own page. NormalCrafter is Powered by
Stability AI; a copy of the licence and its notice are in
`live_action_aov/licences/stability_ai_community/`.

## Troubleshooting

### "RemoteEntryNotFoundError: 404 ... model_index.json"

The HF model repo doesn't have a diffusers-pipeline layout (e.g. it
ships only a UNet). If this happens with a built-in pass, it's a bug
— report it. If it's your own plugin, make sure the HF repo has
`model_index.json` at the root, or compose a pipeline from a
separate base model the way `passes/depth/depthcrafter.py` does.

### "Could not open '<plate>/frame_0000.exr'"

The GUI picked up only one EXR because the filename didn't match any
multi-frame pattern. Check that every plate frame has the same
prefix + zero-padded frame number + `.exr`. The sniffer skips files
with `.utility.`, `.hero.`, or `.mask.` in the name (sidecars).

### `uv sync` stalls on torch

The wheel is almost 3 GB. Let it finish, or interrupt and re-run — `uv`
resumes cleanly. Consistent mid-download failures = network issue.

### Antivirus or company proxy

Some antivirus programs and company networks open secure connections to check
them, and sign them again with their own certificate. Windows knows that
certificate. Git and `uv` keep their own lists and may refuse, with a line like
`SSL certificate problem: unable to get local issuer certificate` or
`invalid peer certificate: UnknownIssuer`.

- **The clone**: let Windows check the certificate, for this one command:

  ```powershell
  git -c http.sslBackend=schannel clone https://github.com/lettidude/LiveActionAOV
  ```

- **`install.bat`, `update.bat`** and `liveaov setup-sam31` do the same by
  themselves: when the certificate is refused, they try once more with the
  certificates of Windows. This counts for that run only, your settings stay as
  they are.
- **Updating from 0.12**: its `update.bat` cannot do that yet and stops with
  `git pull failed`. Fetch the new version by hand once, in the LiveActionAOV
  folder, then run `update.bat` as usual:

  ```powershell
  git -c http.sslBackend=schannel pull origin main
  .\update.bat
  ```
- **Still refused?** Then Windows does not know the certificate either. On a
  company network, ask IT to install it on this machine. At home,
  [open an issue](https://github.com/lettidude/LiveActionAOV/issues) with the
  error lines from `install.log`.

The app does the same for its models: on Windows it accepts the certificates
Windows trusts, from the first download on. When a download still fails, the
Models window and the run say why: certificate, login or no connection. In the
Models window you can stop a download; the next try goes on from there.

Please don't turn certificate checks off (`http.sslVerify=false`): then nobody
checks who sends you the files.

### GUI launches but clicks do nothing

Check the OS taskbar for a hidden window — Qt sometimes opens the
window off-screen on multi-monitor setups. `Alt+Space` then `M` then
arrow keys will move a stuck window back into view.

### Network timeouts / running on an unreliable link or content machine

Models download from Hugging Face on first use and, by default, the Hub
re-validates cached weights over the network on every run. A slow link or
a brief outage can therefore abort a run **even when the weights are
already on disk**. Two mitigations:

- The tool now defaults `HF_HUB_DOWNLOAD_TIMEOUT=120` and
  `HF_HUB_ETAG_TIMEOUT=30` (up from 10 s) so cold downloads and brief
  blips don't fail.
- **For a content machine or air-gapped/unreliable setup**, warm the cache
  once, then run offline:

  ```bash
  liveaov models download moge3_vitl   # 0.13.0: this one first, see above
  liveaov prefetch                 # download every default model (CPU-only,
                                   # no VRAM) — incl. secondary repos like
                                   # NormalCrafter/DepthCrafter -> SVD
  liveaov prefetch --all           # or: every backend, minus research-only and GPL
                                   # (--include-restricted adds research-only + GPL)
  liveaov --offline run-shot <folder> --passes ...   # never touches the network
  ```

  `prefetch` is a "dummy preload": it loads each model once purely to trigger
  the downloads. After it, `liveaov --offline` (or `HF_HUB_OFFLINE=1`) runs
  entirely from the local cache — a network blip can't abort a job.

## Models window: verify, download, move to an offline machine

*Models > Models...* in the GUI, or `liveaov models` on the command line:

```bash
liveaov models list                       # every model: size, licence, here or not
liveaov models verify                     # checksum of every file that is here
liveaov models download sam3              # one model, at a fixed revision; licence first
liveaov models download dsine --accept-licence dsine   # research-only / GPL: say yes to the licence
liveaov models export D:\pack            # default set -> a pack folder
liveaov models import D:\pack            # pack -> this machine's cache, every file checked
```

A pack is one folder: `MANIFEST.json` (every file with its size and sha256),
`LICENSES/`, and the app's models under `laov/`. It is the same layout as
the Nuke tools' offline models folder, so a studio keeps one folder for both.
Import never overwrites a file that differs. To use another folder instead
of the usual cache, add `--root <folder>` and run with
`HF_HOME=<folder>\huggingface` and `TORCH_HOME=<folder>	orch`.

**Show research-only models** (Models window, off by default): while off,
they are hidden from the Passes list and the Models window.
Research-only and GPL models always need a tick (GUI) or `--accept-licence`
(CLI) before they are downloaded, exported or imported.

## Portable build for studios without internet (TPN)

Artist workstations under TPN usually have no internet and no shared GPU
box to offload to. Build one self-contained folder on a machine that *is*
online, put it on the file server, and let each artist copy it locally:

```bash
# on the online machine, in the repo (after install.bat):
uv run python scripts/build_portable.py --out D:\deploy\LiveActionAOV
#   --models default   the default set, MoGe-3 included (default)
#   --models all       every backend, MoGe-3 included (research-only, GPL and
#                      NormalCrafter are skipped)
#   --models none      code only (update without touching models\)
```

Then copy `D:\deploy\LiveActionAOV` to the server. Each artist runs
`install_local.bat` **from the server folder**: it copies everything to
`%LOCALAPPDATA%\LiveActionAOV` (or the folder given as argument) and makes a
desktop shortcut. Running it again updates (only changed files are copied).

- Everything is relative to the folder: Python 3.11 + all packages in
  `app\python\` (no venv, which would pin absolute paths), weights in
  `models\`. Re-building into the same `--out` keeps `models\`.
- The launchers run **offline** (`HF_HUB_OFFLINE=1`); set `LAOV_ONLINE=1`
  to allow downloads.
- Don't run it straight from the network share: torch loads thousands of
  files at start-up and is very slow over SMB.
- Not bundled: ComfyUI (the LTX alpha engine) and the Marigold external env.
- The HF login (needed once for gated SAM 3) is only needed on the build
  machine; it is never copied into the folder.

## Uninstall

```bash
./uninstall.sh       # Linux/macOS
uninstall.bat        # Windows
```

Both remove `.venv/` and optionally the cached model weights under
`~/.cache/huggingface/`.
