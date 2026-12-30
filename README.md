# LiveActionAOV

**Local AI models can now pull a lot of useful information out of a plate. LiveActionAOV brings some of the latest ones together in one tool, for studios and freelancers.**
It gives you mattes, Cryptomatte, depth, normals, motion, a solved camera and the set in 3D. Plain EXRs, for any software that reads them, all on your own machine. The camera also comes as USD, and if you use Nuke there is a script already built.

<p align="center">
  <img src="docs/img/hero-train.gif" alt="One plate wiped through its passes: normals, depth, matte, and the solved camera with the LiveActionAOV title standing on the tracks while a man runs in front of it" width="900">
</p>

<p align="center">
  <a href="#what-you-get"><b>What you get</b></a> &nbsp;·&nbsp;
  <a href="#is-it-for-you"><b>Is it for you?</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Install</b></a> &nbsp;·&nbsp;
  <a href="#why-these-models"><b>Why these models</b></a> &nbsp;·&nbsp;
  <a href="#pro-version-in-the-works"><b>Pro version</b></a> &nbsp;·&nbsp;
  <a href="#license"><b>Licence</b></a>
</p>

<p align="center">Free if you work on your own, and for studios under 10 people.<br>Windows 11 or Linux, NVIDIA RTX card.</p>

Built by [Leonardo Paolini](#author), a VFX and 2D compositing supervisor, for the prep work that eats the first days of every shot.

## See it in four minutes

<p align="center">
  <a href="https://youtu.be/P8TQD_swP0o"><img src="docs/img/video-play.jpg" alt="Play the film: a woman, half real plate, half normals pass, with the words Real plate, CG passes" width="900"></a>
</p>

## What you get

Drop a plate, press Run, and a new version folder appears next to it.

### Mattes, with the hair

Soft mattes with hair and motion blur, from a video model (LTX) running in [your own ComfyUI](docs/ltx-comfyui.md). No ComfyUI? You still get soft mattes, from ViTMatte. Grade her, or the background, without drawing a shape.

<p align="center">
  <img src="docs/img/matte-hair.gif" alt="Close on dark curly hair: the plate, then the soft matte with every curl, then the background graded blue through that matte" width="900">
</p>

### Cryptomatte, like a CG render

Every object it finds gets an ID. Pick a person, a train, a bridge, and you have a mask.

<p align="center">
  <img src="docs/img/cryptomatte-pick.gif" alt="A freight train and then a bridge picked in the Cryptomatte, a man as a single mask, and the train recoloured blue with its ID" width="900">
</p>

It can also split a crowd, one colour per person: set *Small objects* to *Max* ([in the Passes tab](docs/user-guide.md#gui)).

<p align="center">
  <img src="docs/img/cryptomatte-crowd.gif" alt="A crowd on a beach at sunset, then the same crowd with a different colour on each person" width="900">
</p>

### Depth in metres, and normals with real detail

Depth for fog, defocus and relight, in metres. Normals sharp enough to see the curls, and *Steady normals* takes away most of the wobble. You also get position and motion vectors.

<p align="center">
  <img src="docs/img/normals-steady.gif" alt="The normals of a man and a donkey side by side: frame by frame on the left, Steady normals on the right, calmer with the same detail" width="900">
</p>

### A solved camera

It is solved from the static background: the moving objects found in the Masks tab (people, vehicles, animals) are masked out by their mattes. If something else moves in the shot, add it there first. You get the camera and a point cloud of the set, as USD for any 3D software that reads it, and ready to open in Nuke.

<p align="center">
  <img src="docs/img/camera-points.gif" alt="A woman sitting in a barn with a grid and a box locked to the floor and the wall by the solved camera, then the point cloud of the barn" width="900">
</p>

### The set as a Gaussian splat

If the camera moves enough, the set comes back in 3D, as a standard `.ply` for software that reads Gaussian splats ([which ones](docs/gaussian_splat.md#looking-at-the-splat-in-3d)). In the EXR it is the *splat background*: what was behind the masked objects, soft, good to start a patch from. It needs [one extra file](docs/gaussian_splat.md#installing-gsplat-one-time).

<p align="center">
  <img src="docs/img/splat-set.gif" alt="A donkey on a forest path: the path builds up as 3D points around it, then shows as a Gaussian splat without the donkey" width="900">
</p>

### A free relight node for Nuke

[UtilityRelight](src/live_action_aov/plugins/nuke/UtilityRelight/) reads the normals and the position pass. You place the light in 3D, and the normals drive the shading.

<p align="center">
  <img src="docs/img/relight-free.gif" alt="A woman with dark blue hair: the original shot, then the same shot relit with the free node, dark around her, with a warm light that moves across her face" width="900">
</p>

### The Nuke script, already built

Plate, passes, camera, point cloud, every layer shuffled out. Open it and start working.

<p align="center">
  <img src="docs/img/nuke-script.gif" alt="The generated Nuke script: labelled backdrops for matte, flow, depth, splat, normals, position, Cryptomatte and camera, all wired to the plate" width="900">
</p>

<details>
<summary><b>The full list, pass by pass</b></summary>

| Output | What it is | How |
|---|---|---|
| **Mattes** | Soft alpha per object, with hair and motion blur | SAM 3.1 (or SAM 3) finds and tracks the objects; **LTX-2.5 Alpha** on the whole frame gives the soft edge when your ComfyUI has it, ViTMatte when it does not |
| **Cryptomatte** | Every object as a pickable ID, like a CG render | from the same tracks |
| **Depth** | `Z` in metres, plus `P`, the camera-space position | Video Depth Anything in metres (steadier, default), MoGe-3 (sharp, per frame), Depth Anything V2, Video Depth Anything |
| **Normals** | Camera-space `N` | MoGe-3, with *Steady normals* on by default in the app |
| **Albedo** | `albedo.rgb`, the colour without the lighting. Experimental, and not in the recommended set | Marigold V2, in its own install ([how](docs/passes.md#albedo-experimental)) |
| **Motion** | Forward and backward vectors in pixels, Nuke VectorBlur names included | RAFT or MegaFlow |
| **Camera** | A Nuke `Camera2` with its error and coverage in the label, the same camera as **USD**, a coloured point cloud of the set, COLMAP model | COLMAP on the static background, with the moving objects found in the Masks tab masked out; nodal and depth-anchored fallbacks when parallax is short |
| **Splat background** | The set behind the masked objects, re-rendered through the solved camera: a soft fill to start a patch from | 3D Gaussian splat trained on the plate |
| **Nuke script** | `<shot>_v001.comp.nk`: Reads, the camera, the point cloud, a ScanlineRender, every layer shuffled out | written at the end of each run |

Everything lands in one multi-layer EXR per frame (or one sequence per pass, your choice), with the model licences stamped in the header so QC can check what is shippable.

How each pass works, and where it stops: [The passes, closer](docs/passes.md).

</details>

## Is it for you?

**Yes**, if you prep shots for comp and want a head start: a grade, a relight, fog, a defocus, a 3D title, a garbage matte.

**Let's be honest:**

- It is not final roto. It saves you a lot of time, and some edges will still need you.
- The splat background is soft, and it needs a camera that moves. It does not paint people out for you.
- It won't work on every shot. No tool does. But it checks itself: every camera says **GOOD**, **WEAK** or **FAILED**, and a [run report](docs/run-report.md) says what ran, what did not, and why.

<p align="center">
  <img src="docs/img/camera-check.jpg" alt="Camera check on three shots: Train GOOD, Car WEAK, Jungle FAILED" width="520">
</p>

**Your plates stay with you.** Everything runs on your own machine. The only time a plate goes over the network is the optional LTX step, and only if you point it at a ComfyUI on another box.

**The licences are part of the choice.** Each model was picked for what it does and for what you are allowed to do with it. [Why these models](#why-these-models).

**What you need**

| | |
|---|---|
| **System** | Windows 11 (main platform) or Linux. Mac is experimental, not yet tested on a real one |
| **Card** | NVIDIA RTX 20-series or newer. **16 GB** for the default passes at proxy size, **24 GB** for 4K. With **6 GB**, short shots at proxy 960; mattes work too, but take much longer. *Proxy* means the models work on a smaller copy of the plate; the files still come out full size |
| **RAM** | 32 GB for short shots at 2K, 64 GB or more for 4K |
| **Disk** | about 25 GB with the default models |
| **Nuke** | Optional: 11 or newer to open the script (tested on Nuke 16) |

<details>
<summary>The requirements in full</summary>

- **Windows 11** (main platform) or Linux. macOS on Apple Silicon is experimental and not yet tested on a real Mac, see [compatibility](#compatibility).
- **NVIDIA GPU**, RTX 20-series or newer. **16 GB** of VRAM runs the default passes at proxy resolution; **24 GB** runs 4K; NormalCrafter (optional) wants a **32 GB** class card and has not been tested on smaller ones. Tested on a laptop with an RTX 2060 (**6 GB**) and 32 GB of RAM: short shots work at proxy 960, with RAFT for the motion. Mattes work too, but take much longer. On a small card, run motion, depth and normals first, then close the app, open it again and run the mattes on their own: it's much faster ([how](docs/user-guide.md#on-a-small-card-run-the-mattes-on-their-own)). Driver 570 or newer for the 50-series.
- **RAM**: 32 GB for short shots at 2K, 64 GB or more for 4K. A clip that does not fit is run in overlapping windows of frames by itself, so a long shot is slower, not a crash.
- **Disk**: about 15 GB for the install, about 6.5 GB of model weights for the default set, up to 40 GB with every optional model.
- **[Git for Windows](https://git-scm.com/download/win)**: the installer needs it too, not only the clone. The default answers are fine.
- **Nuke** is optional: 11 or newer to open the script (tested on Nuke 16).
- **Gaussian splat** (the splat background) needs the `gsplat` wheel, which PyPI does not have for this torch/CUDA: download it from the [release](https://github.com/lettidude/LiveActionAOV/releases/latest) into `wheels\` and run `update.bat`, or build it with `scripts\build_gsplat_wheel.bat`. Every other pass works without it.

</details>

## Quick start

```powershell
# Windows (PowerShell or cmd.exe)
git clone https://github.com/lettidude/LiveActionAOV
cd LiveActionAOV
.\install.bat
```

```bash
# Linux / macOS
git clone https://github.com/lettidude/LiveActionAOV
cd LiveActionAOV
./install.sh
```

If `git clone` stops with a certificate error, an antivirus or a company proxy is checking your connection. Use `git -c http.sslBackend=schannel clone https://github.com/lettidude/LiveActionAOV` instead: Windows then does the certificate check. More in [docs/install.md](docs/install.md#antivirus-or-company-proxy).

The installer brings its own Python and `uv` (a fast package manager), checks your NVIDIA driver, and installs the CUDA build of torch. It downloads about 3.5 GB and shows nothing for a while: wait for **Installation complete**. If it stops, the reason is in `install.log`.

**Start the app: double-click `launch.bat`** in the `LiveActionAOV` folder. A black window opens first, then the app; leave the black window open.

For the commands below, close the installer's window and open a new one in the same folder: a window that was already open does not know `uv` yet.

```bash
uv run liveaov-gui      # the app, from a terminal (and on Linux)
uv run liveaov --help   # the command line
uv run liveaov doctor   # what this machine can run, and the settings to use
```

**One thing to do before the first run:** SAM 3 is a gated model on Hugging Face (Meta's terms, not ours). Accept the terms at [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3), create a token of the type "Read" at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), then double-click `login.bat` in the `LiveActionAOV` folder (Linux: `uv run liveaov login`) and paste it. Being logged in in the browser is not enough: this program needs its own login. The last line says whether SAM 3 is open for your account. Every other model except MoGe-3 (next note) downloads on its own the first time a pass needs it, then runs offline.

**New install? Download MoGe-3 before the first run too:** in the app, *Models > Models...*, pick MoGe-3 and download it (or `uv run liveaov models download moge3_vitl`). Microsoft moved the file on 11 December, so version 0.13.0 can't fetch it by itself during a run. If you already got a 404 error for it, [here is the way out](docs/install.md#moge-3-on-a-new-install). Installs that already have the model keep working. Its [licence changed too](#moge-3-changed-its-licence).

<details>
<summary>A 24 GB card or bigger, settings for your machine, updates, studios without internet</summary>

**Worth five more minutes on a 24 GB card or bigger:** `uv run liveaov setup-sam31` builds the environment for **SAM 3.1** (also gated: [huggingface.co/facebook/sam3.1](https://huggingface.co/facebook/sam3.1)). It tracks every person of a shot together, so two similar people keep their identity where SAM 3 can swap them. Once it is there the matte pass uses it by itself, and falls back to SAM 3 on a smaller card.

`liveaov doctor` reads the card and the RAM and proposes the settings: the proxy size, the detector, and whether a long clip will run in windows. The app shows the same line in the Output tab with a **Use suggested** button.

Updating later: `.\update.bat` or `./update.sh`. Studio machines with no internet: build one portable folder on a machine that is online and copy it, see [docs/install.md](docs/install.md#portable-build-for-studios-without-internet-tpn).

</details>

## Your first shot

1. **Drag your shots in.** Movies, TIFFs, EXRs, PNGs, all together.
2. **Check the colour.** Please don't skip this one: the models learned from normal pictures, so a flat log plate confuses them. The app makes a guess, you check it. If the picture looks right to you, it looks right to the models.
3. **Press *Use the recommended set*,** or tick the passes yourself.
4. **Say what to matte.** People, People + vehicles, or your own words. Not sure? Press *Suggest names*.
5. **Run.** Then open the `.comp.nk` in Nuke, or right-click the shot and press *Preview output*.

<p align="center">
  <img src="docs/img/suggest-names.gif" alt="Suggest names in the app: a small model proposes person, donkey, horse, sky, vest, shirt and hand for a shot of a man with a donkey; the check finds all of them except the horse, which turns grey" width="900">
</p>

<p align="center"><sub><i>Suggest names</i> looks at the shot and writes the list, on your own machine. Then it checks. Horse? No. The horse is not actually a horse.</sub></p>

<details>
<summary>The same steps with every detail</summary>

1. Drop a plate folder (or a movie) on the shot list, or press **Add shot...** and pick a frame, a movie or a folder. When a folder holds several sequences or movies, a short list asks which ones to import. The viewport shows what the models will see.
2. Press **Use the recommended set**, or tick the passes yourself. For paid work, read [the note on MoGe-3](#moge-3-changed-its-licence) first: it is part of this set. NormalCrafter asks for a free registration first (a note tells you once). Models for research only are hidden until you turn them on, and ask before each run.
3. In the **Masks** tab, say what to find by name (People, People + vehicles, or the default list) and add your own objects: a box or 2-6 clicks, preview the mask before you commit. Each object can have its own soft-edge engine and its own `matte.rgba` slot.
4. **Run**. Watch the log, or go for a coffee. The Output tab is one setting for every shot of the session; a single shot's frame range and crop live in **This shot**.
5. Right-click the shot, **Preview output**, and scrub every layer over the plate. Or open the `.comp.nk` in Nuke.

*Suggest names* is optional and runs in [Ollama](https://ollama.com/download), which you install yourself: [how to set it up](docs/install.md#suggest-names-optional).

LTX runs in **your own ComfyUI**, and its weights are not included: [what to install, step by step](docs/ltx-comfyui.md). Set the address in **Models > ComfyUI for LTX Alpha** and press **Test**: it checks the server, the nodes and the model files, and finds GGUF builds for smaller cards. Without it the mattes come from ViTMatte, the log says so, and the run carries on.

</details>

## The app

Shots on the left, the plate in the middle, passes, masks, colour and output on the right.

<p align="center">
  <img src="docs/img/gui-passes-tab.jpg" alt="The app: shot list on the left, the plate in the middle, the Passes tab on the right, grouped by what the comp needs, with the licence beside every model" width="900">
</p>

- Batches run on their own, and one bad shot does not stop the queue. If a pass fails, you lose that pass only.
- **Small graphics card?** Use a proxy: the files still come out at full size. The Output tab proposes the settings for your machine.
- **Forgot something?** *Start from* the version you have, and add the 3D background only.
- Every model shows its licence, so you know what you can use on a paid job.

<p align="center">
  <img src="docs/img/models-window.jpg" alt="The Models window: every model with its size, its licence, whether it is fine for commercial use, and whether it is installed" width="900">
</p>

Prefer scripts? `liveaov run-shot <plate> -p matte,depth,normals,flow,camera_pycolmap --out <folder>` does the same from a terminal or a farm.

### Where it lands

Next to your plate, as a new version every time. Nothing gets overwritten.

```
plates/sh020_v003/                   your plate, untouched
plates/sh020_v003_utility/v001/      one folder per run, never overwritten
    sh020_v001.comp.nk               open this in Nuke
    passes/                          the utility EXRs (+ a lossless Cryptomatte sidecar)
    camera/                          Camera2 .nk, .usda, .json, point cloud, COLMAP model
    splat/                           the Gaussian splat (.ply)
    logs/                            run log + sh020_v001.run_report.json
```

<details>
<summary>The run report, one root for every shot, proxy and delivery</summary>

The run report says, per pass, what ran, what fell back and why, timings, VRAM / RAM, verdicts and what needs a human to look at it ([docs/run-report.md](docs/run-report.md)).

Or pick one root for the whole session in the Output tab (`--out` on the command line). Proxy resolution and delivery format (lossless 32-bit, or 16-bit half at a fraction of the size) live in the same tab. At 4K the lossless 32-bit files are big, so check your disk space first.

</details>

## Pro version, in the works

**The Pro version is not in this download, and it is not out yet.** Everything else on this page is in the download, free under the [licence](#license).

The free version gives you the passes. Pro is the set of tools that use them: Nuke nodes that already know who is who, how far they are and how the camera moves, so you skip the setup and get to the shot.

**Clean-up.** Take out people and things that move through the shot. The clean plate comes back in your script, ready to comp. One click, and they're gone.

<p align="center">
  <img src="docs/img/pro-cleanup.gif" alt="Pro version, in the works: two men wading in a lake, then the same lake with nobody in it" width="900">
</p>

**A relight that also casts shadows.** Put the light on the picture or in a 3D view of the shot. It falls off with distance, and what is in front throws a shadow on what is behind.

<p align="center">
  <img src="docs/img/pro-relight.gif" alt="Pro version, in the works: a man with a helmet under a concrete ceiling, first the original shot, then relit: the moving light throws a shadow on the wall behind him" width="900">
</p>

**Tracking.** Pick a point, a box, four corners or an area that bends, on any frame, and get the track as normal Nuke nodes. Still work in progress, but already quite advanced.

<p align="center">
  <img src="docs/img/pro-tracking.gif" alt="Pro version, in the works: small track marks that stay on the face of a woman while she and the camera move" width="900">
</p>

**And the rest of the box:**

| Tool | What it does for you |
|---|---|
| **Fix a frame** | Draw an area on a still, say what to remove, replace or add, and a local AI model does it. Then the tracking makes it stick to the shot |
| **Camera check** | Goes through a camera frame by frame against the plate, also one that comes from a vendor, and lists the frames to redo |
| **Scene build** | Simple 3D geometry of the set, in metres, with a projection setup ready for your painting |
| **Steady passes** | Calms normals, position and depth over time, live in Nuke, nothing to bake |
| **Upscale** | Makes a plate, a clean plate or a generated still bigger, and can clean the noise |

**Planned next, not built yet:**

- **DaVinci Resolve.** For editors and colourists: send a clip from the timeline, get the mattes, the depth and the normals back next to it, without going through Nuke.
- **Run the passes from inside Nuke,** on whatever is above the node.

Everything runs on your own machine, like the free version. Some of the Pro tools use AI models too, and the same rule applies: the licence comes first.

**Tell me what you'd need.** [Open an issue](https://github.com/lettidude/LiveActionAOV/issues) or write to [LeonardoVFX@gmail.com](mailto:LeonardoVFX@gmail.com).

## Nuke plugin: UtilityRelight

The free relight node is in [`src/live_action_aov/plugins/nuke/UtilityRelight/`](src/live_action_aov/plugins/nuke/UtilityRelight/). It takes a sidecar EXR plus the plate and gives you live 3D light placement on the subject, with six layers (key, spec, rim, bounce, glow, fog) on the GPU via BlinkScript. Install: copy two files into `~/.nuke/`, register in `menu.py`, restart. Details in the [user guide](docs/user-guide.md#nuke-plugin--utilityrelight).

## Status

Version 0.13, in development since April 2026 and tested for months on real shots at 2K to 6K. What is solid: mattes, Cryptomatte, depth, normals, motion, the Nuke script, the camera on shots with parallax. What is still moving: the camera on fast handheld action, the splat background on shots with little parallax, the windows for long clips (new: whole-clip passes such as the tracker and the camera still need the RAM for the full clip), and the LTX setup. The [CHANGELOG](CHANGELOG.md) says what changed in each release; [issues](https://github.com/lettidude/LiveActionAOV/issues) are the place for bugs.

## Documentation

- [User guide](docs/user-guide.md): the command line, the app, the output folders, opening a run in Nuke
- [Install reference](docs/install.md): other GPUs, Apple Silicon, troubleshooting, the portable build for studios
- [LTX mattes: setting up your ComfyUI](docs/ltx-comfyui.md): the optional part, what to download and where it goes
- [The passes, closer](docs/passes.md): what each pass does and where it stops
- [The run report](docs/run-report.md): what it says about each pass
- [Cryptomatte](docs/cryptomatte.md) and [Gaussian splat](docs/gaussian_splat.md): how they work and their limits
- [Architecture](docs/architecture.md) and [developing plugins](docs/developing-plugins.md): for people adding a pass

## Compatibility

| Platform | GPU | Status |
|---|---|---|
| Windows 11 | NVIDIA RTX 20 / 30 / 40 / 50 series | **Main platform.** Developed on an RTX 5090, also run on 3090s and a 4060 (proxy mode). |
| Linux (Ubuntu 22.04+) | NVIDIA RTX 20 / 30 / 40 / 50 series | Expected to work via `install.sh` (same CUDA and `uv` path), not regularly tested. Bug reports welcome. |
| macOS (Apple Silicon) | M1 to M4 (MPS) | **Experimental, not yet tested on a real Mac.** Expected to run on the Apple GPU, in fp32 and slower than an NVIDIA card: depth (Depth Anything v2, Video Depth Anything), the matte refiners, motion; the camera solve, Cryptomatte and, for now, SAM 3 (which finds the objects for the mattes) on the CPU. Not on Mac yet: MoGe-3 (the default normals) and the default steady depth in metres, which takes its metres from MoGe-3; the Gaussian splat background, DepthCrafter, NormalCrafter, Marigold. `liveaov doctor --mac` lists every pass, and the app stops before a run that has a pass the Mac cannot do. |
| Any | AMD (ROCm) | Untested. |
| Any | CPU only | Not supported. |

Older NVIDIA cards (Pascal, Volta) and manual overrides: [docs/install.md](docs/install.md#alternate-gpu-configurations).

## Why these models

Every month there is a new model with an amazing demo. These are the ones I kept, and the licence is the first thing I read, before the demo. A great pass you can't use on a paid job is not much help.

Three questions, in this order:

1. **Can you use it on paid work?** The licences of the models the tool starts with say yes, except [MoGe-3 since December](#moge-3-changed-its-licence). Where there is a condition, like a revenue limit, the app tells you.
2. **Does it run on your own machine?** Your plates are not mine to send around.
3. **Does it hold on a moving shot?** One nice frame is easy. Comp needs all of them.

| For | The choice | Why this one |
|---|---|---|
| Finding the objects | **SAM 3.1**, or SAM 3 | You ask by name, "person" or "train", and it follows each one through the shot. Meta's licence allows paid work |
| Soft edges | **LTX-2.5 Alpha** | It is a video model, so it sees the movement: hair and motion blur come out soft. Free under USD 10M of yearly revenue |
| Soft edges, no ComfyUI | **ViTMatte** | Lighter, nothing extra to set up, code and weights free for paid work |
| Depth | **Video Depth Anything** + **MoGe-3** | The first keeps it steady over the shot, the second gives the metres ([its licence changed](#moge-3-changed-its-licence)). Only the Small Depth Anything models are used: the bigger ones are not for paid work |
| Normals, position | **MoGe-3** | The detail, in hair and faces. [Its licence changed in December](#moge-3-changed-its-licence) |
| Motion | **RAFT**, or **MegaFlow** | RAFT is solid and quick, MegaFlow is there for fast action. RAFT's code and weights are free for paid work. For MegaFlow, check with its authors first |
| Camera | **COLMAP** | Not AI: proper photogrammetry, trusted for years. The tool then checks the result for you |
| The set in 3D | **gsplat** | The Gaussian splat code with a licence that allows paid work. The original research code does not |
| Albedo | **Marigold V2** | The plate with the lighting taken out, and Apache-2.0. Big and slow, so it is optional: [see below](#albedo-with-marigold-v2-experimental) |
| Suggest names | **Qwen3.5 4B** | Small enough to run next to everything else, and Apache-2.0 |

**And the ones left out of the normal list.** DepthCrafter, Depth Pro, DSINE and MatAnyone are good work, but for research only. They are hidden until you ask for them, so nobody uses one on a client job by mistake.

The licence also travels with the picture: every EXR says which model made each layer, and under which terms. If production asks, the answer is in the file.

### Albedo with Marigold V2, experimental

Albedo is the colour of things without the light on them, a good start for a relight or a colour change. [Marigold V2](https://github.com/huawei-bayerlab/marigold-v2) makes it, and it can also give you a depth that looks through glass and water.

It is not in the recommended set, and I want to be clear why: it is a very big model, it works one frame at a time, so expect some flicker, and it needs its own install (about 70 GB) and a card with 24 GB. Try it on a few frames first. [How to set it up](docs/passes.md#albedo-experimental).

## Models, licences and thanks

LiveActionAOV is glue and comp sense on top of research that other people published openly. None of these models is ours, none ships inside the installer: each one is downloaded from its makers the first time a pass needs it, under its own licence. If the tool is useful to you, star and cite their work.

| Model | Used here for | Made by | Licence | Paid work (code and weights) |
|---|---|---|---|---|
| [SAM 3 / SAM 3.1](https://github.com/facebookresearch/sam3) | finding and tracking the objects | Meta AI (FAIR) | SAM License | yes (no military use; gated download) |
| [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B) | *Suggest names*, optional, in your [Ollama](https://github.com/ollama/ollama) (MIT) | Qwen team, Alibaba | Apache-2.0 | yes |
| [LTX-2.5](https://github.com/Lightricks/LTX-2) + alpha-gen IC-LoRA | soft mattes, in your ComfyUI | Lightricks | [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x) | yes under USD 10M of yearly revenue, a Lightricks licence above |
| [ViTMatte](https://github.com/hustvl/ViTMatte) | soft mattes without ComfyUI | HUST Vision Lab | MIT (code), Apache-2.0 (weights) | yes |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | guide for ViTMatte, portrait mattes | Peng Zheng and co-authors | MIT | yes |
| [MoGe-3](https://github.com/microsoft/MoGe) | depth in metres, normals, position | Microsoft Research | MIT (code), [CC BY-NC-SA 4.0](https://huggingface.co/microsoft/moge-3-vitl) (weights, since 11 December 2026) | the weights are non-commercial, [see below](#moge-3-changed-its-licence) |
| [DINOv2](https://github.com/facebookresearch/dinov2) | backbone of MoGe-3 and MegaFlow | Meta AI | Apache-2.0 | yes |
| [NormalCrafter](https://github.com/Binyr/NormalCrafter) | alternative normals, over the whole clip | Yanrui Bin and co-authors | labelled Apache-2.0 (weights), MIT (code); its base model, Stable Video Diffusion, follows the [Stability AI Community License](https://stability.ai/community-license) | yes under USD 1M of yearly revenue, after a free registration with Stability AI; a Stability AI licence above |
| [Marigold V2](https://github.com/huawei-bayerlab/marigold-v2) | albedo, and depth through glass and water; optional, experimental | Huawei Bayer Lab, EPFL, University of Bologna | Apache-2.0, also its base model, [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) (Alibaba) | yes |
| [RAFT](https://github.com/princeton-vl/RAFT) | motion vectors | Princeton Vision & Learning Lab | BSD-3-Clause | yes |
| [MegaFlow](https://github.com/cvg/megaflow) | motion on fast action | ETH Zurich, Computer Vision and Geometry Lab | Apache-2.0 (as labelled by its authors) | check with the authors |
| [COLMAP](https://github.com/colmap/colmap) / pycolmap | camera track | Johannes Schönberger and contributors, ETH Zurich and UNC Chapel Hill | BSD-3-Clause | yes |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | splat background | the nerfstudio project | Apache-2.0 | yes |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) | the default depth (Video Depth Anything, with the metres from MoGe-3), and a per-frame one | the Depth Anything team (HKU, ByteDance) | Apache-2.0 for the **Small** models, the only ones the tool loads | yes |
| [Cryptomatte](https://github.com/Psyop/Cryptomatte) | the ID matte format | Psyop | BSD-3-Clause | yes |
| [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) | alternative matte engine | Shanchuan Lin and co-authors, ByteDance | GPL-3.0 | the mattes yes; the model is fetched from its repository and must not be shipped inside a closed bundle |

**Training data is a separate question.** The licences in this table cover the code and the model weights, not the data a model was trained on. That data can have its own terms, and not every maker says what they used. If your client asks about it, check the model's own page or paper before you start.

Powered by Stability AI (NormalCrafter). A copy of the Stability AI Community License and its notice ship with the app, in [`src/live_action_aov/licences/stability_ai_community/`](src/live_action_aov/licences/stability_ai_community/).

For research only, not for paid work: [DSINE](https://github.com/baegwangbin/DSINE) (Imperial College London), [DepthCrafter](https://github.com/Tencent/DepthCrafter) (Tencent), [Depth Pro](https://github.com/apple/ml-depth-pro) (Apple ML Research licence for the weights), [MatAnyone](https://github.com/pq-yang/MatAnyone) (NTU S-Lab). The app hides them until you turn on *Show research-only models* in the Models window; on the command line add `--allow-noncommercial`.

Under the hood: [OpenImageIO](https://github.com/AcademySoftwareFoundation/OpenImageIO), [OpenColorIO](https://github.com/AcademySoftwareFoundation/OpenColorIO) and OpenEXR from the Academy Software Foundation, PyTorch, Hugging Face `transformers`, Qt for Python, `uv`, [OpenCV](https://github.com/opencv/opencv-python) and the LGPL-2.1 FFmpeg builds that come with Qt for Python and OpenCV (they decode movie plates), and [ComfyUI](https://github.com/comfyanonymous/ComfyUI), which runs LTX as your own separate server.

Licences change. This table was checked against each repository on 12 November 2026 (Stability AI's terms on 24 December 2026, Marigold V2 on 29 December 2026, MoGe-3 on 30 December 2026); the terms in the model's own repository are the ones that count, and every sidecar EXR records which model and licence made each layer.

### MoGe-3 changed its licence

On 11 December 2026 Microsoft put the MoGe-3 weights under [CC BY-NC-SA 4.0](https://huggingface.co/microsoft/moge-3-vitl), which is non-commercial. The code is still MIT. The copy that version 0.13.0 points to was published earlier, with an MIT label, and the app and the EXRs of 0.13.0 still say MIT. For paid work, check with Microsoft first, or run without it.

MoGe-3 is in the recommended set: it makes the normals and the metres of the default depth, and the camera can fall back on it. To run without it:

| | In the app | What you lose |
|---|---|---|
| Depth and position | *Video Depth Anything* with **Real metres** off, or *Depth Anything v2* | The metres: `Z` and `P` only say near and far, with no unit |
| Normals | *NormalCrafter* (its own [terms](#models-licences-and-thanks), and a big card), or Off | Some fine detail with NormalCrafter |
| Camera | Under **Advanced**, untick *Camera: solve from depth when SfM fails* | The second try on shots where the normal solve fails, like fast handheld action |

On the command line: `--depth-backend video_depth_anything`, `--normals-backend normalcrafter` or no `normals` in `--passes`, and `--set camera_pycolmap.pnp_fallback=false`.

## License

LiveActionAOV is released under the [Business Source License 1.1](LICENSE):

- **Free** for individuals and freelancers working on their own, for companies and studios with fewer than 10 people, and for any non-commercial use (education, research, personal projects).
- **Companies and studios of 10 or more people** need a one-off commercial licence per major version: see [COMMERCIAL.md](COMMERCIAL.md) and ask for a quote.
- Each version becomes **Apache-2.0** four years after its release. Code published before 30 October 2026 stays MIT.
- Not covered: reselling it, or offering it as a hosted service.

The AI models it downloads keep their own licences, listed in [Models, licences and thanks](#models-licences-and-thanks): the defaults allow paid work except [MoGe-3](#moge-3-changed-its-licence), LTX-2.5 is free for organisations under USD 10M of revenue, NormalCrafter for those under USD 1M after a free registration, and the research-only models are not for client work. Every sidecar EXR carries a `liveActionAOV/<pass>/license` stamp and a `liveActionAOV/matte/commercial` flag so downstream QC can audit what is shippable.

## Author

**Leonardo Paolini**, VFX supervisor and 2D compositing supervisor. Framestore, MPC and others in London, now in Tenerife, building tools for comp.

- Email: [LeonardoVFX@gmail.com](mailto:LeonardoVFX@gmail.com) (licences and questions)
- GitHub: [@lettidude](https://github.com/lettidude) | LinkedIn: [leonardopaolinivfx](https://www.linkedin.com/in/leonardopaolinivfx/) | IMDb: [Leonardo Paolini](https://www.imdb.com/name/nm5886055/) | YouTube: [@Leonardo_VFX](https://www.youtube.com/channel/UCZDR5tThQwo9OVVu-NmODbA)

Developed with [Claude](https://claude.com/) (Anthropic). Test plates from the [ActionVFX practice footage library](https://www.actionvfx.com/collections/free-vfx/category), used under their licence, from a short film of mine, and one crowd clip from Pexels.
