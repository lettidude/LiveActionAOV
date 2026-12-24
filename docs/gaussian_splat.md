# Camera track + Gaussian splat

Two passes in the **Camera** category of the Passes tab:

| Pass | What you get | Needs |
|---|---|---|
| Camera track (`camera_pycolmap`) | `camera/<shot>_v###.camera.nk` (Nuke Camera2), `.camera.usda` (the same camera and the point cloud for Houdini, Maya, Blender, Unreal), `.camera.json`, `.cloud.obj` + `.cloud.png` (the point cloud Nuke shows), `.points.ply`, `_colmap/` | nothing extra (pycolmap is in the normal install) |
| Gaussian splat (`splat_gsplat`) | EXR layer `splat` = the splat background (`splat.R/G/B`), coverage (`splat.A`), depth (`splat.Z`) + `splat/<shot>_v###.splat.ply` | the **gsplat wheel** (below), an NVIDIA GPU |

Ticking *Gaussian splat* also runs the camera track (the splat is trained on
that solve). Turn **Matte** on in the same job and every SAM 3 object
(people, cars...) is masked out of BOTH the camera features and the splat
training — so `splat.rgb` is the scene *without* them: the background, built
from the frames where the camera saw behind them. It is softer than the plate: a base for a
patch, not a finished clean plate.

Scenery that stands still (trees, buildings, walls, doors...) gets its mask and Cryptomatte ID but stays
in the camera solve and in the background when you run from the app. On the command line that is the
param `keep_labels: auto` of `camera_pycolmap` and `splat_gsplat`; empty, the default there, cuts out
every tracked object. Sky, water and anything you draw by hand are always cut out.

## Installing gsplat (one time)

gsplat contains CUDA kernels. Its own prebuilt Windows wheels stop at
torch 2.4 / CUDA 12.4 and do not run on RTX 50xx; LiveActionAOV uses
torch 2.11 / CUDA 12.8. So the tool installs gsplat from a wheel built for
*its* torch, kept in the `wheels\` folder. `install.bat` / `update.bat`
re-install every wheel in `wheels\` after syncing dependencies.

**Option A — download (no compilers needed).** Get
`gsplat-1.5.3-cp311-cp311-win_amd64.whl` from the
[GitHub Releases](https://github.com/lettidude/LiveActionAOV/releases) page
of your LiveActionAOV version, put it in `wheels\`, run `update.bat`.
That wheel is built for every NVIDIA architecture from RTX 20xx (Turing)
to RTX 50xx (Blackwell), plus PTX for newer cards — it is not tied to the
machine that built it, only to Windows + this tool's Python 3.11 / torch.

**Option B — build it yourself.** Needs, on the build machine only:
- NVIDIA CUDA Toolkit **12.8** (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8`)
- Visual Studio **2022** Build Tools, workload "Desktop development with C++"
- git

Then:

```bat
scripts\build_gsplat_wheel.bat
```

It clones gsplat v1.5.3 into `.build\`, compiles the all-architecture wheel
into `wheels\` (30-60 min; `set TORCH_CUDA_ARCH_LIST=12.0` first for a
~10 min build that only runs on RTX 50xx) and installs it.

**Linux.** `uv pip install --no-build-isolation gsplat==1.5.3` inside the
tool's venv compiles it with the system CUDA toolkit (12.8 to match torch).

Check: `.venv\Scripts\python.exe -c "from gsplat.cuda._backend import _C; print(_C is not None)"`.

## Checking the result

**Preview output** (button, or right-click a shot) summarises both solves: how many frames the
camera solved, its reprojection error, and the splat's quality on frames it was not trained on.
`scripts/nuke_check_camera.py` checks a camera inside Nuke by projecting the solved points through it.

## Looking at the splat in 3D

`splat/<shot>_v###.splat.ply` is a standard 3D Gaussian Splatting PLY, in the same Y-up world as
the exported camera, so any tool that reads 3DGS PLY can fly around it:

- **SuperSplat** (PlayCanvas, free): open the editor in a browser and drop the `.ply` on it. The
  quickest look; for client plates prefer a tool installed on your machine.
- **Blender** with a Gaussian-splat add-on (for example KIRI Engine's *3DGS Render*): import the
  `.ply`, then import the camera to look through the shot camera.
- **Nuke 17** and newer read Gaussian splats in the 3D system, next to the `Camera2` and the point
  cloud this tool writes. In Nuke 16 and older use the `splat` EXR layer, already rendered through
  the shot camera.

Away from the path the camera took, the splat falls apart: it only knows what the plate saw.

## Limits (read before trusting a splat background)

- It only reconstructs what the plate saw. Anything never revealed (behind
  a person who never moves out of the way, outside the camera move) is
  empty or smeared: check `splat.A` and the plate before using a patch.
- Objects that move but are not masked fade out if they are absent in most
  frames, leaving a faint smear.
- Needs parallax: locked-off and nodal-pan shots cannot be solved.
- Units are arbitrary (same as the camera); `splat.Z` is camera-space depth
  in those units, 0 where `splat.A` = 0.
- One camera per shot; lens distortion is not modelled (pinhole).
