# User Guide

*Short on purpose: the README covers the first run; this page is the reference for the command line, the output folders and Nuke.*

## Installation

See the top-level `README.md` for installation via `install.sh` / `install.bat`.

## CLI

```bash
liveaov --help
liveaov --version
liveaov plugins list
liveaov run-shot <folder> --out <root> --passes noop   # smoke test
liveaov inspect <sidecar.exr>                 # structural QC of a sidecar
```

`liveaov run-shot --help` lists every option (passes, backends, output root, proxy, colourspace).
`liveaov doctor [plate folder]` checks the machine (card, RAM, SAM 3.1, ComfyUI + LTX, gsplat) and
proposes the settings for that plate; `run-shot --proxy auto` takes the proposed proxy size
(`--proxy 1920` sets one). A clip that does not fit the free RAM is run in overlapping windows of
frames by itself (`--window auto`, the default; a number forces the window, `off` never cuts).
Part of a shot only: `--first 1010 --last 1060` (frames) and `--crop x,y,w,h` (one box of the
plate, pixels from the top-left). Studio file names: `--naming "{shot}_{pass}_{version}.{frame}.{ext}"`,
see [File naming](#file-naming).

### `liveaov inspect` — sidecar QC at the terminal

After `run-shot` writes its sidecars, `inspect` is the fast structural
check before you reach for Nuke. It answers: *did the pipeline produce
the right channels, metadata, and hero slots?*

```text
$ liveaov inspect out/plate/v001/passes/plate_v001.utility.0010.exr
File: out/plate/v001/passes/plate_v001.utility.0010.exr
Resolution: 1920 x 1080
Channels (11):
  canonical:
    motion.x              [-12.340, 11.070]  mean=0.034
    motion.y              [ -8.910,  9.220]  mean=-0.012
    flow.confidence       [  0.000,  1.000]  mean=0.873
  matte:
    matte.r               [  0.000,  1.000]  mean=0.142
    matte.g               [  0.000,  0.000]  mean=0.000
    matte.b               [  0.000,  0.000]  mean=0.000
    matte.a               [  0.000,  0.000]  mean=0.000
  mask:
    mask.person           [  0.000,  1.000]  mean=0.148
    mask.vehicle          [  0.000,  0.980]  mean=0.031

liveaov metadata:
  matte/commercial       = "true"
  matte/detector         = "sam3_matte"
  matte/refiner          = "vitmatte_refiner"
  matte/concepts         = "person,vehicle"
  matte/hero_r/label     = "person"
  matte/hero_r/track_id  = 3
  matte/hero_r/score     = 0.91
  matte/hero_r/crypto_name = "person_3"
  matte/hero_r/crypto_id   = "1d4f3b2a"
  matte/hero_r/mean_area   = 0.104

Heroes (1 of 4 slots filled):
  matte.r = person (track 3, score 0.91)
  matte.g = (empty)
  matte.b = (empty)
  matte.a = (empty)
```

- Matte/mask channels outside `[0, 1]` (± tolerance) are flagged `⚠`,
  so regressions jump out visually.
- Pass `--json` for a machine-parseable document with the pinned key
  set `{file, resolution, channels, metadata, heroes}`. Useful for
  batch stress runs that compare many sidecars at once.
- Pixel-level QC (edge quality, temporal flicker) still belongs in
  Nuke — `inspect` is the plumbing check that comes before that.

## GUI

```bash
liveaov-gui
```

**Workflow:**

1. **Load plates** — drag plate folders, frames or movies onto the shot list, or press **Add shot...** (the browser shows the files: pick a frame, a movie, or *Use this folder*). Each shot auto-detects its colourspace and seeds exposure.
   - **Plates:** EXR, PNG, JPG and TIFF sequences (8, 16 or 32 bits; the frame number ends the name: `shot.1001.png`), and movies (`.mov`, `.mp4`, `.mxf` and other common containers).
   - **A folder with several things in it** (a sequence and its QuickTime preview, several shots): a list shows every sequence (frame range, resolution, format) and every movie; tick what to import, each becomes a shot. A movie that looks like the preview of a sequence next to it starts unticked. Folders written by LiveActionAOV itself are never offered. When there is only one plate, it imports straight away.
   - **Movies** are converted once to a 16-bit PNG sequence in the shot's output folder (`<movie name>_utility/source/`, frames from 1001), then the run is the same as for any plate. Importing the same movie again reuses those frames. The movie's timecode and frame rate are kept in the frames and in the output headers. The range (full or video) and the colour matrix follow the movie's tags; without tags it is read as video range, BT.709 for HD and larger, BT.601 below. The log and `<name>.movie.json` say what was found and used. 10-bit and deeper movies keep their bit depth. Alpha is not read. Movies converted by an earlier build are converted again into `source_v002/` when you import them; the old frames stay where they are.
   - **Colour:** PNG / JPG / TIFF and movies are never converted on import. Their colourspace is a guess (sRGB for stills, the movie's own colour tags for a movie, or the Sony camera's `...M01.XML` next to it when there are none) shown in the **Colour** tab, where you check it against the picture and override it.
   - **Auto colourspace (EXR):** a tag in the file or the camera's metadata decides. When the file says nothing, a colourspace in the file or folder name (ACEScg, ACES2065-1, a camera log) is taken as a guess. The menu in the **Colour** tab shows what Auto found and where; a guess is amber and has a question mark. When the name fits more than one (just `ACES`), Auto does not pick: choose it there, or answer the question at Run. Choosing one measures the auto exposure again, never an exposure you set yourself. The command line does not use the name; it logs a warning when it disagrees.
2. **Passes tab** — pick a model per category. For matte, choose a backend:
   - **Default engine: Auto (recommended)** - LTX Alpha on the whole frame in your ComfyUI ([how to set it up](ltx-comfyui.md)), else ViTMatte. LTX-2.5 with the alpha-gen IC-LoRA runs once on the whole frame and each tracked object takes the foreground nearest to it: one run whatever the number of objects, hair and motion blur kept, props and untracked people in `foreground.a`. When LTX leaves out the main person on a part of the shot, that part is run once more (one or two minutes); if it still does not find them, the shot gets a flag (⚑) that says on which frames the matte is simpler. The **ComfyUI light** in the status bar says whether it is ready; when it is not, a banner and a question at Run let you start it (choose the launcher once in Models > ComfyUI for LTX Alpha > *Start it with*) or use ViTMatte. The detector is **Auto** too (Advanced): SAM 3.1 when installed (`liveaov setup-sam31`) and the card has the memory, else SAM 3.
   - **ViTMatte + BiRefNet guide** (no ComfyUI needed) — SAM 3 finds the object, BiRefNet says where it is sure, ViTMatte resolves every unsure pixel (hair, motion blur, a sloppy SAM edge). Works on people and on objects BiRefNet does not understand (it is ignored there). MIT code, Apache-2.0 / MIT weights, commercial-safe.
   - **Green / blue screen** (Chroma key) is the second entry; the other engines (BiRefNet Portrait / Matting / General, RVM) are under **Advanced** in the same menu.
   - **Depth:** *Video Depth Anything* is the steadier one, with **Real metres** under it (on by default; off gives near / far only, with no unit). *MoGe-3* is sharper and works frame by frame.
   - **Camera:** *Camera + point cloud* gives the solved camera and a point cloud for Nuke; *Camera + point cloud + 3D background* gives the same plus the Gaussian splat of the set.
   - **Normals:** *MoGe-3* is the default. *NormalCrafter* works on the whole clip and wants a big card (32 GB class; it has not been tested on smaller ones). For paid work it asks for a free registration with Stability AI, and a note explains it the first time. **Steady normals** (on by default, saved sessions keep theirs) blends each frame with its neighbours, following the motion, to calm small wobble in the per-frame normals; stronger flicker can stay. It needs Motion and turns it on; untick it for the normals frame by frame.
   - **Motion:** *RAFT* is the default. To match motion rendered with 0.12 or earlier, run it from the command line with `--set flow.inference_resolution=520`.
   - **licence OK** beside a pass is about commercial use only, not about being installed. **terms** means paid work is fine on the conditions written under the pass. **research only** (hidden until you turn it on in the Models window) means research, not paid work. While a pass is not installed or not downloaded that mark shows instead, with the licence in its tooltip.
   - A pass marked **not installed** needs something this machine does not have; hover for what to do. Run asks whether to go on without it.
   - SAM finds only the names you list (Masks tab, *Found by name*); an empty field means the default list shown there. The field takes comma-separated concepts (e.g. `person, red car`) driving both the matte and the Cryptomatte.
   - **Whole + parts**: list a whole and its parts together (`person, hair, jacket, trousers`). `mask.person` stays the full body; `mask.hair`, `mask.jacket`, ... are cut from the person's matte, so they share its outer edge (hair strands included), add up to it exactly and never leave it. Parts are recognised by name (clothing, body and vehicle parts) when they sit inside a bigger object; a person inside a car stays a separate object.
   - Not sure what to list? *Suggest names* (Masks tab, optional) looks at the shot and proposes names, with how many of a few frames SAM finds each one on. Ticked names are in the field, grey ones were not found; tick or untick as you like. Setup: `docs/install.md`, *Suggest names*. On the command line: `liveaov suggest-names <folder>`.
   - Multi-word concepts become channel-safe names: `brick wall` -> `mask.brick_wall`.
   - **Small objects** (Auto / Max / Off) — finds small and distant people that a search on the whole frame misses on a big plate. **Auto** (default) is right for most shots, **Max** is for crowds and far people, **Off** searches the whole frame only. A person walking across the frame keeps one ID. Small objects keep SAM's edge (anti-aliased, no edge refine) and each gets its own Cryptomatte ID; a click on a small subject is handled the same way. With a **proxy** set (Output tab), the search for objects still reads the original plate, so a proxy run finds the same small people as the full-res run. With the **SAM 3.1** detector, **Max** looks on several frames instead of tiles and joins the pieces of each person into one track (slower). On a dense crowd at HD size, if that run is very slow or runs out of memory, set `sam31_work_size_above: 1024` for the shot.
   - **Crowd mode** (off by default, this shot only) — for a dense crowd of small people where you need one Cryptomatte ID per person. SAM 3.1 also tracks zoomed tiles of the frame, which reaches people the whole-frame search never sees. **It is slow**: expect the matte step to take many times longer, and it wants a big card (32 GB class). Switch it on only for crowd shots; it is not part of **Max** and not copied by "Apply passes to all shots". Big people crossing a tile border stay one ID. The run report gives the number of tiles and sessions, how many sessions were full (hit their object cap: people may still be missing there, see `sam31_tile_max_objects` / `sam31_tile_split: dense`), how many were skipped, the time and the GPU peak. CLI: `liveaov run-shot ... --crowd`.
   - **Hero slots** (`matte.r/g/b/a`): set `hero_order: coverage` on the SAM matte to fill them biggest subject first, or pin a hero with `heroes` (`{"name": "person_3", "slot": "r"}` with the Cryptomatte name from the run report, or `{"box": [x1, y1, x2, y2], "frame": 1040, "slot": "g"}`). The run report (`extra.slots`) and the EXR header (`matte/hero_<slot>/crypto_name`) say which Cryptomatte object each slot holds. On a crowd, `crowd_cap: N` keeps the N biggest objects.
3. **Masks tab (interactive click-to-mask, optional)** — seed an object directly in the viewport:
   - **Drag a box** around it (often the strongest single prompt), and/or **left-click = include**, **right-click = exclude**.
   - The **preview** runs by itself after every click or box (the *Auto* button; first use loads the model, then it is quick) and overlays the soft matte in the viewer, so you see what is being matted before the full run. *Undo point* and *Clear points* update it too. *made with* picks the engine: the run engine, ViTMatte, BiRefNet, or *SAM only* for the hard mask. LTX Alpha runs at submit: its preview is ViTMatte.
   - **Engine** (beside the object list) sets this object's own soft-edge engine; picking one re-previews the object with it straight away, and the submit uses the same engine. Default = the run engine from the Passes tab.
   - **Fewer inputs work better** — a box or 2–6 points beats dozens; SAM collapses under too many point constraints.
   - At submit, each object propagates across the shot into a `mask.<name>` channel + a named **Cryptomatte ID**.

   <img src="img/gui-masks-tab.png" alt="Masks tab: what to find by name, Suggest names with how many frames SAM finds each one on, and your own objects" width="900">

4. **Output tab** — one setting for every shot of the session: where the versions go (next to the plate, or one **root**; remembered between sessions), the **proxy** size with the settings proposed for this machine (*Use suggested*), the EXR delivery, the **layout** (one multi-layer EXR, one Read in Nuke; or one EXR per pass in subfolders `passes/depth/`, `passes/matte/` ...) and the **file naming** template, see [File naming](#file-naming). Every run is a new version, see [Output folders](#output-folders). A clip that does not fit the free RAM is run in windows of frames by itself.

   <img src="img/gui-output-tab.png" alt="Output tab: one setting for every shot, with the settings proposed for this machine" width="900">

5. **This shot tab** — optional, for the selected shot alone: the **frames** to process (in / out inside the plate, *Whole plate* resets), a **crop** (press *Draw in viewer*, drag a box on the image: passes run on that box only, the EXRs keep the full plate as display window with the box as data window, so Nuke places them; the camera track and the Gaussian splat need the whole frame and refuse a crop) and the shot's **folder name**.
6. **Run** — runs the pipeline; a log panel shows progress. If one pass fails the others still run. **Skip** (next to Cancel) leaves out the running step or shot, or puts the shot at the end of the batch. After *Skip this shot* or Cancel only files already written stay: to keep what is done, skip the step. When something did not run as asked (another engine used, a pass failed or skipped) a notice at the end lists it with the reason, and the shot is marked in the list.

   In the viewer, **Play** (or the space bar) loops over the shot, or over the frames chosen in *This shot*. The first time round goes as fast as the frames can be read.
7. **Preview output** (button, or right-click a shot) — look at what the last run made without Nuke: pick a version and a layer (each mask, depth, normals, motion, the splat background ...), scrub or **Play** (space bar) the frames, show a mask over the plate. Depth and motion keep one display range while they play, so flicker is the pass and not the display. Camera and splat solves are summarised (frames solved, reprojection error, PSNR). Right-click also opens the output / plate folder and the comp in Nuke.

## Output folders

```text
<root>/<shot>/v001/
    <shot>_v001.comp.nk                       <- open this in Nuke
    passes/<shot>_v001.utility.####.exr      (per-pass layout: passes/<pass>/<shot>_v001.<pass>.####.exr)
    passes/<shot>_v001.crypto.####.exr       (lossy delivery only: Cryptomatte kept lossless)
    passes/tracker/<shot>_v001.tracker.####.exr  (Tracker proxy only, see below)
    camera/<shot>_v001.camera.nk  .camera.usda  .camera.json  .cloud.obj  .cloud.png  .points.obj  .points.ply  _colmap/
    splat/<shot>_v001.splat.ply  .splat.json
    head/<shot>_v001.head.usdc  .head_camera.nk  .head.json  obj/<shot>_v001.head.####.obj
    logs/submit_<date>_<shot>.log
<root>/<shot>/v002/ ...                      <- the next run; v001 is never touched
```

Old versions are never deleted by the tool: remove them by hand when you no longer need them. The CLI works the same way (`--out <root>` is required).

**Sessions** autosave continuously — after a crash, the next launch offers a one-click restore. Use **File → Save / Open session** (`*.laov.json`) for explicit project files; the whole prep round-trips (shots, colour, models, concepts, click points, output routing).

### Add the 3D background to a run you already have

When the shot has a finished run, the Passes tab shows **Start from**. Pick a version and the next run
makes the 3D background only, with the camera and the mattes of that version. It gets its own `v###`; the
earlier one is not touched. The new comp script reads both, so keep the version folders next to each other
(the whole shot folder can move).

On the command line:

```bash
liveaov run-shot path/to/plate --passes splat_gsplat --add-to v003     # or: latest
```

The frames, proxy and colour are those of the earlier run. If the shot is set to something else, or the
plate files have changed, the app says what differs before it starts. It reads the run report of the earlier
run, so runs made with 0.12 or earlier do not work. When a run does not say something the background needs,
the app names it and asks for a new run.

### On a small card: run the mattes on their own

It is much faster in two runs than in one:

1. Tick motion, depth and normals. Leave **Matte**, **Cryptomatte** and **Camera** off. Press Run.
2. Close the app and open it again; it offers your session back. Tick only **Matte** (and **Cryptomatte**),
   and press Run.

The second run is a normal new version: the first one is not touched. Each version has its own comp script,
so open one and bring in the EXRs of the other with a Read. *Start from* is not for this: it only adds the
3D background.

**Need the camera too?** Tick it in the second run, with the mattes: it uses them to mask out what moves, and
the app cannot take them from another version. Without a depth pass in that run the point cloud is the simple one,
only the points of the solve.

On the command line:

```bash
liveaov run-shot path/to/plate --passes flow,depth,normals --out path/to/output
liveaov run-shot path/to/plate --passes matte --out path/to/output
```

### File naming

Studios have their own conventions, so every file of a run is named from **one template**
(Output tab → File naming, or `--naming`). Tokens:

| Token | Value |
|---|---|
| `{shot}` | the shot name (the plate folder name unless renamed) |
| `{plate}` | the plate folder name |
| `{version}` | the run's version folder, `v001` |
| `{pass}` | what the file holds: `utility`, `crypto`, a pass group in the per-pass layout (`depth`, `matte` ...), `camera`, `points`, `splat`, `comp` |
| `{frame}` | the frame number, padded like the plate |
| `{ext}` | the extension |

Default `{shot}_{version}.{pass}.{frame}.{ext}` gives the tree above. `{shot}_{pass}_{version}.{frame}.{ext}`
gives `SH010_utility_v001.1001.exr`, `SH010_camera_v001.nk`, `SH010_comp_v001.nk`: files without a frame
drop `{frame}` and the separator before it. `{pass}`, `{frame}` and `{ext}` are required; the folders
(`passes/`, `camera/`, `splat/`, `head/`, `v###`) do not change.

### Anamorphic plates

The pixel aspect comes from the EXR header (Colour tab → *Pixel aspect* overrides it). With
**Run the passes de-squeezed** ticked (Colour tab, per shot; CLI `--desqueeze`), the models see the
plate with square pixels and every pass is written back at the plate's own size and pixel aspect
(on by default; untick it, or `--no-desqueeze`, to run on the plate's own pixels):
Cryptomatte IDs are never blended, normals stay unit length, and motion vectors are in plate
pixels. No effect on square pixels. A run with a camera track or a Gaussian splat keeps the plate
as it is (the log says so).

### Head track

Off by default. **Passes tab > Head** fits a 3D head to the actor (Google GNM, Apache-2.0) and
writes it as passes and as geometry. It needs its own environment and models once: see
[install](install.md#head-track-optional-cpu). It is slow and runs on the CPU, so the graphics card
is free for something else. *Head track, hard shots* uses a bigger landmark model: slower again, for motion blur
or a face that is often covered.

| Channel | What it is |
|---|---|
| `head.alpha` | the head's matte, held inside the run's person matte (`mask.person`), so an object in front of the head stays out of it; the actor's own hair and hands stay in. Run it together with a matte: alone, it is the whole head shape |
| `head_N.x/y/z` | normals in camera space, the same convention as `N`: +X right, +Y up, +Z toward the camera, unit length |
| `head.Z` | distance along the lens axis in metres, 0 where there is no head |
| `head_uv.x/y` | texture coordinates of the head, UDIM tiles 1001 to 1007 |

`head/` holds the same head as an animated mesh: `.head.usdc` (one file, with its camera) and an OBJ
sequence. Both are in **camera space** in metres: load them with the camera next to them
(`.head_camera.nk`) and they sit on the plate, no camera track needed. In Nuke's 3D system from
version 14 on, use GeoImport on the `.usdc`; ReadGeo reads the OBJ sequence.

- **One head per shot.** With several people, crop the shot around the one you want.
- **Look at the frames in the run report.** Under `head_track` it lists the frames where the face was
  hidden, blurred or moving fast. The passes are written there too: check them before using them.
  `.head.json` has a confidence for every frame.

### For trackers: flow error and the tracker proxy

- **Flow error** (CLI `--flow-fb-error`, flow pass param `fb_residual`; on with the tracker proxy in
  the app): the flow pass also writes `motion_fb.x/y` and `back_fb.x/y`, the forward-backward error
  of `motion` and `back` as a vector in plate pixels. 0 = the two directions agree; the length of the
  vector is the error in pixels (large where something is occluded or the flow is unreliable).
  `flow.confidence` / `flow.occlusion` are unchanged.
- **Tracker proxy** (Output tab → *Tracker proxy*, CLI `--tracker-proxy`): a quarter-size EXR per
  frame in `passes/tracker/` with `motion.x/y`, `back.x/y`, `flow.confidence`, the flow error,
  `Z` and every `mask.*` / `matte.*` channel, so a tracker does not decode the full utility EXR.
  Vectors stay in plate pixels (read the proxy at `x * scale`, get plate pixels back); `Z` is a
  real sample, never an average of foreground and background. Header: `liveaov/tracker_proxy/scale_x`,
  `scale_y`, `source_size`.

## Opening a run in Nuke — `<shot>_v###.comp.nk`

Every run writes `<shot>_v###.comp.nk` at the top of its version folder. Open it (or File → Import Script) and everything is already wired:

| Backdrop | What is in it |
|---|---|
| PLATE | the original plate Read, in the colourspace of the shot |
| all passes / one per pass | the utility Read(s), `raw` (data, no colour conversion), and one labelled Shuffle2 per pass: every mask on its own, an "every mask" matte, depth / normals / position / flow to RGB, mattes and the splat background to RGBA |
| camera | the solved Camera2, the point cloud (ReadGeo2 of `camera/<shot>_v###.cloud.obj`, coloured by `.cloud.png`) in a Scene, and a ScanlineRender over the plate: drop Cards on the points to check the track; `Track_check_half` shows the cloud at 50% over the plate, the quickest way to see whether the track sticks. With a depth pass in the run the cloud is the set itself, dense and in the plate's colours (lifted on dark plates), without the masked objects; without depth it is the solve's feature points |
| head / head_track 3D | with a head track: its matte, depth, normals (with the matte in alpha, ready for a relight) and texture coordinates; and the mesh as a wireframe over the plate, through its own camera |
| example | with a splat and masks: a Keymix that replaces every masked object with the splat background (watch `splat.alpha`: areas the camera never saw are empty) |

Paths are relative to the script, so a whole version folder can be copied to another machine. In Nuke our `mask.*` layer is called `mask_extra.*` (Nuke reserves `mask`); the script already uses the Nuke names. Use this script rather than a Read made by hand: a hand-made Read shows a mask only once you go to a frame where its object is in the picture.

Nuke caps a script at **1023 channels in total** (every layer of every Read). One Read with 600 masks, 600 Shuffles and the every-mask matte loads and checks fine in Nuke 16; keep a run (plus whatever else is in your script) under ~1000 channels.

The camera's GOOD / WEAK / FAILED verdict is for the whole shot. `camera/<shot>_v###.camera.json` also has it frame by
frame under `quality.frames`, keyed by plate frame: `heldout_median_px` (the error of points the camera was not fitted
to, at plate resolution; `null` where the frame could not be tested), `n_points` and `ok` (`false` where the camera has
no pose or too few points to test). Sort by `heldout_median_px` to find the frames to look at first.

The Gaussian splat itself (`splat/<shot>_v###.splat.ply`) is for splat-capable tools; in Nuke 16 use the `splat` EXR layer (background, coverage, depth), which is already rendered through the shot camera.

## Nuke plugin — UtilityRelight

A companion Nuke node ships with this repo at
`src/live_action_aov/plugins/nuke/UtilityRelight/`. It consumes a
sidecar EXR and a beauty plate and gives the comp artist live 3D
light placement on the subject — six layered light contributions
(key, spec, rim, bounce, glow, fog) computed on the GPU via
BlinkScript.

### Install

1. Copy these two files into your `~/.nuke/` directory (directly,
   NOT in subfolders — Nuke loads `~/.nuke/*.py` at startup):
   - `src/live_action_aov/plugins/nuke/UtilityRelight/utility_relight.py`
   - `src/live_action_aov/plugins/nuke/UtilityRelight/UtilityRelightKernel.blink`

2. Add to your `~/.nuke/menu.py` (create the file if it doesn't
   exist):
   ```python
   import utility_relight
   utility_relight.register()
   ```

3. Restart Nuke. The node appears at
   **Nodes → UtilityPasses → UtilityRelight**.

### Quick test

1. Create the node. Connect plate to input `src`, sidecar EXR to
   input `aov`.
2. View the node. You see the light layer alone, black where the
   light does not reach.
3. Press `Tab` in the viewer to enter 3D mode: a point cloud of the
   shot with the **LightAxis** in it.
4. Drag the **LightAxis** gizmo arrows — the point cloud relights
   in real time. Or stay in 2D and drag **Light 2D Position**
   (Lighting tab) onto the spot you want to light.
5. Press `Tab` again to go back to 2D, and merge (`plus`) the output
   onto your plate.

**Light Type** (Lighting tab) is Point, Directional or Spot. Rotate
the light to aim a Directional or a Spot; a new one shines into the
picture. The light travels with the camera: on a moving camera,
animate it to keep it on one spot.

Tested on Nuke 16.0. Likely works on 14–15. See the plugin's own
[README](../src/live_action_aov/plugins/nuke/UtilityRelight/README.md)
for the full feature reference, conventions, and Nuke-version
compatibility notes.
