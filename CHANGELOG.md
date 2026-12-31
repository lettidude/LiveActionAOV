# Changelog

All notable changes to LiveActionAOV are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/); this project
uses [semantic versioning](https://semver.org/).

## [Unreleased]

### Changed: MoGe-3 is out of the defaults
Microsoft made its weights non-commercial on 11 December 2026, so the default set does not use it any more.
- **Depth in metres** now comes from Depth Anything 3, with LiteCalib reading the lens when there is no solved
  camera (all Apache-2.0). Video Depth Anything still gives the steady shape. Distances are not
  the same as in 0.13.0: things usually come out further away, so check any setup that depends on them
  before mixing old and new runs. The frame by frame depth is now the `da3` layer; it was `moge`.
- **The camera's second try** (from depth, when the normal solve fails) uses the same models.
- **Normals** now come from Marigold V2 (Apache-2.0). It has more detail and hair can shimmer more. It needs a
  24 GB card and its own install. Without them the recommended set and the command line leave the normals out,
  and say so. NormalCrafter is still there.
- **MoGe-3 is a research-only model now**: hidden until you ask for it, and it asks before each run. Saved
  sessions keep it. On the command line it needs `--allow-noncommercial`.
- **MegaFlow** is out of the default downloads: get it in the Models window. RAFT is the default motion, as before.

### Added
- **Depth Anything 3** in Depth: metres, sharp, frame by frame.
- **A check of the card before Marigold V2 starts**, with a plain message when there is not enough free memory.

### Fixed
- The EXRs and the camera say which model made the metres and the lens.
- **Camera in a real-world frame:** the scale and the ground no longer read GOOD when the camera itself is WEAK,
  FAILED or was not checked, and one line says why. The camera and its numbers do not change.
- In the Models window, a download repairs what a failed first run left behind.

## [0.13.0] — 2026-12-29

Mattes that keep the small and late people, a steadier depth in metres, part of a shot instead of the
whole plate, PNG, JPG, TIFF and movie plates, and a batch you can steer while it runs.
If you update from 0.12, read the first list: those are the defaults that changed.

### Changed: what looks different after the update
- **Depth is now steadier, and in metres, by default** (`video_depth_steady`, MIT / Apache-2.0): it moves
  less from frame to frame, and `P` stays in metres and matches `Z`. It is softer than MoGe-3: thin and
  distant detail is lost, so mattes stay the holdout. For the previous depth pick *MoGe-3* in the app, or
  `--depth-backend depth_anything_v2` on the command line. Saved sessions keep their depth.
- **Nuke vectors point the right way.** `forward.u/v` and `backward.u/v` now use Nuke's axes (v points
  up), so VectorBlur blurs along the motion. If a script of yours negates `forward.v` to compensate,
  remove that for new renders (new EXRs carry `liveaov/flow/nuke_aliases_v = up`). `motion.x/y` and
  `back.x/y` are unchanged.
- **The command line's matte engine is now ViTMatte**, the one the app uses without ComfyUI. RVM is
  still there: `--refiner rvm_refiner`.
- **LTX Alpha mattes the whole frame by default** (`mode: whole_frame`, was `per_object`). In the app
  the default engine is *LTX Alpha whole frame in your ComfyUI, else ViTMatte*.
- **The detector is `auto`**: SAM 3.1 when it is installed and the card has at least 24 GB, else SAM 3;
  the log says which and why. If SAM 3.1 fails on a shot, SAM 3 redoes it with a warning. Asking for
  `sam3.1` by name still fails loudly.
- **SAM 3.1 keeps small and late-entering people** by default, so masks and Cryptomatte can hold more
  objects than before. `small_objects: off` gives the previous result.
- **Anamorphic plates are processed de-squeezed** (Colour tab > *Run the passes de-squeezed*, CLI
  `--desqueeze/--no-desqueeze`). Every pass comes back at the plate's own size and pixel aspect.
  Square-pixel plates and camera / splat runs are unchanged.
- **Cryptomatte IDs stay clean on proxy runs**: every ID in the EXR is an object of the manifest.
  `proxy_upscale: linear` gives the older output.
- **Scenery no longer takes a hero slot.** `matte.r/g/b/a` go to people, animals, vehicles and your
  clicks first; sky, buildings and trees only fill what is left (`scenery_labels`). They keep their
  `mask.<label>` and their Cryptomatte ID.
- **MoGe-3 depth keeps its scale better on locked-off shots**, with no camera needed: it is measured on
  the still background, not on people walking close to camera. It needs mattes or Motion in the run. `scale_ref: frame` gives the previous behaviour.
- **Depth no longer takes its lens from a camera marked FAILED or NODAL**; it estimates the lens itself
  and the run report says why. `camera_fov_from: any` gives the previous behaviour.
- **The position pass `P` is now called what it is: camera-space position.** The README, the app, the
  Nuke script and UtilityRelight called it world position. Only the name changes, the data is the same.
- **AO is not made automatically any more.** With depth in metres it darkened the wrong places: if you
  used it from such a render, check that comp. It is gone from new runs and from their Nuke script; the
  old files stay. A job file can still ask for it by name (`ssao`) with a relative depth; with depth in
  metres it is refused, with the reason.
- **Motion (RAFT) is more accurate**: it looks at a larger picture of the plate. Every motion output
  changes a little (vectors, confidence, occlusion), and so does whatever follows the motion, such as
  the smoothed passes. The user guide says how to go back to the previous size, to match older renders.
  MegaFlow is unchanged.
- **RAFT never enlarges a plate any more**: a small plate or proxy is used at its own size. Only the very
  small ones were enlarged before; for those, the previous setting does not bring the old motion back.
- **Normals are steadier by default in the app** (*Steady normals*, under *Normals*), and picking MoGe-3
  normals turns Motion on. Untick it for the normals of 0.12.
- **Lossless EXRs are written one scanline at a time** (`zips`, was `zip`): same size, much faster to
  write. `zip` can still be picked by name.
- With a lossy delivery the lossless Cryptomatte file is now `<shot>_v001.crypto.####.exr`, so it
  follows the naming template. The comp script points at the new name.
- **The Gaussian splat output is called *splat background*, no longer *clean plate*.** The `splat.*`
  channels and the files are unchanged.

### Plates and shots
- **PNG, JPG, TIFF and movie plates**, next to EXR. A movie (`.mov`, `.mp4`, `.mxf` and other common
  containers) is converted once to a 16-bit PNG sequence inside its shot folder; its timecode and
  frame rate are kept. `liveaov run-shot` takes a movie file too. Alpha is not read. Colour is never
  changed on import: check the guess in the Colour tab.
- **Movies keep their own levels, colours and bit depth.** Full or video range and the colour matrix
  follow the movie's tags, and 10-bit stays 10-bit. Without tags a movie is read as video range,
  BT.709 for HD and larger, BT.601 below. The log says what was found and what was used.
- **Sony clips: the colourspace guess comes from the camera's own file.** When a movie has no colour
  tags and its `...M01.XML` sits next to it, the Colour tab suggests the log curve written there, with
  a question mark: check it, or override it.
- **Choose what to import from a folder.** Drop a folder, or use *Add shot...*: every sequence and
  movie in it is listed with frame range, size and format. Tick what you want, each becomes a shot.
  A movie that looks like a preview of a sequence starts unticked.
- **Process part of a shot.** A **frame range** and a **crop** box drawn in the viewer (*This shot* tab,
  CLI `--first/--last`, `--crop x,y,w,h`). The EXRs line up over the plate in Nuke. The camera track
  and the splat need the whole frame and say so.
- **File naming template** (Output tab > *File naming*, CLI `--naming`), with presets for the common
  studio orders. The default naming is unchanged.
- **Long clips use much less memory.** A clip too long for the machine's RAM is processed in windows of
  frames by itself (CLI `--window`). Passes that need the whole clip still run on it once.
- ***This shot* tab** for what belongs to one shot (frames, crop, folder name). The Output tab is now
  for the whole session.
- **`liveaov doctor`**, and the same line in the Output tab: what is installed and the settings
  proposed for a plate, with the reason for each. **Use suggested** applies them. `run-shot --proxy`
  takes a long edge in pixels or `auto`.

### In the app
- **Auto colourspace reads the plate's name.** When the EXR header says nothing, a colourspace written in
  the file or folder name (ACEScg, ACES2065-1, a camera log) is used as a guess; a real tag or camera
  metadata still wins. When the name fits more than one, the app asks you before Run. The menu in the
  Colour tab shows what Auto found and where, and a guess looks different from a sure answer. Plates
  named this way can therefore open differently than before; saved sessions keep what they had. The
  command line does not use the name, but logs a warning when it disagrees.
- **Choosing a colourspace by hand measures the auto exposure again.** An exposure you set yourself is
  never touched. A new shot still takes the colourspace you chose on the one before, unless its own
  file or name gives a clear answer.
- **One *Video Depth Anything* line in Depth**, with a *Real metres* box under it (on by default). Every
  depth line says what you get. Saved sessions open as they were.
- **The two Camera choices say what each one gives**: the camera and point cloud, or the same plus a 3D
  version of the background.
- **The licence mark is now words**, so it no longer looks like "installed". In the Masks tab
  *Everything* is now *Default list*: SAM only looks for the names in the list.
- **Play / Pause in the viewer and in Preview output** (button or space bar), over the whole shot or the
  frames chosen in *This shot*. Depth and motion keep one display range while they play, so flicker can
  be judged.
- **ComfyUI status for LTX Alpha.** A light in the status bar says whether ComfyUI is ready. When it is
  not, a banner and a question at **Run** let you start it, continue with ViTMatte, or cancel. Choose
  once how to start it in *Models > ComfyUI for LTX Alpha*. The app never closes a ComfyUI. The banner
  sits under the picture, so no control moves when it comes or goes.
- **Skip**, next to Cancel while a batch runs. *Skip this step* leaves out the step that is running (and
  what needs it) and still writes the rest. *Skip this shot* goes on with the next one (only files
  already written stay). *Do it later* puts the shot at the end of the batch, where it starts again in a
  new version folder. Untick a waiting shot to take it out of the batch, tick it again to put it back.
- **The shot list always shows how each shot is doing**, as a sign in front of its name. A long name is
  shortened in the middle and nothing scrolls sideways; point at the shot for the whole text.
- The camera step shows how long it has been running and which try it is on, and says when a shot is slow.
- **Preview output: plain layer names.** Depth, normals, position and motion are called that; the copies
  and the confidence layers are at the end of the list. Only masks, mattes and the foreground are drawn
  in red over the plate, everything else is grey or in colour.
- **A run report for every run** (`logs/<shot>_v###.run_report.json`): what ran, which engine and licence
  made each pass, how the plate was read (colourspace, exposure, pixel aspect) and which files were written.
- **A notice at the end of a run** lists every pass that used another engine, failed or was skipped,
  with the reason, and the shot list marks those shots.
- **Passes that are not installed say so before Run**, and Run offers to go on without them.
- **One pass that fails no longer stops the others** when running from the app. The command line still
  stops at the first failure.

### Mattes and Cryptomatte
- **Masks tab rebuilt.** *Found by name* (the names SAM looks for, with presets) and *Your own objects*
  (clicks and boxes). Every click or box previews by itself with *Auto* on, and a **matte slot** pins
  an object to `matte.r/g/b/a`.
- **Suggest names** (Masks tab, optional). SAM only finds the names it is given: this button looks at the
  shot and suggests them, for one shot or for all the loaded ones. It then tries each name on a few
  frames and shows on how many SAM finds it. You tick what you want; names you typed stay, and nothing
  runs by itself. It needs [Ollama](https://ollama.com), which you install yourself, and your plates stay
  on your machine: see *Suggest names* in docs/install.md. On the command line:
  `liveaov suggest-names <folder>` prints the names.
- **Small people, in three steps** (*Small objects*, SAM 3.1). On by default for far and late people;
  `max` looks on several frames and holds each person as one track (slower); **Crowd mode** (Passes tab
  > Advanced, CLI `--crowd`) also searches zoomed tiles for one ID per person in a dense crowd. Crowd
  mode is opt-in per shot, takes much longer and wants a big card. The run report says what it did.
- **Small parts held through a close-up** (ears, hands): `sam31_seed_frames: multi` (slower).
- **Hero slots you can count on.** `hero_order: coverage` fills the slots biggest subject first; a hero
  can also be picked by its Cryptomatte name or by a box (`heroes`). The EXR header and the run report
  say which object is in each slot. The default order is unchanged.
- **Crowds and empty frames.** A warning when there are very many objects, `crowd_cap` to keep the
  biggest ones only, and SAM looks on other frames when its first one is empty (`reseed_empty`).
- **Soft and hard matte line up by name** (`object_channels`, off by default): `mask_object.person_1`,
  `mask_object.person_2` ... next to the same names in the Cryptomatte.
- **Held objects stay with the person** (LTX Alpha whole frame, off by default): `held_objects` for a
  bag, a phone or a tool, `owner_rule: connected` for an outstretched arm or a prop.
- **Holdout as a built-in step** (`holdout` in the job's post list): `holdout.<object>` is an object's
  soft matte with its neighbours held out.
- **LTX Alpha crop** (per object, Masks tab): inside a whole-frame run, chosen objects get their own LTX
  run for more detail.
- **LTX Alpha: no more soft, doubled-looking frames in the middle of a long call.** Each call is decoded
  in one piece, which needs a little more GPU memory; `decode_temporal_size: 64` brings back the old
  decode. The run report also warns when two LTX calls do not agree where they join.
- **LTX Alpha: a second try for the main person.** When LTX leaves out the main person on a part of the
  shot, that part is run once more. If they still get the simpler matte, the shot has a flag that says on
  which frames.
- **SAM 3.1 out of GPU memory: a plain message**, and with the automatic detector a shot too big for the
  card goes to SAM 3 instead of spilling into system RAM (`sam31_no_spill: false` for the old
  behaviour). On Windows, memory held by other programs is not counted: close them for a heavy shot.
- **SAM 3.1 finishes long shots more reliably**: fewer shots fall back to SAM 3 for lack of memory.
- **`liveaov setup-sam31`** installs the SAM 3.1 environment in a folder the matte pass finds by itself.

### Normals, and steadier passes over time
- **Steady normals** (Passes tab > *Normals*, on by default in the app): blends each frame with its
  neighbours, following the motion, to calm small wobble in MoGe-3 and DSINE normals. It is not a cure for
  flicker that comes from the model. It needs the Motion pass and turns it on; untick it for the normals
  frame by frame. Saved sessions keep what they had. NormalCrafter is already steady, so the box is greyed
  out there. Depth is not touched. On the command line it stays an option (`--stabilise`).
- **MoGe-3 normals are faster**, with the same result.
- **MoGe-3 works better on RTX 20 cards.**
- **NormalCrafter for paid work.** It is free under US$1M of yearly revenue, after a free registration
  with Stability AI: a line under the pass says so, with the link, and a note explains it once. On the
  command line it no longer needs `--allow-noncommercial`. The run report and the EXR header keep the
  conditions. It wants a big card, and it now runs on very short clips too. MoGe-3 stays the default.
- **Steady any pass with the run's own motion** (opt-in, command line for now):
  `--stabilise PASS[=MODE[:WINDOW]]` with `median`, `mean` or `blend`, e.g. `--stabilise normals=blend:5`.
  It needs the Motion pass.
- **`median_mean`, a mode made for mattes**: `--stabilise matte=median_mean` closes one-frame holes and
  calms the edge shimmer. Known limits: a real gap seen in one frame only can be partly filled, and an
  object the mask switches on and off comes out partly transparent on those frames.
- **Stability check in the run report** (`--stability-qc`, off by default): how much the delivered depth
  moves from frame to frame. The EXRs do not change.

### Camera
- **Every camera gets a GOOD / WEAK / FAILED verdict**, in the app, in the Nuke camera's label and in
  `liveaov qc`; a camera that only rotates is flagged NODAL. `quality.frames` in the camera `.json`
  gives the check frame by frame.
- **A second try when the camera solve finds nothing to start from.** The app then tries again before it falls
  back to the depth-based camera, and keeps the better of the two. Shots that already solve, and cameras
  that only turn, stay as they were.
- The run says which frames have no 3D background, when the camera could not be solved there.
- **Camera as USD** (`camera/<shot>_v###.camera.usda`) with a coloured point cloud. Checked in Nuke; made
  for Houdini, Maya, Blender and Unreal too.
- **A point cloud you can read.** With a depth pass in the run, the Nuke script gets a dense, coloured
  cloud of the set instead of a few grey dots.
- **Camera in a real-world frame** (`world_frame: auto`, off by default): metric scale, ground at Y = 0,
  +Y up, so cameras of the same set land in the same space. Lock the scale with `world_known_distance`
  or `world_scale`. Each part says how far to trust it.
- **Add the 3D background to a run you already have.** In the Passes tab pick *Start from: v003*: the
  camera and the mattes of that version are used again, the new version only holds the background, and
  its comp script reads both. Keep the version folders next to each other. On the command line:
  `--add-to v003` (or `latest`). It needs the run report, so runs made with 0.12 or earlier do not work.
- **Three more opt-in camera options**: `mask_moving_objects` leaves out whatever moves on its own,
  `focal_from_metadata` starts from the lens in the plate header, and `split_step` / `masks_dir` run the
  solve later on the CPU, so the GPU is free.
- `camera/<shot>_v###_colmap.scale.json` says how the COLMAP model's pixels map to the passes.

### Motion
- **On a card under 8 GB, MegaFlow says it can be very slow there** and names RAFT as the lighter one.
- **Flow error for trackers**: `motion_fb.x/y` and `back_fb.x/y` (CLI `--flow-fb-error`).
- **Tracker proxy**: a small EXR per frame in `passes/tracker/` with the flow, its error, Z and the
  mattes, much quicker to read (Output tab > *Tracker proxy*, CLI `--tracker-proxy`).
- **Relative flow confidence** (`--flow-confidence relative`): fast subjects are not marked unreliable
  just for moving fast. The default is unchanged.

### Models and licences
- **Models window and `liveaov models`**: every model with its size, licence and whether it is on this
  machine. Verify, download, and export or import a pack for a machine without internet.
- **Research-only models stay out of the way** (DSINE, DepthCrafter, DepthPro): hidden until you turn on
  *Show research-only models*, and never downloaded without an explicit yes. *Download all models* and `prefetch --all` now skip them and the GPL ones
  (`--include-restricted` to get them).
- **Help > Licence** shows whether this install runs under the free terms or a commercial licence. It
  only reports: nothing is blocked, nothing is sent anywhere. LiveActionAOV is under the Business Source
  License 1.1, free for individuals, freelancers and studios under 10 people.
- **Clearer licence words** in the app, on the command line and in the docs: what you can do, what to do
  first, and where the terms are.
- **Wrong model licences corrected.** DSINE is non-commercial and now asks for `--allow-noncommercial`.
  Robust Video Matting is GPL-3.0. Depth Anything V2 Base and Video Depth Anything Base / Large are
  non-commercial: only the Apache-2.0 Small models are loaded. DepthCrafter, Depth Pro, RAFT,
  NormalCrafter and ViTMatte labels are corrected too. The README has the full table.
- LiveActionAOV's own passes are stamped `BUSL-1.1` in the EXR header, was `MIT`.

### Nuke, command line and the rest
- **UtilityRelight: a new Directional or Spot light shines into the picture.** It used to start turned towards
  the camera, and the result was black. Lights in saved scripts keep their direction.
- The comp script's matte nodes say which engine made them.
- **The comp script's plate Read has the shot's colourspace**, so display and log plates open right in
  Nuke: in the app the one in the Colour tab, on the command line the one given with `--colorspace`.
- **Any pass parameter from the command line**: `--set <pass>.<param>=<value>`, repeatable.
- Video Depth Anything can deliver metres (`metric: true`).
- ComfyUI not running is said in plain words.
- macOS on Apple Silicon: experimental groundwork only, not tested on a real Mac.
  `liveaov doctor --mac` lists what to expect; `LAOV_DEVICE` picks the device on any machine.
- For plugin authors: pass attributes `window_safe` / `window_crossfade` and a `probe_clip` hook.
- Security update: transformers 5.10.4.

### Fixed
- **Older Nuke versions still crashed on our Cryptomatte files.** The header now only has the
  Cryptomatte keys Nuke reads. `liveaov inspect` on an older file lists the keys that would crash.
- **Impossible lens values from a failed camera track are rejected** instead of reaching the Nuke camera
  and the depth, normals and position passes. The camera is then labelled WEAK or FAILED.
- **An object LTX does not see as foreground no longer gets an empty matte** (a car, a prop): it falls
  back to ViTMatte or SAM's edge, with a warning.
- **LTX per-object crops no longer grow to the whole frame** on plates with a lot of tracked scenery.
- **Preview output: every mask shows under its own name on every frame.** When an object came in or left
  during the shot, the names moved to the wrong mask. The files were always right. An object that is not
  on a frame is black there, and one that comes in later is in the list from the start.
- **Trees and buildings stay in the 3D background and in the camera solve.** With a tree or a building in
  the names, they were cut out like a moving object and left holes. They still get their mask and
  Cryptomatte ID, but no matte slot. People, animals, vehicles, sky, water and everything you draw
  yourself are cut out as before. On the command line this is `keep_labels: auto` of the camera and
  background passes.
- **Undo point and Clear points refresh the matte preview** instead of leaving the old one on screen.
- **Gaussian splat: one frame could come out washed out** while the others were fine. Areas the camera
  never saw are still a guess: check `splat.A`.
- With SAM 3.1, a name with nothing to track gives an empty result instead of stopping the run.
- Output tab: a long output path wraps, the tab no longer scrolls sideways.
- **`install.bat`, `update.bat` and `liveaov setup-sam31` work behind an antivirus or a company proxy
  that checks secure connections**, with certificate checks on. They also say so when Git for Windows is missing.
- **Model downloads work there too**, on Windows. When a download fails, the Models window and the run
  now say why: certificate, login or no connection.
- **The Hugging Face login that SAM 3 needs is a double-click: `login.bat`** (Linux: `liveaov login`). It
  names the two steps, says at the end whether SAM 3 is open for your account, and works there as well. Run
  it again to check. A login made with `hf auth login` stays valid.
- **Models window: a download you can follow.** One bar with the model, the speed and the time left, the
  state of each model in the list, and Cancel. The next try goes on from there. One model that fails no
  longer stops the others.
- **Models window: Verify counts what is here, missing and damaged.** With nothing downloaded it said
  that all files match.
- `install.bat` shows the graphics card and its memory, and how big the download is.
- **Docs: why each model was chosen**, with its licence, in the README, and how to set up Marigold V2 for the
  optional albedo pass ([the passes, closer](docs/passes.md#albedo-experimental)).

## [0.12.0] — 2026-11-08

### Added
- **Camera from depth when the solve fails** (`pnp_fallback`, on by default). Fast handheld shots
  that gave no camera now get one. Each camera is graded **GOOD / WEAK / FAILED** in the warnings and
  the Nuke camera label; a FAILED camera is labelled "DO NOT USE" (`pnp_keep_failed: false` drops
  it) and the splat refuses it. `pnp_fov_x_deg` sets the field of view by hand.
- **Temp folder setting** (`--work-root`, `LAOV_WORK_ROOT`, GUI File > Temp folder). Frames exported
  from the plate go there instead of the system temp folder. Keep it on a local disk.
- **LTX Alpha whole-frame mode** (`mode: whole_frame`): one LTX run for the whole frame instead of one
  per object, so edges SAM missed stay in the matte and many objects cost one run. Foreground that
  belongs to no tracked object goes to a new `foreground.a` layer.
- **LTX call cache** (`cache_dir`): a rerun of the same shot does not repeat the LTX work.
- **SAM 3.1 detector for the matte pass** (`detector: sam3.1`): keeps similar objects apart better
  than SAM 3. It runs in its own environment (`sam31_python` param or `LAOV_SAM31_PYTHON`; setup in
  docs/install.md).
- **GUI: SAM 3.1 detector, whole-frame LTX engine, camera from depth.** All three are in the Passes
  tab, saved in the session and copied by "Apply passes to all shots".

### Fixed
- **A crash in COLMAP no longer kills the whole run.** The camera solve runs on its own
  (`colmap_subprocess`, on by default; `colmap_timeout_s` optional): a crash is reported as a camera
  failure and the rest of the run carries on. Its progress shows in the log live.
- **Temporary folders with plate frames are always cleaned up**, also after a failed solve. A folder
  kept for debugging (`keep_workdir`, Marigold `keep_temp`) is now a warning with its path.
- **Nuke's Cryptomatte node crashed on our files.** The provenance keys of the Cryptomatte pass are
  now under `liveaov/cryptomatte_pass/...`. Existing files are fixed by dropping the
  `liveaov/cryptomatte/{model,version,license,commercial}` header keys (no pixel change).
- **LTX Alpha found nothing on a ComfyUI with its own folder layout.** The model files are now found
  in other folders, in other precisions and as GGUF, and the graph uses the names the server reports.
- **A failed shot stopped an overnight batch.** Shots ticked while a batch runs are now added to it,
  and failure dialogs no longer block the queue.
- **A network-share blip no longer aborts the job**: sidecar writes retry long enough for the share
  to come back.
- **LTX Alpha no longer leaves mattes in ComfyUI's `output/`.** With a remote ComfyUI the uploaded
  crops stay in its `input/` (ComfyUI cannot delete them): a warning says so.
- **The camera solve no longer runs a long shot out of RAM** (`sift_num_threads: 0` = auto). The
  log states the solve size and thread count.
- **`max_image_size` above the proxy size now applies**: the camera reads the full-res plate when the
  proxy is smaller.

## [0.11.1] — 2026-11-02

### Added
- **LTX Alpha on a smaller or a remote GPU.** GGUF versions of the LTX models are found on the
  ComfyUI server, so a 12-16 GB card only needs a quantised download. A ComfyUI on another machine
  works too (`comfy_url`; `send_frames`: auto / path / upload). Models > ComfyUI for LTX Alpha shows
  which files it found.

### Fixed
- **MoGe-3 normals next to another depth backend**: MoGe-3's smoothing no longer touches the other
  pass's depth.

## [0.11.0] — 2026-11-01

### Added
- **Portable offline build** (`scripts/build_portable.py`) for workstations with no internet (TPN):
  one folder with Python, dependencies and models, installed or updated per artist with
  `install_local.bat`. Runs offline by default. See docs/install.md.
- **Nodal camera for shots with no parallax.** Tripod pans, tilts and locked-off shots now get a
  camera (rotation only, camera at the origin), with the focal from the pan, the lens metadata or a
  guess, with a warning. The splat skips a nodal camera with a clear message.
- **MoGe-3 geometry pass (`moge3`), the new default normals engine** (MIT). One pass writes metric
  `Z`, `N` and `P`, steady over the shot. GUI: "MoGe-3" in both Depth and Normals. CLI:
  `--normals-backend` defaults to `moge3`. New `moge3` extra (in `all`). The camera record notes
  where a nodal focal came from (`intrinsics.source`).

### Fixed
- `liveaov prefetch` skipped MoGe-3; passes can now expose a download-only `prefetch_weights` hook.
- `--version` / About reported v0.9.0 since the 0.10 releases.
- **UtilityRelight 1.12: works with metric depth.** With MoGe-3 the light radius came out huge and the
  2D picker could put the light behind the camera. Fixed.
- **DSINE normals were inverted.** They now follow the spec (OpenGL: +Y up, +Z toward camera) like
  the other normals engines.

## [0.10.1] — 2026-10-31

### Added
- **LTX Alpha engine (per object).** Pick "LTX Alpha - generative, hair" as an object's engine in the
  Masks tab: the matte is made by LTX-2.5 + the alpha-gen IC-LoRA in YOUR ComfyUI. Big wins on motion
  blur, hair strands and splashes. Models > ComfyUI for LTX Alpha sets the URL and tests the server,
  nodes and model files; the Masks tab shows whether it is ready. If ComfyUI is down or a model is
  missing, the object falls back to ViTMatte with a warning. LTX-2 Community License, weights not
  bundled.

## [0.10.0] — 2026-10-31

### Changed
- **License: MIT -> Business Source License 1.1** from 30 October 2026.
  Free for individuals, freelancers, companies and studios under 10 people
  and non-commercial use; companies and studios of 10 or more people buy a
  one-off license per major version (COMMERCIAL.md). Each version becomes Apache-2.0 after four years. Code
  published before the change stays MIT; vendored third-party code keeps its
  own license.
- **A camera solve that fails no longer kills the run.** The camera (and the splat) are skipped, the
  rest is written, and the log ends with "Run finished WITHOUT camera_pycolmap: <reason>" (also in
  the shot's notes). A solve that covers too few frames counts as a failure
  (`min_registered_fraction`). The splat warns when the masked objects cover a large part of the
  plate.
- **Camera solves no longer fail at random**: the same plate now gives the same camera
  (`mapping_attempts`).
- **Output next to the plate is back, as the default.** Each shot's versions go to
  `<plate folder>_utility/v###/`, so the plate folder stays clean. "One root for every shot" is the
  other option (Output tab). CLI: `--out` is optional again. Old sessions keep their root.
- **The front object keeps its alpha.** Overlaps are held out front to back like a comp: a hand on a
  car stays solid in the person's matte.
- **A part as big as its whole keeps its mask** (only an arm in frame: `mask.hand` is the full hand).
- **One engine menu.** Run engine (Passes tab) and object engine (Masks tab) are the same menu:
  recommended first, Green / blue screen second, the rest under Advanced. Picking an object's engine
  pins it and re-previews it in one step. Short licence badges (✓ / ⚠ NC, full licence in the
  tooltip).
- **Output folders.** Nothing is written inside the plate folder, and every run is a new version:
  `<shot folder>/v001/` with `<shot>_v001.comp.nk` on top, EXRs in `passes/`, `camera/`, `splat/`
  (was `camera_track/`) and `logs/`. Files are named after the shot. A custom shot-folder name stays
  per shot.
- **Crowds use far less RAM.** Plugin authors: the `sam3_hard_masks` `stack` is now a lazy (T, H, W)
  uint8 stack (`np.asarray(stack)` / `stack[k]` still give dense arrays, `stack.box(k)` the crop).
- Small objects in all-masks mode get SAM's anti-aliased mask instead of a soft-edge refine
  (`refine_min_px`); hero slots are always refined.
- **New default matte engine: "Auto - ViTMatte + BiRefNet guide".** Better hair and strands where
  SAM's mask is blobby. The previous behaviour: `trimap="band"`.
- **Parts are cut from the whole's matte** (`parts_from_whole`, default on): `mask.hair`,
  `mask.jacket` ... share the person's outer edge and add up to `mask.person`.
- **Front-to-back order from depth** (`layer_order="depth"`, default) instead of object size, so a
  shelf behind a person no longer cuts into her hair.
- A refined edge fades out at a neighbour instead of ending on a straight line.

### Added
- **Preview output** (GUI button + right-click on a shot): every layer of any version, frame by
  frame, masks over the plate, camera / splat summary, without opening Nuke. Right-click also opens
  the output folder, the plate folder and the comp in Nuke.
- **Small objects / crowds** (`small_objects`, GUI "Small objects: Auto / Max / Off", default Auto):
  small and distant people in big plates are now found, also in proxy mode (`min_object_px`).
- **Crowds on ordinary GPUs**: big groups fit in much less VRAM (`tracker_max_objects`). Every pass
  logs its peak VRAM.
- Crowds: a person standing next to another is a new track, not part of them, and the gap between
  two close people is no longer filled with shards.
- **Whole + parts roto**: concepts like `person, hair, jacket, trousers` give `mask.person` = the full
  body and parts that split it and stay inside it (`part_labels` to add your own). A person inside a
  car stays a separate object. `sam3_hard_masks` entries gain `parent`.
- **BiRefNet decides the outline** (Passes tab checkbox; `outline="refiner"`): BiRefNet draws the
  whole silhouette and SAM only stops leaks, with a fallback when BiRefNet loses the subject.

### Fixed
- A person's hair came out at half opacity when SAM also found an unrelated "hair" elsewhere in frame.
- ACEScg plates were detected as lin_rec709. Chromaticities now come first, and OIIO's default tag is
  reported as a guess.
- Adding a shot reset the Output settings and the colourspace override; a new shot now inherits them
  from the session.
- Hard chips of SAM's shape no longer appear on soft hair edges next to a touching object.
- BiRefNet squashed tall crops; the crop keeps its aspect now (`keep_aspect`, on by default).
- Multi-word concepts (`brick wall`) now write a channel Nuke can read: `mask.brick_wall`.
- ViTMatte crawled on shots with many objects. Fixed.

## [0.9.0] — 2026-10-28

### Added
- **Camera track** ("Camera" category; plugin `camera_pycolmap`, pycolmap, BSD-3-Clause, CPU, no
  weights). Writes a Nuke Camera2 (`<shot>.camera.nk`), a camera record (`.camera.json`), a sparse
  point cloud (`.points.ply`) and the COLMAP model that Gaussian-splat trainers read. With Matte on in
  the same job, the tracked objects are masked out of the solve (`mask_labels` to restrict).
  Checked in Nuke 16 (`scripts/nuke_check_camera.py`). Limits: arbitrary scale, one focal per clip,
  needs parallax; the default lens model is `SIMPLE_PINHOLE`.
- **Gaussian splat** ("Camera" category; plugin `splat_gsplat`, gsplat Apache-2.0): rebuilds the
  static scene from the shot's own camera and re-renders every frame -> EXR layer `splat`
  (`splat.R/G/B` without the masked objects, `splat.A` coverage, `splat.Z` depth) + a `.splat.ply` in
  the same world as the Nuke camera. gsplat needs a wheel built for the tool's torch: `wheels/` +
  `scripts/build_gsplat_wheel.bat`; install/update scripts re-install `wheels/*.whl`. See
  docs/gaussian_splat.md.
- **Nuke comp starter script** `<shot>.comp.nk` on every run: the plate, the utility EXRs, one
  labelled Shuffle2 per pass in backdrops, the camera with its point cloud in a Scene +
  ScanlineRender and, with a splat and masks, a Keymix that swaps the masked objects for the splat.
  Paths are relative, so the folder can be moved. In Nuke, `mask.*` shows up as `mask_extra.*`.
- **Output layout option** (GUI Output tab, `Shot.delivery_layout`): one multi-layer EXR (default) or
  **one EXR per pass in its own subfolder** (`depth/`, `matte/`, `splat/`, `flow/` ...).
- The camera track also writes `<shot>.points.obj`, which Nuke 16's ReadGeo2 loads as a point cloud.
- Plugin authors: **optional artifacts** (`optional_artifacts`) and an `emit_sidecars()` hook for
  non-EXR outputs.
- **MegaFlow motion backend** ("MegaFlow (large displacement, slower)" in the Motion category; plugin
  `flow_megaflow`, Apache-2.0). Same channels as RAFT. RAFT stays the default; pick MegaFlow for fast
  action, retimes and textureless plates.
- **Marigold V2 bridge passes** (Apache-2.0): `marigold_v2_albedo` (Albedo category) and
  `marigold_v2_depth_seethrough` (Depth category, depth through glass and water). The model runs in
  its own environment (~70 GB setup). Experimental.

### Changed
- **Roto (SAM 3): one owner per pixel, and objects that enter later are found.** Objects are tracked
  together, so `mask.a + mask.b` add up instead of overlapping; re-detection (`redetect_stride`)
  picks up objects that enter mid-shot; a click on an object the detector also found becomes one
  track. Old behaviour: `joint_tracking=False, exclusive_masks=False, redetect_stride=None`.
- **Seams between touching objects are layered like a comp** (new post `matte_layering`, automatic
  with Matte): no more dark line between a person and the car behind. Hair over a neighbour keeps its
  soft edge (`neighbor_exclude_erode: auto`).

### Fixed
- The executor no longer fails when a frame has no EXR channels.

## [0.8.0] — 2026-08-13

### Added
- **Screen Pull keyer** ("Key" category, Passes tab): whole-plate chroma key, `key.rgba` = despilled
  plate premultiplied by the alpha. No models, no weights, MIT. Auto green/blue detection, works on
  long clips, `key.rgb` stays unclamped scene-linear.
- **Chroma Key per-object engine**: SAM decides WHO, the key does the edge. Warns when the clicked
  object looks like the screen itself.
- **Per-object engines**: every mask layer can pin its own soft-edge engine (ViTMatte / BiRefNet /
  Chroma Key / RVM) in one run. The list shows each object's engine.
- **One Matte switch** (Passes tab): Matte Off/On + a "Default engine" dropdown. Old sessions migrate
  automatically.
- **Viewport zoom + pan**: wheel zooms around the cursor, middle-drag pans, middle double-click fits.
- **Models menu**: "Download all models (prefetch)" and a checkable "Offline mode" for air-gapped
  (TPN) runs. Once weights are cached, no network requests.
- **Manual pixel-aspect override** (Colour tab) for anamorphic scans with a wrong header.
- **Zero-match concept warning**: a typed concept that finds nothing logs a loud warning naming the
  missing channel.

### Fixed
- **Edge ring on a clicked object** that a default concept also found. Clicks with an empty concepts
  field now submit clicks only.
- **Hero mattes came out black** when an object pinned its own engine.
- **Boiling edges and per-frame warning spam** on some tracks.
- **Halos too wide on thin objects** (a rifle no longer gets a car-sized halo).
- **Stray specks and pinholes** in SAM's masks are cleaned before refining, without filling car
  windows or arm gaps.
- **TPN compliance**: cached model loads no longer touch the network.
- Prefetch now covers ViTMatte + Video-Depth-Anything and warns when a pass's weights are missing
  from the list.

### Changed
- Masks tab: point placement is on with the tab; the preview shows soft edges as soft.
- launch/update scripts pin `--extra all` so a bare `uv run` cannot remove the refiner extras.

## [0.7.1] — 2026-07-14

### Fixed
- **Fast scrubbing no longer crashes the GUI** on Windows.
- **Anamorphic plates now display desqueezed.** Display only; click coordinates are unaffected.

## [0.7.0] — 2026-07-10

### Added
- **ViTMatte trimap-guided refiner** ("SAM3 + ViTMatte" in Passes). MIT code and weights. It only
  works on the edge, so the inside of a mask is never eroded. More hair detail than BiRefNet Portrait.
- **"Preview with" selector** (Masks tab): preview the seed-frame mask with any refiner engine,
  independently of the run choice, to compare per shot.
- **Compare mode** ("SAM3 + ALL refiners"): RVM, BiRefNet and ViTMatte each write their own layer
  (`matte_rvm.*` / `matte_birefnet.*` / `matte_vitmatte.*`, plus `mask_<engine>.<name>` in all-masks
  mode), to pick the best one per shot in Nuke. About 3x the refiner time.

### Fixed
- The "Refine ALL mask channels" toggle did not reach ViTMatte.

### Changed
- Passes tab: the BiRefNet weights dropdown is disabled when not used; the all-masks checkbox says
  what it does. The Masks tab notes which engine the run will use.

## [0.6.0] — 2026-07-07

### Added
- **Compact EXR delivery** (Output tab): per-shot codec + bit depth, with a "Compact - DWAB 16-bit"
  preset for moving files on limited bandwidth. **Cryptomatte splits by itself** into a lossless
  float32 `.crypto.exr` file when the chosen delivery would break its IDs. Defaults unchanged.
- **Soft edges on ALL masks** (Masks tab): every `mask.<name>` channel gets a soft alpha instead of
  SAM's hard edge. Off by default; one refinement per object.
- **Per-shot refiner model choice** (Masks tab), for the preview and the run: BiRefNet Portrait (new
  default, softer hair), BiRefNet Matting, BiRefNet General, RMBG-2.0 (paid licence for commercial
  use). Benchmark script: `scripts/benchmark_refiner_weights.py`.
- **Mask preview is always soft**, so motion-blurred hands and hair read correctly.

### Fixed
- **Refiners can no longer erode the inside of a mask.**
- **Refiner memory**: lower RAM use on long tracks.

### Changed
- GUI polish: refiner controls on the Masks tab, "Preview" tab renamed "Colour", Output tab marked
  session-wide.

## [0.5.2] — 2026-06-23

### Fixed
- **The SAM 3 matte no longer runs the machine out of RAM on long clips with many objects.** RAM use
  is much lower, and a check right after detection stops at once with a clear message (fewer
  objects, a lower proxy or a shorter range) instead of crashing late.
- **Cryptomatte is faster on long clips.**

### Notes
- Plugin authors: the `sam3_hard_masks` artifact's `stack` is now `uint8` (was `float32`); the
  bundled consumers already cast as needed.

## [0.5.1] — 2026-06-18

### Fixed
- **A network-share blip during sidecar writes no longer throws away a shot**: each EXR write retries
  before failing. Real faults (disk full, permission) still show.

### Docs
- New **Model cache** section: what is cached, where (`C:` by default), rough size, and how to move it
  with `HF_HOME` / `TORCH_HOME`.

## [0.5.0] — 2026-06-18

### Added
- **Offline operation + model prefetch.**
  - **`liveaov prefetch`** downloads every pass's models once, on the CPU, including the extra repos
    some passes need. `--passes a,b,c` for a subset, `--all` for every backend.
  - **`liveaov --offline ...`** never contacts the network, so an outage cannot abort a run.
    Workflow: `prefetch` once online, then run with `--offline`.
- Longer Hugging Face download timeouts, so cold downloads and brief blips do not fail.

### Changed
- The per-run log file name carries the shot name.

## [0.4.2] — 2026-06-18

### Fixed
- **`liveaov --help` crashed on a legacy Windows console or when piped.** CLI text is now ASCII.

### Changed
- `launch.bat` sets `PYTHONUTF8=1`.
- `install.bat` / `install.sh` pass `uv sync --python 3.11` explicitly.

## [0.4.1] — 2026-06-18

### Fixed
- **Install crash on machines with system Python 3.13/3.14** (false "CUDA not available", failed
  `liveaov --version`). Fixed with a `.python-version` (3.11) pin and `requires-python` capped to
  `>=3.11,<3.13`.

## [0.4.0] — 2026-06-18

### Added
- **BiRefNet soft-edge matte refiner**: soft alpha (hair, motion blur, fine edges) in the `matte.*`
  channels. MIT. Pick **"SAM3 + BiRefNet (soft edges)"** in the Passes tab. RVM stays the default.
- **Box-drag prompt** for click-to-mask: drag a rectangle around an object, often better than many
  clicks. Box and points can be combined.

### Notes
- New `[birefnet]` extra (`timm` / `einops` / `kornia`, MIT), included in `[all]`.

## [0.3.0] — 2026-06-13

### Added
- **Interactive click-to-mask** (Masks tab). Click an element in the viewport (left = include,
  right = exclude) and SAM 3 follows it through the shot into a `mask.<name>` channel **and a
  Cryptomatte ID** with the name you typed. Optional, and it works with the text concepts. Headless:
  `prompt_instances` param on `sam3_matte`.
- **Seed-frame mask preview.** "Preview mask (this frame)" shows the mask on one frame so you can
  adjust points before the full run.
- **Undo point**: remove the last point without clearing the set.
- **Session save/load + continuous autosave.** After a crash the next launch offers a one-click
  restore. `File → Save/Open session` (`*.laov.json`) keeps the whole prep. Shots whose plate folder
  is gone are skipped with a warning.

### Notes
- **Few clicks work best**: a few points, preview, one corrective click. The GUI warns when there are
  many points.
- Click-to-mask gives selection / ID-grade masks, not roto-grade alpha.

## [0.2.0] — 2026-06-09

### Added
- **Cryptomatte pass.** SAM 3 tracked objects as a standard Cryptomatte file, read by any
  Cryptomatte-capable compositor (Nuke / After Effects / Fusion / Resolve) like a CG pass. The masks
  are hard-edged: good for selections, holdouts and ID grades, not a roto replacement. The `feather`
  param softens edges.
- **SAM 3 concepts field** (Inspector → Passes): a comma-separated list of what to find, e.g.
  `person, red car, dog`, for Matte and Cryptomatte. Empty = the defaults (`person, vehicle, tree,
  building, sky, water, animal`). SAM 3 only finds what you name.

### Changed
- **Pinned `transformers` to `>=5.5.4,<6`**: other versions gave an empty matte.
- **OpenCV is a core dependency** (`opencv-python-headless`): fixes `No module named 'cv2'`.
- **`geffnet` is a core dependency**, so the default depth / normals / matte run out of the box.
- **Install docs state the tiers**: `uv tool install live-action-aov` = core;
  `uv tool install "live-action-aov[all]"` = every pass; `--torch-backend=auto` is needed on Windows.

### Fixed
- **NaN / Inf pixels in a plate no longer spoil the passes**: they are read as 0 with a warning.
- **A colourspace the OCIO config cannot decode now warns** instead of giving dark passes.
- **VRAM**: a multi-pass batch no longer runs out of GPU memory on the second shot.
- **Ultrawide plates** no longer crop in the viewport.
- **Inspector horizontal scrollbar** appears when needed.
- **Clear messages for missing extras**: selecting a pass whose extra is not installed gives the
  `pip install …[<extra>]` to run.

[Unreleased]: https://github.com/lettidude/LiveActionAOV/compare/v0.13.0...HEAD
[0.13.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.13.0
[0.12.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.12.0
[0.11.1]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.11.1
[0.11.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.11.0
[0.10.1]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.10.1
[0.10.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.10.0
[0.9.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.9.0
[0.8.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.8.0
[0.7.1]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.7.1
[0.7.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.7.0
[0.6.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.6.0
[0.5.2]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.5.2
[0.5.1]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.5.1
[0.5.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.5.0
[0.4.2]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.4.2
[0.4.1]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.4.1
[0.4.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.4.0
[0.3.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.3.0
[0.2.0]: https://github.com/lettidude/LiveActionAOV/releases/tag/v0.2.0
