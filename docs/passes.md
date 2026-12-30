# The passes, closer

What each pass does, which model makes it, and where it stops. The short tour is in the [README](../README.md#what-you-get); every option is in the [user guide](user-guide.md).

## Mattes: click to a soft-edged Cryptomatte

Tick **Matte** and every person, vehicle and animal in the shot is found and tracked into a named Cryptomatte ID (sky, buildings and trees get an ID too, but never take one of the four `matte.rgba` slots from a subject). For anything else, click it in the viewport or drag a box around it. The soft alpha with hair, motion blur and fine edges is written to `matte.*`. Green and blue screen keying is one click away in the same menu.

<p align="center">
  <img src="img/mattes-two-people.gif" alt="Two people in one shot, three panels: plate, matte.rgba in red and green, Cryptomatte in two colours" width="900">
</p>

> Two people, found by name: one `matte.rgba` slot and one Cryptomatte ID each. The hand in front of the soldier stays with the woman it belongs to.

**LTX Alpha** is the default engine for the soft edge. **LTX-2.5 with the alpha-gen IC-LoRA** runs once on the **whole frame** and decides by itself what the foreground is; each tracked object then takes the foreground nearest to it. One run whatever the number of objects, and no mask cuts the outline, so it keeps what trimap matting loses: semi-transparent motion blur, strands of hair, a shoulder the tracker missed. Props and people nobody tracked land in a `foreground.a` layer. For the one object that needs more pixels (small, far away, fine hair on the hero), pick **LTX Alpha crop** on it in the Masks tab: it gets its own run on a rectangle around it.

LTX runs in **your own ComfyUI** (the weights are not bundled; a one-click setup is in the works; until then, [here is what to install](ltx-comfyui.md)). Set its address in **Models > ComfyUI for LTX Alpha** and press **Test**. It checks the server, the nodes and the model files, and finds GGUF builds for smaller cards. Without ComfyUI the mattes come from ViTMatte (SAM finds the object, BiRefNet says where it is sure, ViTMatte resolves hair and blur), the log says so, and the run carries on.

<p align="center">
  <img src="img/matte-water.gif" alt="Two people wading in a lake, three panels: plate, soft matte with the splashes, and the two people over a flat colour" width="900">
</p>

> A run with the defaults, nothing painted, nothing clicked: plate, the `foreground.a` matte, and the comp over a flat colour.

## Geometry: depth in metres, normals, position

**Normals** come from **Marigold V2** (Apache-2.0): camera-space, frame by frame, with real structure in hair and faces. They need a 24 GB card and [their own install](#marigold-v2-its-own-install). Hair and busy backgrounds can shimmer; **Steady normals** (on by default in the app) calms most of the small wobble, following the motion, and keeps the detail. **NormalCrafter** is calmer and softer, and wants a 32 GB class card. On a smaller card there are no normals for now, and the app says so.

`P` is measured from the camera: X to the right, Y down, Z away from it. A tool that expects world-space position needs the solved camera applied first: flip `P.y` and `P.z`, then multiply by the camera's world matrix. The solved camera has no real-world scale of its own, so scale its move to metres to match `P`.

The tool fixes what a per-frame model gets wrong over a shot: one FOV per shot (from the camera track when there is one), a stabilised metric scale, letterbox bars cropped before the model sees them, sky flagged in `depth.confidence`.

Depth defaults to **Video Depth Anything** with **Real metres** on, because a defocus, a fog or a relight reads `Z` on every frame and needs it as calm as possible: Video Depth Anything gives the steadier shape, Depth Anything 3 gives the metres, and `P` follows, ready for the [UtilityRelight](user-guide.md#nuke-plugin--utilityrelight) node. The metres depend on the lens: a solved camera gives the best one, else LiteCalib reads it from the picture, so take them as an estimate. This depth is on the soft side (thin and distant detail is lost, so mattes stay the holdout), the frame by frame depth comes along as a `da3` layer, and a shot with no trustworthy metres (dense smoke, say) gets relative depth, flagged in the run report. When you need the sharpest single-frame depth instead, pick **Depth Anything 3** in Depth.

<p align="center">
  <img src="img/geometry-passes.gif" alt="Two people in a dark handheld shot, three panels: depth in metres, camera-space normals, camera-space position" width="900">
</p>

## Albedo, experimental

Albedo is the base colour of the plate with the lighting taken out, written to `albedo.rgb` in linear. [Marigold V2](https://github.com/huawei-bayerlab/marigold-v2) makes it (Apache-2.0, fine for paid work). The same install also gives **Marigold V2 - relative, through glass** in the Depth menu: a depth that looks through glass and water, relative and not in metres.

It works one frame at a time, so expect some flicker, more on water and on moving things. It is slow and wants a 24 GB card. Try a few frames first, with the frame range in **This shot**. How to install it is just below.

## Marigold V2, its own install

The normals, the albedo and the depth through glass all come from this one install. It runs in its own environment, about 70 GB on disk, and the installer does not set it up. Its makers support Linux; these are the steps for Windows. Open PowerShell in the folder where you want it:

```powershell
git clone https://github.com/huawei-bayerlab/marigold-v2
cd marigold-v2
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -e .
.venv\Scripts\python.exe scripts\download_assets.py --skip-datasets
setx LAAOV_MARIGOLD_V2_DIR "$PWD"
```

Then close the app and open it again. The Marigold V2 entries in the Passes tab no longer say "not installed". Before it starts, the app checks that the card has enough free memory: close ComfyUI and Nuke first. On Linux use the same steps with `.venv/bin/python`, and set `LAAOV_MARIGOLD_V2_DIR` in your shell.

## Camera track

Pick **Camera + point cloud** and the shot gets a matchmove: COLMAP structure-from-motion on the static background, with the moving objects found in the Masks tab (people, vehicles, animals) masked out. Something that moves and has no mask stays in the solve, so add it there first. You get a Nuke `Camera2`, the same camera as a `.usda` for other 3D software, a point cloud and the COLMAP model. With a depth pass in the same run the point cloud is dense and coloured from the plate, so the set is recognisable in the 3D viewer; without one it is the solve's feature points. Checked in Nuke 16 by reprojecting the solved points.

A camera needs parallax. When COLMAP registers only part of a shot, two fallbacks take over: a rotation-only solve for pans and locked-off shots, and a depth-anchored solve (Depth Anything 3 plus tracked corners) for fast handheld action. The depth-anchored camera is judged on held-out points it never saw during the solve and labelled **GOOD**, **WEAK** or **FAILED** in the Nuke node, with the error in pixels at a stated resolution; a FAILED one says "do not use" so it cannot end up in a comp by accident. The COLMAP camera gets the same verdict from an independent check, so a solve that drifted is caught even when its own error looks clean. Rotation-only cameras are judged the same way. Whatever happens to the camera, the other passes are still written.

## Splat background

Pick **Camera + point cloud + 3D background** and the camera plus the plate train a 3D Gaussian splat of the set, with the masked objects left out. Rendered back through the solved camera it shows what was behind the masked objects, plus a depth pass, wired into the comp. It is a soft rebuild, not a finished clean plate: good to start a patch from, or to see what the camera saw behind someone. It needs a GOOD or WEAK camera and some parallax; read [Camera track + Gaussian splat](gaussian_splat.md) before trusting one on a shot.
