# Comp Kit: Nuke-ready passes from LTX and Qwen

The Comp Kit turns ComfyUI generations into things a compositor can drop
into Nuke: soft alpha mattes, clean plates, relit or re-dressed patches, and
rack-focus passes. All of them are written as premultiplied RGBA EXRs that
land in the right place in Nuke on their own.

The generating is done by vanilla nodes: LTX-2.5 IC-LoRAs and Qwen Image Edit
2511. Atlas Camera adds the comp work around them:

| Node | Folder | Job |
|---|---|---|
| `AtlasLTXFit` / `AtlasLTXUnfit` | 12 · Comp | Fit any still or clip to LTX's rules (inside 1920x1088, multiple of 32, 8n+1 frames) and back. Unfit's `matte` mode turns an Alpha-Gen decode into a soft MASK. |
| `AtlasMatteRefine` | 12 · Comp | Coarse mask to production alpha: soft edges kept inside the object, changed-region growth, exact grow/shrink, edge snap, feather, temporal smoothing. |
| `AtlasPlateReturn` | 12 · Comp | Grade match (measured where nothing changed), regrain, feathered paste. Outside the matte the plate is exact. |
| `AtlasPatchWrite` | 12 · Comp | `<prefix>.####.exr`, `.json`, `.nk`, `_build.py` under `output/atlas_comp/<prefix>/`. |
| `AtlasInpaintCrop` / `AtlasInpaintStitch` | 07 | Crop around the mask before the model. `bbox_mode=track` follows a moving subject. |
| `AtlasDefocus` | 08 | Depth defocus with rack focus, edge-safe FG, and a `coc` pass. |
| `AtlasSAM3Mask`, `AtlasDepthLayerMask`, `AtlasPlaneMattes`, `AtlasDepthAnything` | 03 / 04 / 05 | Masks and depth feeding the above. |

No pip install is needed: the new code uses torch and numpy only, and the EXR
writer is pure Python.

## The compositor's list, task by task

Every recipe ends in `AtlasPlateReturn`, then `AtlasPatchWrite`.

### 1. Alpha mattes for everything
1. `AtlasLTXFit` (plate).
2. LTX-2.5 + `ltx-2.5-22b-ic-lora-alpha-gen-0.9` as the IC-LoRA guide: empty prompt, LoRA 1.0, guide strength 1.0, single stage, at most 145 frames.
3. Decode, then `AtlasLTXUnfit` mode `matte`. This gives a soft matte of every foreground element.
4. To get one object, run `AtlasSAM3Mask` (or cinestyle's `CS Video Segment` for a tracked video mask) with a text prompt. Feed it to `AtlasMatteRefine` as `mask`, with the Alpha-Gen matte as `soft_mask`. The result is that object with Alpha-Gen's hair-level edges.
5. Depth slices come from `AtlasDepthLayerMask`. A quick still matte comes from ComfyUI core `RemoveBackground` (BiRefNet).
6. `AtlasPatchWrite`: plate RGB as `image`, the matte as `alpha`.

### 2. Paint out
1. Mask the object (SAM3), then `AtlasMatteRefine` with `grow_px` of about 8–16.
2. `AtlasInpaintCrop`: `bbox_mode` union (static object) or track (moving object), `align` 32, `prefill` pushpull.
3. `AtlasLTXFit`, then LTX + `ltx-2.5-22b-ic-lora-clean-plate-1.0` (or `ltx-2.3-22b-ic-lora-in-outpainting-0.9`, which also loads on 2.5). Use the `LTXVInpaintPreprocess` wiring from the atlas-vfx `ltx_reshoot_inpaint` graph.
4. `AtlasLTXUnfit`, then `AtlasPlateReturn`, wiring `crop_region` from step 2.

### 3. Remove a window from the background
Same as paint out. The mask comes from SAM3 "window", or from `AtlasPlaneMattes` for a flat wall. Use the in-outpainting IC-LoRA with a prompt describing what should be there ("brick wall, no window").

### 4. Relight that matches
Relight keyframes with Qwen Image Edit 2511, then let LTX carry the light through the shot.
1. Take the FIRST / MIDDLE / LAST frames of the shot.
2. Relight each one with Qwen Image Edit 2511, choosing one of:
   - `Qwen-Image-Edit-2509-Light-Migration` with the target plate or a light reference as image 2. This one matches the plate.
   - `Qwen-Edit-Relight` / `Multi-Angle-Lighting` for a described light.
   - `Qwen-Edit-2511_LightingRemap_Alpha0.2`: paint colour blocks on the frame as virtual lights. Trigger: `根据图中是色块方向和颜色打光，并移除色块。`, strength 1.0, about 10 steps. Put the blocks in the same place on all three keyframes.
3. Render with LTX-2.5, pinned with `LTXVAddGuide` at first / middle / last, plus the union-control IC-LoRA (depth) to hold structure.
4. `AtlasPlateReturn` with grade `off` inside the relit subject. Use grade match only when the relight is local.

Note: LightingRemap is an Alpha release. Its card says it is not recommended for final commercial output, and it can leave block residue. The subject-matte paste in step 4 drops that residue.

### 5. Change focus from FG to BG
1. If the background is soft, sharpen it first with LTX + `ltx-2.5-22b-ic-lora-deblur-0.9`.
2. Depth per frame: `AtlasDepthAnything` or a video depth model.
3. Subject matte: SAM3 + `AtlasMatteRefine`.
4. `AtlasDefocus` with `depth_frames`, `subject_matte`, `focus_mode` fg -> bg, rack frames and `strength_px`. Edge-safe mode is on whenever a matte is wired.
5. Write the result with `AtlasPatchWrite`. Write `coc` (pixels / 64) too, so the comper can redo it with ZDefocus.

### 6. Change clothing
1. SAM3 "jacket" (the garment), then `AtlasMatteRefine` (grow a little).
2. `AtlasInpaintCrop` with `bbox_mode=track`, so the person stays large in the crop.
3. Qwen Image Edit 2511 on the first crop frame, with a cast or wardrobe reference as image 2.
4. `AtlasLTXFit`, then LTX with the edited frame as an `LTXVAddGuide` at frame 0, plus the union-control IC-LoRA (pose or depth of the crop).
5. `AtlasLTXUnfit`, then `AtlasPlateReturn` through the garment matte. Only the garment changes.

### 7. Patches with alphas
`AtlasPatchWrite` writes, for every shot:
- `<prefix>.####.exr`: premultiplied RGBA, half float, ZIP. The **dataWindow** is the patch box and the **displayWindow** is the plate format, so a Nuke Read lands it in place with a tight bbox and no Transform needed. By default it is converted from ComfyUI's sRGB to scene-linear Rec.709.
- `<prefix>.json`: the hand-off contract (`atlas.patch/1`, below). Frame range, box per frame, colourspace, premultiplied flag.
- `<prefix>.nk`: Read nodes to paste into a Nuke script.
- `<prefix>_build.py`: run it in Nuke's Script Editor to get the patch and plate Reads plus a `Merge (over)`.
- `<prefix>_natron.py`: the same for [Natron](https://natrongithub.github.io/): run it in the Script Editor, or headless
  with `NatronRenderer <prefix>_natron.py`. Set `ATLAS_NATRON_OUT=out.####.exr` to have it render the comp.

`bbox=union` keeps one steady box for the shot. `per frame` gives the tightest box each frame.

### Any compositor: the `atlas.patch/1` contract

A compositor other than Nuke or Natron needs no scripts. Everything is in standard OpenEXR plus the JSON:

| Field | Meaning |
|---|---|
| `schema` | `"atlas.patch/1"` |
| `sequence` | `<folder>/<prefix>.####.exr` (4-digit frame numbers) |
| `first`, `last` | frame range, inclusive (default starts at 1001) |
| `format` | `[width, height]` of the plate: the EXR displayWindow |
| `bbox_mode` | `union` (one box), `per frame`, or `full frame` |
| `bbox_union` | `[x0, y0, x1, y1]`, the shot box |
| `bbox_per_frame` | one `[x0, y0, x1, y1]` per frame, in frame order |
| `origin` | box convention: top-left origin, pixels, x1 / y1 exclusive. This is the EXR convention; flip y for a bottom-left compositor: `y_bl = height - y1` |
| `premultiplied` | always `true`: RGB is already multiplied by A |
| `colorspace` | `lin_rec709` (scene-linear, converted from ComfyUI's sRGB) or `srgb` |
| `pixel_type` | `half` or `float`; channels `R G B A`, ZIP compression |
| `plate` | the plate path given to the node, or `""` |

A reader that honours the EXR dataWindow needs no extra work: read the file and merge it over the plate. A reader
that ignores it can place the pixels at `bbox_per_frame[i]` (x0, y0) instead. The header also carries
`atlas:premultiplied` and `atlas:colorspace`.

### Checking a delivery in a real compositor

`tools/natron_patch_check.py <patch folder>` renders the patch through NatronRenderer and compares every pixel
against the EXRs, both placed on the format by their own windows. PASS means the same placement and the same pixels,
so Natron stands in for Nuke and for any compositor that follows the OpenEXR rules. Set `NATRON_RENDERER` to
NatronRenderer(.exe), or pass `--natron`. With that variable set, `pytest tests/test_comp_kit.py` runs the same check.

## Install checklist

1. `cd ComfyUI/custom_nodes/atlas-camera && git pull`, then restart ComfyUI.
2. Models, all user-downloaded:
   - LTX-2.5 IC-LoRAs: alpha-gen, clean-plate, deblur, union-control
   - LTX-2.3 IC-LoRAs: in-outpainting, relight (optional)
   - Qwen Image Edit 2511, the 2511 Lightning 4-step LoRA, and the relight LoRAs above
   - SAM3 (gated on Hugging Face; see INSTALL.md)
   - BiRefNet (ComfyUI core RemoveBackground)
3. Optional packs:
   - [cinestyle](https://github.com/chflame163/ComfyUI_CineStyle): `CS Video Segment` for tracked video masks
   - [Mickmumpitz nodes](https://github.com/mickmumpitz/ComfyUI-Mickmumpitz-Nodes): `Plate Align`, placed before `AtlasPlateReturn` when LTX drifts the image by a pixel or two
   - [comfyui-hrnodes](https://github.com/hashu786/comfyui-hrnodes): `LTX Multi IC-LoRA` to stack two IC-LoRAs, for example clean-plate + union-control
4. Licences: the LTX IC-LoRAs fall under the LTX Community License, which needs a paid licence above $10M revenue. Check each Qwen LoRA's card. Atlas Camera itself is MIT.
