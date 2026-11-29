# Conform to plate: an AI movie pinned back onto its real plate

An AI movie made from a real plate lives in that plate's world. Examples: a video-to-video edit, a crowd swap, a
VACE or SCAIL person replacement, or an image-to-video from one of its frames. Two things still drift:

1. **The camera.** The AI's camera wanders a few pixels or degrees from the real one. You can't track the AI movie
   on its own, and CG put into it slides.
2. **The person.** The diffusion model moves and reshapes the person it changed. Faces land 5–10 px off the actor's,
   and bodies 5–15 px off.

The Conform nodes fix both in ComfyUI:

| Node | Folder | Job |
|---|---|---|
| `AtlasConformMatch` | 13 · Conform | Find the plate frame the AI movie starts on. Fit each AI frame's warp onto its plate twin, on static ground only. |
| `AtlasConformWarp` | 13 · Conform | Apply the warps at full size: the AI movie in the real camera, with each plate twin beside it. |
| `AtlasDWPoseLoader` | 13 · Conform | DWPose whole-body (133 points: body, face, hands) from comfyui_controlnet_aux. |
| `AtlasSubjectConform` | 13 · Conform | Pin the AI-changed person back onto the actor, body and face. |
| `AtlasSTMapWrite` | 13 · Conform | Write the person warp as ST map EXRs for Nuke or Natron. |

**Workflows** (open them in ComfyUI):
- `docs/conform/atlas_conform_to_plate.json`: flat.
- `docs/conform/atlas_conform_to_plate_subgraph.json`: the same graph as one subgraph, `Atlas · Conform to plate`.
  - Inputs: AI images, plate images, anchor, pin_person, box, work_width.
  - Outputs: image, person, stmap_path, check, report.

Rebuild both with `python tools/build_conform_workflow.py`.

**Needs:**
- ComfyUI-VideoHelperSuite, for the example loaders only.
- comfyui_controlnet_aux, with its DWPose models downloaded: run its DWPose Estimator once, with bbox
  `yolox_l.onnx` and pose `dw-ll_ucoco_384_bs5.torchscript.pt`.
- scipy and opencv. ComfyUI already has both.

## 1. The ground warp

**How the twin is found.** AI frame *i* is placed beside plate frame *anchor + i*.
- `anchor` -1 searches for it. It counts verified SIFT matches between AI frame 0 and every 2nd plate frame, then
  looks 2 frames either side of the best.
- It scores those frames by homography inliers. Neighbouring frames of a moving camera match almost as well, but
  only the same moment fits one warp everywhere.

**The fit.** A homography is fitted on matches that agree with each other: mutual nearest neighbours, Lowe ratio
0.8, MAGSAC 1.5 px. What the AI added is not in the plate, so its matches don't agree and drop out.
- When the change is large (a whole crowd), wire `added_mask` (SAM3 on the AI movie) so its matches are left out.
- The fit runs on a `proxy_width` copy (default 1280) and is scaled to full size.

**Settings:**

| Setting | Value | Meaning |
|---|---|---|
| good warp | at least 40 inliers, median 1.5 px or less | otherwise the frame takes the nearest good warp ("held") |
| no warp | fewer than 12 matches | never a guess |
| not this plate | fewer than 60 verified matches on the best plate frame | the node refuses, with that message |
| mask grow | 8 px | around `added_mask` |

**When it fails:**
- The movie isn't from this plate.
- It is pure text-to-video.
- The AI moved the camera so far, with parallax, that one homography can't take it (the residual shows it).
- That last case needs a camera mode instead: posing each AI frame against a matchmove solve's 3D world.
  It needs a solved plate, so it isn't in these nodes.

## 2. The person (subject) warp

`AtlasSubjectConform` runs after the ground warp.

1. **Points.** DWPose finds the same 133 points on the actor (plate twin) and on the AI person (ground-warped AI
   frame), inside one tracked person box. Work is done at `work_width` (default 1920), because faces need the pixels.
2. **Smoothing.** The points are smoothed over time (Gaussian, sigma 1.5 frames) so detector jitter never reaches
   the warp.
3. **Warp.** A similarity fit on body and face points (RANSAC 4 px), then a thin-plate spline (smoothing 2.0) that
   pins every agreeing point onto the actor's.
   - The warp fades to zero 0.25 of the person's height past their points, and is pinned on the frame edge.
4. **Matte split.** Only the AI person's own pixels move. Where they were is filled from the plate, so the road
   behind never bends.
5. **Gate.** Every result is detected again. A frame the warp would make worse keeps the ground-only picture
   ("kept").
6. **Who.** The person the AI changed most is found across up to 12 frames of the shot, then followed forwards and
   backwards.
   - `box` (x0, y0, x1, y1 in the plate's pixels on the first frame) names one yourself.
   - When the AI changed nobody, the node passes through and says so in the report.

**Verdicts per frame:**
- **warped**: moved onto the actor.
- **kept**: the warp would have been worse.
- **none**: no person found, or too few points (fewer than 6).

**Outputs:**
- `image`: the conformed frames, float, at full size.
- `person`: where the moved person lands.
- `check`: plate | ground only | ground + person, cropped around the person, 540 high, labelled with the verdict and
  the face and body px before and after. Save it with Video Combine.
- `report`: the summary line, then JSON with per-frame verdicts and the px before and after per group.

### ST maps (`AtlasSTMapWrite`)

One 32-bit float EXR per frame, `<name>.####.exr` from `frame_offset` (1001), plus `<name>.json`.

| Channel | Meaning |
|---|---|
| R | s: the x the output pixel samples, 0–1 |
| G | t: the y it samples, 0–1, **t up** (Nuke and Natron STMap) |
| B | 0 |
| A | where the moved person lands (merge it over the ground-conformed plate) |

- Frames with no warp get the identity map, so the sequence has no holes.
- The maps are made at the work size, and STMap scales them to the plate.

In Nuke or Natron:
1. Read the ground-conformed AI movie and the ST maps.
2. Apply `STMap` (UV from rgb, channels `rgba`).
3. Merge the result over the ground-conformed movie with A. Where the person was, use the plate.

## 3. Numbers to expect

**Live, 30 Nov 2026,** these nodes outside ComfyUI on a test shot (an AI-replaced person in a driving shot,
81 frames, 1920 wide):
- ground: 81 of 81 frames warped from plate frame 48, median 0.09 px (an independent matchmove-based check found the same frame)
- person: the replaced person picked (frame 42); 52 of 81 frames warped, 2 kept, 27 none
  - face 8.6 → 0.9 px
  - body 11.4 → 3.1 px
  - hands 13.0 → 7.1 px
- run time: 528 s on one GPU, DWPose most of it

The same method on 29 Nov, across several test clips:

| Clip | Face (px) | Body (px) |
|---|---|---|
| SCAIL-2 person | 9.2 → 0.9 | 13.2 → 3.5 |
| VACE person | 6.8 → 1.1 | 6.6 → 2.5 |
| SCAIL-2 red coat | 4.2 → 0.6 | 4.5 → 2.2 |
| little drift | about the same | about the same, never worse (the gate) |

## 4. Known limits

- One person per node. Chain a second `AtlasSubjectConform` with its own `box`.
- No optical flow in the person warp. On VACE faces, flow reached 1.0 px against 1.2 px here, in the probe.
- No jitter score. Judge by eye on the check video.
- Close-up faces are untested.
- Where the AI changed the pose itself, the actor's pose wins, and the AI's difference shows as residue.
- DWPose's licence: the weights come through comfyui_controlnet_aux. Check its terms before commercial use.

## 5. Custom types

| Type | What |
|---|---|
| `CONFORM_WARPS` | dict with `anchor` {plate_frame, verified_matches}, `ai_proxy` and `real_proxy` [w, h], `ai_size`, `plate_size`, `summary`, and `frames`: per AI frame {ai_frame, twin_frame, warp {H 3x3 proxy px, inliers, matches, median_px, p90_px} or None, good}. |
| `ATLAS_DWPOSE` | dict with `detect(bgr, box)` returning (133×2 points, 133 scores), `find_people(bgr)` returning boxes, and `aux`. |
| `ATLAS_STMAP` | dict with `size` [w, h] (work size), `rows` (per-frame verdicts), `maps` {frame: D (H, W, 2) displacement: the result at p samples p + D(p)}, `mattes` {frame: (H, W, 2) uint8}, `box`, `summary`. |

The code lives in `atlas_camera/plate/conform.py` and `plate/subject.py`; the tests are `tests/test_conform_subject.py` (ported) and `tests/test_conform_nodes.py`.
