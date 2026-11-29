"""Comp Kit nodes: the professional glue around vanilla LTX.

Six nodes, menu folder "Atlas/12 · Comp". The generating stays in vanilla
LTX / Qwen nodes (IC-LoRAs for alpha-gen, clean-plate, in/outpaint, deblur;
Qwen Image Edit 2511 for keyframes). These do what a Nuke compositor needs
around that:

* AtlasLTXFit / AtlasLTXUnfit -- any still or clip into LTX's size and frame
  rules, and back out at the source size (image or matte).
* AtlasMatteRefine -- coarse mask (SAM3, BiRefNet, Alpha-Gen, depth layer)
  to a production alpha.
* AtlasPlateReturn -- grade match + regrain + feathered paste, so a render
  sits in the plate.
* AtlasPatchWrite -- premultiplied RGBA EXR whose dataWindow is the patch,
  so a Nuke Read places it; plus JSON, .nk and a Script Editor builder.
* AtlasTrackSummary -- SAM3 video tracks to per-person boxes (JSON) for
  picking people in a crowd.

Maths lives in ``atlas_camera/plate/comp.py`` and ``plate/exr_lite.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


def _idx(t, n):
    """Index a batch tensor to n frames, repeating its last frame."""
    import torch
    if t.shape[0] == n:
        return t
    return t[torch.clamp(torch.arange(n, device=t.device), max=t.shape[0] - 1)]


def _mask3(m):
    return m if m.dim() == 3 else m.unsqueeze(0)


def _fit_mask(m, h, w):
    import torch.nn.functional as F
    m = _mask3(m).float()
    if tuple(m.shape[1:]) != (h, w):
        m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
    return m


class AtlasLTXFit:
    """📐 Fit any still or clip to a video model's rules (LTX-2.5, or Wan 2.x via ``preset``).

    Scaled down (never up, never stretched) to fit max_width x max_height,
    padded right/bottom with mid grey to a multiple of ``align``, held to 8n+1
    frames. A single still is held for ``still_frames`` so the model sees a
    short static clip; AtlasLTXUnfit averages it back to one.

    Wire ``image`` into the IC-LoRA guide (LTXAddVideoICLoRAGuide /
    LTXVAddGuide), ``length`` / ``width`` / ``height`` into the empty latent,
    and ``fit`` into AtlasLTXUnfit after the decode.
    """

    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT", "ATLAS_LTX_FIT", "STRING")
    RETURN_NAMES = ("image", "length", "width", "height", "fit", "info")
    FUNCTION = "fit"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "A still or a clip (display-referred sRGB, as LTX sees it)."}),
            },
            "optional": {
                "still_frames": ("INT", {"default": 9, "min": 1, "max": 49, "step": 8,
                    "tooltip": "A single still is held this many frames (8n+1)."}),
                "max_width": ("INT", {"default": 1920, "min": 256, "max": 4096, "step": 32,
                    "tooltip": "LTX-2.5 IC-LoRAs are trained up to 1920x1088."}),
                "max_height": ("INT", {"default": 1088, "min": 256, "max": 4096, "step": 32}),
                "align": ("INT", {"default": 32, "min": 8, "max": 128, "step": 8,
                    "tooltip": "Pad to a multiple of this (32 for LTX)."}),
                "max_frames": ("INT", {"default": 145, "min": 9, "max": 1001, "step": 4,
                    "tooltip": "Refuse longer clips (Alpha-Gen card: at most 145). Split long shots."}),
                "preset": (["custom", "ltx", "wan 480p", "wan 720p"], {"default": "custom",
                    "tooltip": "custom: the widgets above (LTX rules, 8n+1). ltx: 1920x1088, /32, 8n+1, <=145. "
                               "wan 480p / 720p: Wan 2.x 14B (832x480 / 1280x720 box, /16, 4n+1, <=81 frames); "
                               "overrides the size, align and max_frames widgets."}),
            },
        }

    def fit(self, images, still_frames=9, max_width=1920, max_height=1088, align=32, max_frames=145,
            preset="custom"):
        from atlas_camera.plate.comp import fit_plan, fit_prepare
        n, h, w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        plan = fit_plan(n, w, h, max_w=int(max_width), max_h=int(max_height), still_frames=int(still_frames),
                        max_frames=int(max_frames), align=int(align),
                        preset=None if preset == "custom" else preset)
        out = fit_prepare(images, plan)
        info = (f"AtlasLTXFit [{plan['preset']}]: {n} frame(s) {w}x{h} -> {plan['held']} frames at "
                f"{plan['work'][0]}x{plan['work'][1]}, padded to {plan['padded'][0]}x{plan['padded'][1]}")
        return (out, plan["held"], plan["padded"][0], plan["padded"][1], plan, info)


class AtlasLTXUnfit:
    """📐 Undo AtlasLTXFit after the decode: padding off, held frames trimmed,
    back to the source size.

    mode **image**: the frames (clean plate, inpaint, relight, deblur).
    mode **matte**: an Alpha-Gen decode to a soft MASK (white = foreground);
    a still's held frames are averaged into one cleaner matte.
    """

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "info")
    FUNCTION = "unfit"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "VAE decode of the LTX latent (guides cropped)."}),
                "fit": ("ATLAS_LTX_FIT",),
                "mode": (["image", "matte"], {"default": "image"}),
            },
            "optional": {
                "channel": (["green", "red", "blue", "mean"], {"default": "green",
                    "tooltip": "matte mode: the channel that carries the matte."}),
                "still_average": ("BOOLEAN", {"default": True,
                    "tooltip": "matte mode, still input: average the held frames."}),
            },
        }

    def unfit(self, images, fit, mode="image", channel="green", still_average=True):
        import torch
        from atlas_camera.plate.comp import unfit_images, unfit_matte
        if mode == "matte":
            m = unfit_matte(images, fit, channel=channel, still_average=bool(still_average))
            img = m.unsqueeze(-1).repeat(1, 1, 1, 3)
        else:
            img = unfit_images(images, fit)
            m = torch.ones(img.shape[:3], dtype=img.dtype, device=img.device)
            if fit["still"] and bool(still_average):
                img = img[:1]
                m = m[:1]
        W, H = fit["size"]
        return (img, m, f"AtlasLTXUnfit: {mode}, {img.shape[0]} frame(s) back at {W}x{H}")


class AtlasMatteRefine:
    """🎭 Coarse mask to production alpha.

    Order: (1) ``soft_mask`` limited to the hard ``mask`` region (e.g. LTX
    Alpha-Gen's soft edges kept only on the SAM3 object -- one object's matte
    with real hair edges); (2) optional changed-region growth: blobs where
    ``render`` differs from ``plate`` that touch the mask; (2b) optional island
    cleanup (keep the largest blob + near ones); (3) exact disk
    grow / shrink; (4) edge snap to the plate (guided filter); (5) feather;
    (6) temporal smoothing; (7) invert.
    """

    RETURN_TYPES = ("MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("mask", "preview", "report")
    FUNCTION = "refine"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK", {"tooltip": "Coarse mask: SAM3, BiRefNet, Alpha-Gen, depth layer..."}),
            },
            "optional": {
                "soft_mask": ("MASK", {"tooltip": "Soft matte whose edges to keep inside `mask` "
                                                  "(e.g. AtlasLTXUnfit matte from Alpha-Gen)."}),
                "plate": ("IMAGE", {"tooltip": "Guide for edge snap; with `render`, enables changed-region."}),
                "render": ("IMAGE", {"tooltip": "Generated result, for changed-region growth."}),
                "soft_limit_px": ("INT", {"default": 12, "min": 0, "max": 256,
                    "tooltip": "How far outside `mask` the soft matte may reach."}),
                "changed_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "0 = off. Else grow over render-vs-plate differences above this that touch "
                               "the mask (subject got bigger, new hair, smoke)."}),
                "grow_px": ("INT", {"default": 0, "min": -256, "max": 256,
                    "tooltip": "Exact disk grow (+) or shrink (-)."}),
                "edge_snap_radius": ("INT", {"default": 0, "min": 0, "max": 64,
                    "tooltip": "0 = off. Guided filter radius snapping edges to the plate."}),
                "feather_px": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 128.0, "step": 0.5}),
                "temporal_frames": ("INT", {"default": 1, "min": 1, "max": 15, "step": 2,
                    "tooltip": "Average the matte over this many frames (kills chatter)."}),
                "invert": ("BOOLEAN", {"default": False}),
                "islands_px": ("INT", {"default": -1, "min": -1, "max": 4096,
                    "tooltip": "-1 = off. Else, per frame, keep the largest blob and blobs within this many px "
                               "of it; drop stray islands (a tracker's mask picking up someone else)."}),
                "hold_ends": ("BOOLEAN", {"default": False,
                    "tooltip": "Empty frames before the first / after the last masked frame hold that frame's "
                               "mask (a per-person window longer than the track)."}),
            },
        }

    def refine(self, mask, soft_mask=None, plate=None, render=None, soft_limit_px=12,
               changed_threshold=0.0, grow_px=0, edge_snap_radius=0, feather_px=2.0,
               temporal_frames=1, invert=False, islands_px=-1, hold_ends=False):
        import torch
        from atlas_camera.plate import comp
        m = _mask3(mask).float()
        n, h, w = m.shape
        steps = []
        if soft_mask is not None:
            s = _fit_mask(soft_mask, h, w)
            n = max(n, s.shape[0])
            m, s = _idx(m, n), _idx(s, n)
            limit = comp.grow((m > 0.5).float(), int(soft_limit_px))
            m = s * limit
            steps.append(f"soft inside hard (+{int(soft_limit_px)} px)")
        if plate is not None and render is not None and float(changed_threshold) > 0:
            n = max(n, render.shape[0])
            m = _idx(m, n)
            m = comp.changed_region(m, plate, render[:n], threshold=float(changed_threshold))
            steps.append(f"changed-region {float(changed_threshold):g}")
        if int(islands_px) >= 0:
            m = comp.keep_main_blob(m, int(islands_px))
            steps.append(f"islands {int(islands_px)}")
        if hold_ends:
            m = comp.hold_ends(m)
            steps.append("hold ends")
        if int(grow_px):
            m = comp.grow(m, int(grow_px))
            steps.append(f"grow {int(grow_px):+d}")
        if int(edge_snap_radius) > 0 and (plate is not None or render is not None):
            g = plate if plate is not None else render
            if tuple(g.shape[1:3]) == (h, w):
                m = comp.guided_refine(m, _idx(g, m.shape[0]), radius=int(edge_snap_radius))
                steps.append(f"edge snap r{int(edge_snap_radius)}")
        if float(feather_px) > 0:
            m = comp.feather(m, float(feather_px))
            steps.append(f"feather {float(feather_px):g}")
        if int(temporal_frames) > 1:
            m = comp.temporal_smooth(m, int(temporal_frames))
            steps.append(f"temporal {int(temporal_frames)}")
        if invert:
            m = 1.0 - m
            steps.append("invert")
        m = m.clamp(0, 1)
        preview = m.unsqueeze(-1).repeat(1, 1, 1, 3)
        cover = float((m > 0.5).float().mean()) * 100
        report = (f"AtlasMatteRefine: {m.shape[0]} frame(s) {w}x{h}, {cover:.1f}% covered; "
                  + (", ".join(steps) if steps else "pass-through"))
        return (m, preview, report)


class AtlasPlateReturn:
    """🧩 Put an LTX / Qwen result back into the plate so it sits there.

    1. With ``crop_region`` (from AtlasInpaintCrop) the render is the crop:
       it is resized to the region and everything below happens inside it.
    2. Grade match: per frame and channel, a tone curve (or gain + offset)
       fitted where render and plate should agree (outside the matte),
       robust, smoothed over time. Passes through if the set itself changed.
    3. Regrain: adds only the grain the render is missing.
    4. Feathered paste through the matte; outside it the plate is exact.

    ``rgb`` + ``alpha`` go to AtlasPatchWrite; ``comp`` is the review frame.
    Grade match and regrain follow Mickmumpitz Grade Match / Regrain (MIT).
    """

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("comp", "rgb", "alpha", "report")
    FUNCTION = "plate_return"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plate": ("IMAGE",),
                "render": ("IMAGE", {"tooltip": "Generated frames: full plate size, or the crop when "
                                                "crop_region is wired."}),
                "matte": ("MASK", {"tooltip": "Where the render replaces the plate (full frame, or crop "
                                              "size with crop_region)."}),
            },
            "optional": {
                "crop_region": ("ATLAS_CROP_REGION",),
                "grade": (["curve", "gain + offset", "offset only", "off"], {"default": "curve"}),
                "grade_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "regrain_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                    "tooltip": "0 = off. 1 = as much grain as the plate."}),
                "edge_feather_px": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 128.0, "step": 0.5}),
                "temporal_frames": ("INT", {"default": 9, "min": 1, "max": 99, "step": 2,
                    "tooltip": "Smooth the grade / grain measurement over this many frames."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1}),
            },
        }

    def plate_return(self, plate, render, matte, crop_region=None, grade="curve", grade_strength=1.0,
                     regrain_strength=1.0, edge_feather_px=3.0, temporal_frames=9, seed=0):
        import torch.nn.functional as F
        from atlas_camera.plate import comp
        n = int(render.shape[0])
        H, W = int(plate.shape[1]), int(plate.shape[2])
        pl = _idx(plate[..., :3].float(), n).to(render.device)
        if crop_region is not None and crop_region.get("mode") == "stabilize":
            return self._return_stabilized(pl, render, matte, crop_region, grade, grade_strength, regrain_strength,
                                           edge_feather_px, temporal_frames, seed)
        if crop_region is not None:
            x0, y0, x1, y1 = (int(crop_region[k]) for k in ("x0", "y0", "x1", "y1"))
        else:
            x0, y0, x1, y1 = 0, 0, W, H
        rh, rw = y1 - y0, x1 - x0
        # per-frame window positions (a tracked AtlasInpaintCrop), else fixed
        offs = comp.region_offsets(crop_region, n) if crop_region is not None else [(0, 0)] * n
        r = render[..., :3].float()
        if tuple(r.shape[1:3]) != (rh, rw):
            r = F.interpolate(r.permute(0, 3, 1, 2), size=(rh, rw), mode="bicubic",
                              align_corners=False).permute(0, 2, 3, 1).clamp(0, 1)
        m = _mask3(matte).float().to(r.device)
        if tuple(m.shape[1:]) == (H, W) and (rh, rw) != (H, W):
            m = comp.gather_crops(m, offs, rw, rh)
        m = _idx(_fit_mask(m, rh, rw), n)
        pc = comp.gather_crops(pl, offs, rw, rh)
        notes = []
        if grade != "off":
            r, ginfo = comp.grade_match(r, pc, m, fit=grade, temporal=int(temporal_frames),
                                        strength=float(grade_strength))
            notes.append("grade " + (f"{grade} (match {ginfo['match_mean']:.2f})" if ginfo["applied"]
                                     else "skipped: set changed, render kept"))
        if float(regrain_strength) > 0:
            r, rinfo = comp.regrain(r, pc, strength=float(regrain_strength), temporal=int(temporal_frames),
                                    seed=int(seed))
            notes.append(f"regrain +{rinfo['added_255']:.2f}/255 (sigma {rinfo['grain_sigma_px']})")
        a = comp.feather(m, float(edge_feather_px)) if float(edge_feather_px) > 0 else m
        rgb = comp.scatter_crops(pl, r, offs)
        alpha = comp.scatter_crops(pl.new_zeros((n, H, W)), a, offs)
        out = comp.over(rgb, alpha, pl)
        where = (f"tracked {rw}x{rh} window" if crop_region is not None and crop_region.get("frames")
                 else f"region {x0},{y0}-{x1},{y1}")
        report = (f"AtlasPlateReturn: {n} frame(s), {where} of {W}x{H}; "
                  + "; ".join(notes or ["no grade / grain"]))
        return (out.clamp(0, 1), rgb.clamp(0, 1), alpha.clamp(0, 1), report)


    @staticmethod
    def _return_stabilized(pl, render, matte, region, grade, grade_strength, regrain_strength, edge_feather_px,
                           temporal_frames, seed):
        """AtlasInpaintCrop bbox_mode=stabilize: grade + regrain in crop space against the plate resampled the same
        way, then inverse-warp render and matte back. Outside the warped matte the plate is exact."""
        import torch
        import torch.nn.functional as F
        from atlas_camera.plate import comp
        n, H, W = int(pl.shape[0]), int(pl.shape[1]), int(pl.shape[2])
        ch, cw = int(region["crop_h"]), int(region["crop_w"])
        r = render[..., :3].float()
        if tuple(r.shape[1:3]) != (ch, cw):
            r = F.interpolate(r.permute(0, 3, 1, 2), size=(ch, cw), mode="bicubic",
                              align_corners=False).permute(0, 2, 3, 1).clamp(0, 1)
        m = _mask3(matte).float().to(r.device)
        if tuple(m.shape[1:]) == (H, W):
            m = comp.stabilize_gather(_idx(m, n), region)
        else:
            m = _idx(_fit_mask(m, ch, cw), n)
        pc = comp.stabilize_gather(pl, region).to(r.device)
        notes = []
        if grade != "off":
            r, ginfo = comp.grade_match(r, pc, m, fit=grade, temporal=int(temporal_frames),
                                        strength=float(grade_strength))
            notes.append("grade " + (f"{grade} (match {ginfo['match_mean']:.2f})" if ginfo["applied"]
                                     else "skipped: set changed, render kept"))
        if float(regrain_strength) > 0:
            r, rinfo = comp.regrain(r, pc, strength=float(regrain_strength), temporal=int(temporal_frames),
                                    seed=int(seed))
            notes.append(f"regrain +{rinfo['added_255']:.2f}/255 (sigma {rinfo['grain_sigma_px']})")
        a = comp.feather(m, float(edge_feather_px)) if float(edge_feather_px) > 0 else m
        rgb, alpha = comp.stabilize_scatter(r, a.clamp(0, 1), region, H, W)
        rgb, alpha = rgb.to(pl.device), alpha.to(pl.device)
        rgb = torch.where(alpha.unsqueeze(-1) > 0, rgb, pl)                   # plate exact where alpha is 0
        out = torch.where(alpha.unsqueeze(-1) > 0, comp.over(rgb, alpha, pl), pl)
        sc = region["scales"]
        report = (f"AtlasPlateReturn: {n} frame(s), stabilized {cw}x{ch} crop (scale {min(sc):.2f}-{max(sc):.2f}, "
                  f"anchor frame {region.get('anchor')}) of {W}x{H}; " + "; ".join(notes or ["no grade / grain"]))
        return (out.clamp(0, 1), rgb.clamp(0, 1), alpha.clamp(0, 1), report)


_SAFE = re.compile(r"[^A-Za-z0-9_.-]")

#: The patch sidecar contract (`<prefix>.json`) any compositor can read: see docs/COMP_KIT.md.
PATCH_SCHEMA = "atlas.patch/1"


def _srgb_to_linear(x):
    import numpy as np
    x = np.clip(x, 0.0, None)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


class AtlasPatchWrite:
    """📤 Patches with alphas, ready for Nuke.

    Writes ``<prefix>.####.exr``: premultiplied RGBA whose **dataWindow is the
    patch bounding box** and displayWindow the plate, so a Nuke Read lands
    the patch in place with a tight bbox and no Transform. Pure-Python writer
    (half, ZIP) -- no OpenImageIO needed.

    Also writes ``<prefix>.json`` (bbox, frames, colour, premult),
    ``<prefix>.nk`` (Read nodes to paste into a script) and
    ``<prefix>_build.py`` (Script Editor: Read patch + plate, Merge over).
    Optional straight-alpha PNGs for review.
    """

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("folder", "report")
    FUNCTION = "write"
    OUTPUT_NODE = True
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Straight (unpremultiplied) RGB, plate size, e.g. "
                                               "AtlasPlateReturn rgb."}),
                "alpha": ("MASK", {"tooltip": "The patch alpha, e.g. AtlasPlateReturn alpha."}),
                "filename_prefix": ("STRING", {"default": "patch"}),
            },
            "optional": {
                "start_frame": ("INT", {"default": 1001, "min": 0, "max": 999999}),
                "bbox": (["union", "per frame", "full frame"], {"default": "union",
                    "tooltip": "union: one box for the shot (steady in Nuke). per frame: tightest box "
                               "each frame. full frame: no crop."}),
                "pad_px": ("INT", {"default": 8, "min": 0, "max": 512}),
                "colour": (["linear (from sRGB)", "as is"], {"default": "linear (from sRGB)",
                    "tooltip": "EXR is scene-linear by convention: convert ComfyUI's sRGB first."}),
                "pixel_type": (["half", "float"], {"default": "half"}),
                "also_png": ("BOOLEAN", {"default": False,
                    "tooltip": "Also write straight-alpha sRGB PNGs (full frame) for review."}),
                "plate_path": ("STRING", {"default": "",
                    "tooltip": "Optional plate file pattern (e.g. /shots/x/plate.####.exr) for the "
                               ".nk / builder."}),
            },
        }

    def write(self, image, alpha, filename_prefix="patch", start_frame=1001, bbox="union", pad_px=8,
              colour="linear (from sRGB)", pixel_type="half", also_png=False, plate_path=""):
        import numpy as np
        from atlas_camera.plate import exr_lite
        from atlas_camera.plate import nuke_text as nt
        from atlas_camera.plate.comp import mask_bbox

        n, H, W = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        a = _idx(_fit_mask(alpha, H, W), n).cpu()
        rgb = image[..., :3].float().cpu().numpy()
        am = a.numpy()
        prefix = _SAFE.sub("_", str(filename_prefix).strip() or "patch")
        folder = self._out_dir() / "atlas_comp" / prefix
        folder.mkdir(parents=True, exist_ok=True)
        pad = int(pad_px)

        def padded(box):
            if box is None:
                return None
            x0, y0, x1, y1 = box
            return max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)

        union = (0, 0, W, H) if bbox == "full frame" else padded(mask_bbox(a, mode="union"))
        boxes = []
        f0 = int(start_frame)
        for i in range(n):
            box = union if bbox != "per frame" else padded(mask_bbox(a[i:i + 1]))
            if box is None:                       # empty alpha: a 1x1 transparent pixel keeps the sequence whole
                box = (0, 0, 1, 1)
            x0, y0, x1, y1 = box
            c = rgb[i, y0:y1, x0:x1]
            al = am[i, y0:y1, x0:x1]
            if colour.startswith("linear"):
                c = _srgb_to_linear(c)
            pm = c * al[..., None]
            exr_lite.write_exr(
                str(folder / f"{prefix}.{f0 + i:04d}.exr"),
                {"R": pm[..., 0], "G": pm[..., 1], "B": pm[..., 2], "A": al},
                data_window=(x0, y0), display_size=(W, H), pixel_type=pixel_type, compression="zip",
                attrs={"atlas:premultiplied": ("int", 1),
                       "atlas:colorspace": ("string", "lin_rec709" if colour.startswith("linear") else "srgb"),
                       "atlas:source": ("string", "Atlas Camera AtlasPatchWrite")})
            boxes.append([int(x0), int(y0), int(x1), int(y1)])
            if also_png:
                self._png(folder / f"{prefix}_review.{f0 + i:04d}.png", rgb[i], am[i])
        f1 = f0 + n - 1
        seq = (folder / f"{prefix}.####.exr").as_posix()
        meta = {"schema": PATCH_SCHEMA, "origin": "top-left, pixels, [x0, y0, x1, y1) exclusive ends",
                "sequence": seq, "first": f0, "last": f1, "format": [W, H], "bbox_mode": bbox,
                "bbox_union": list(union) if union else None, "bbox_per_frame": boxes,
                "premultiplied": True, "colorspace": "lin_rec709" if colour.startswith("linear") else "srgb",
                "pixel_type": pixel_type, "plate": str(plate_path or "")}
        (folder / f"{prefix}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        (folder / f"{prefix}.nk").write_text(self._nk(nt, seq, f0, f1, str(plate_path or "")), encoding="utf-8")
        (folder / f"{prefix}_build.py").write_text(self._builder(nt, meta), encoding="utf-8")
        (folder / f"{prefix}_natron.py").write_text(self._natron(nt, meta), encoding="utf-8")
        report = (f"AtlasPatchWrite: {n} EXR(s) {seq} [{f0}-{f1}], {W}x{H} format, bbox {bbox} "
                  f"{list(union) if union else 'empty'}, premultiplied {meta['colorspace']} {pixel_type}; "
                  f".json ({PATCH_SCHEMA}) + .nk + _build.py (Nuke) + _natron.py (Natron) beside them.")
        return {"ui": {"text": [report]}, "result": (folder.as_posix(), report)}

    @staticmethod
    def _out_dir() -> Path:
        try:
            import folder_paths
            return Path(folder_paths.get_output_directory())
        except Exception:  # noqa: BLE001 - outside ComfyUI (tests, CLI)
            return Path.cwd() / "output"

    @staticmethod
    def _png(path, rgb, a):
        import numpy as np
        try:
            from PIL import Image
        except ImportError:  # pragma: no cover - ComfyUI ships Pillow
            return
        arr = np.concatenate([np.clip(rgb, 0, 1), np.clip(a, 0, 1)[..., None]], -1)
        Image.fromarray((arr * 255 + 0.5).astype(np.uint8), "RGBA").save(str(path))

    @staticmethod
    def _nk(nt, seq, f0, f1, plate):
        def read(path, name, x):
            return (f"Read {{\n inputs 0\n file {nt.nk_str(path)}\n first {f0}\n last {f1}\n"
                    f" origfirst {f0}\n origlast {f1}\n on_error black\n name {nt.nk_name(name)}\n"
                    f" xpos {x}\n ypos 0\n}}")
        parts = ["# Atlas Camera AtlasPatchWrite. Premultiplied RGBA; bbox placed by the EXR dataWindow.",
                 "# Merge (over) this Read onto the plate. Run the _build.py in the Script Editor to wire it."]
        if plate:
            parts.append(read(plate, "Read_plate", 0))
        parts.append(read(seq, "Read_patch", 150))
        return "\n".join(parts) + "\n"

    @staticmethod
    def _builder(nt, meta):
        return ("# Atlas Camera AtlasPatchWrite: paste into Nuke's Script Editor and run.\n"
                "import json\nimport nuke\n"
                f"cfg = {nt.py_literal(meta)}\n"
                "patch = nuke.nodes.Read(file=cfg['sequence'], first=cfg['first'], last=cfg['last'],\n"
                "                        origfirst=cfg['first'], origlast=cfg['last'], on_error='black')\n"
                "patch.setName('Read_patch')\n"
                "if cfg['plate']:\n"
                "    plate = nuke.nodes.Read(file=cfg['plate'], first=cfg['first'], last=cfg['last'],\n"
                "                            origfirst=cfg['first'], origlast=cfg['last'])\n"
                "    plate.setName('Read_plate')\n"
                "    over = nuke.nodes.Merge2(operation='over')\n"
                "    over.setInput(0, plate)   # B\n"
                "    over.setInput(1, patch)   # A\n"
                "    over.setName('Patch_over_plate')\n")

    @staticmethod
    def _natron(nt, meta):
        """Natron 2.5 script: Read patch (+ plate) -> Merge over. Run it from Natron's Script Editor, or headless:
        set ATLAS_NATRON_OUT=<path.####.exr> (optionally ATLAS_NATRON_FIRST / _LAST) and run
        `NatronRenderer <this file>` to render the comp; tools/natron_patch_check.py does that and diffs it."""
        return ("# Atlas Camera AtlasPatchWrite: Natron (Script Editor, or NatronRenderer this_file.py).\n"
                "# Headless: ATLAS_NATRON_OUT=out.####.exr [ATLAS_NATRON_FIRST/_LAST] renders the comp.\n"
                "import json\nimport os\nfrom NatronEngine import natron\n"
                f"cfg = {nt.py_literal(meta)}\n"
                "app = natron.getActiveInstance()\n\n\n"
                "def read(path, name):\n"
                "    r = app.createNode('fr.inria.built-in.Read')\n"
                "    r.setScriptName(name)\n"
                "    p = r.getParam('filename')\n"
                "    p.setValue(path)\n"
                "    p.reloadFile()   # resolves the #### sequence and its layers\n"
                "    return r\n\n\n"
                "patch = read(cfg['sequence'], 'Read_patch')   # premultiplied RGBA; dataWindow places it\n"
                "out_node = patch\n"
                "if cfg['plate']:\n"
                "    plate = read(cfg['plate'], 'Read_plate')\n"
                "    over = app.createNode('net.sf.openfx.MergePlugin')   # inputs: 0 = B, 1 = A\n"
                "    over.setScriptName('Patch_over_plate')\n"
                "    over.connectInput(0, plate)\n"
                "    over.connectInput(1, patch)\n"
                "    out_node = over\n"
                "target = os.environ.get('ATLAS_NATRON_OUT')\n"
                "if target:\n"
                "    w = app.createNode('fr.inria.built-in.Write')\n"
                "    w.getParam('filename').setValue(target)\n"
                "    w.getParam('frameRange').setValue(2)   # manual\n"
                "    w.getParam('firstFrame').setValue(int(os.environ.get('ATLAS_NATRON_FIRST', cfg['first'])))\n"
                "    w.getParam('lastFrame').setValue(int(os.environ.get('ATLAS_NATRON_LAST', cfg['last'])))\n"
                "    w.connectInput(0, out_node)\n")


class AtlasTrackSummary:
    """🧑‍🤝‍🧑 Who is where: SAM3 video tracks to JSON, for picking people.

    Takes the ComfyUI core ``SAM3_VideoTrack`` output and writes
    ``atlas_tracks/<prefix>.json`` (schema ``atlas.tracks/1``): per track id
    its first/last frame, size and a box per frame in plate pixels. A UI (Atlas
    Plate's Crowd tab) draws those boxes over the preview so people are
    clicked, not typed. Ids are the same indices ``SAM3_TrackToMask`` takes.
    """

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("tracks_json", "report")
    FUNCTION = "summarise"
    OUTPUT_NODE = True
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "track_data": ("SAM3_TRACK_DATA", {"tooltip": "SAM3_VideoTrack output."}),
                "filename_prefix": ("STRING", {"default": "tracks"}),
            },
            "optional": {
                "min_frames": ("INT", {"default": 3, "min": 1, "max": 100000,
                    "tooltip": "Leave out tracks seen in fewer frames (flicker detections)."}),
            },
        }

    def summarise(self, track_data, filename_prefix="tracks", min_frames=3):
        import numpy as np
        import torch
        from atlas_camera.plate.comp import track_summary

        H, W = (int(v) for v in track_data["orig_size"])
        packed = track_data.get("packed_masks")
        if packed is None:
            masks = np.zeros((int(track_data.get("n_frames", 0)), 0, 1, 1), bool)
        else:
            bits = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=packed.device)
            masks = (packed.unsqueeze(-1) & bits).bool().view(*packed.shape[:-1], -1).cpu().numpy()
        info = track_summary(masks, H, W, min_frames=int(min_frames))
        prefix = _SAFE.sub("_", str(filename_prefix).strip() or "tracks")
        folder = AtlasPatchWrite._out_dir() / "atlas_tracks"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{prefix}.json"
        text = json.dumps(info, indent=1)
        path.write_text(text, encoding="utf-8")
        ids = ", ".join(f"{t['id']} (f{t['first']}-{t['last']}, ~{t['median_height_px']}px)" for t in info["tracks"])
        report = f"AtlasTrackSummary: {len(info['tracks'])} track(s) over {info['n_frames']} frames: {ids or 'none'}"
        return {"ui": {"text": [report],
                       "atlas_files": [{"filename": path.name, "subfolder": "atlas_tracks", "type": "output"}]},
                "result": (text, report)}
