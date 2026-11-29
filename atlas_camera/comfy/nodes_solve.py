"""Atlas ComfyUI nodes — solve group.

Extracted verbatim from nodes.py during modularization; no behavior
change. Registered/exported via atlas_camera.comfy.node_registry.
"""
from __future__ import annotations

import copy
import io
import json
import math
import os
from pathlib import Path
from typing import Any
from atlas_camera.core.camera_spec import CameraSpec
from atlas_camera.core.io import load_solve_json
from atlas_camera.core.solver import solve_from_constraints, solve_still_image
from atlas_camera.importers.usd_camera_loader import USDCameraLoader

from atlas_camera.comfy.gate import Gate
from atlas_camera.comfy.node_helpers import (
    _ASSESS_OUTPUT_SLOTS,
    _ATLAS_ASSESS_CACHE,

    _DEPTH_MODEL_CHOICES,
    _project_routed_dir,
    _clone_solve_with_metadata,
    _depth_map_for_solve,
    _extrinsics_from_view,
    _image_tensor_to_preview_b64,
    _pil_to_image_tensor,
    _recompute_horizon_line,
    _reference_id_choices,
    _require_numpy,
    _require_torch,
    _resolve_raw_hints,
    _save_image_tensor_to_tmp,
    _solve_summary,
    _stamp_raw_provenance,
)
from atlas_camera.comfy.nodes_viewport import AtlasDebugReport


# ---------------------------------------------------------------------------
# Existing nodes (unchanged)
# ---------------------------------------------------------------------------

class AtlasUSDCameraLoader:
    RETURN_TYPES = ("ATLAS_CAMERA",)
    FUNCTION = "load"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "usd_path": ("STRING", {"default": ""}),
                "image_width": ("INT", {"default": 1920, "min": 1}),
                "image_height": ("INT", {"default": 1080, "min": 1}),
            }
        }

    def load(self, usd_path, image_width, image_height):
        return (USDCameraLoader().load(usd_path, image_size=(image_width, image_height)),)


class AtlasRegisterPlate:
    """Register a projection plate for float-safe final handoff.

    The IMAGE passes through unchanged. The ATLAS_PLATE_REF carries a durable
    file path/colorspace when supplied; if no path is supplied it is explicitly
    marked proxy-only so exporters do not mistake a browser/JPEG preview for
    final EXR data.
    """

    RETURN_TYPES = ("IMAGE", "ATLAS_PLATE_REF")
    RETURN_NAMES = ("image", "plate_ref")
    FUNCTION = "register"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "plate_path": ("STRING", {"default": "",
                    "tooltip": "Original/final plate path, ideally EXR 16f/32f. Leave blank to mark this as proxy-only."}),
                "colorspace": ("STRING", {"default": "ACEScg",
                    "tooltip": "Source plate colorspace for Nuke/Maya/OCIO handoff."}),
                "bit_depth": ("STRING", {"default": "auto",
                    "tooltip": "Descriptive bit depth, e.g. 16f, 32f, 10-bit, 8-bit, or auto."}),
                "role": (["source", "patch", "clean_plate", "matte", "proxy"], {"default": "source"}),
                "lut_path": ("STRING", {"default": ""}),
            },
        }

    def register(self, image, plate_path="", colorspace="ACEScg", bit_depth="auto", role="source", lut_path=""):
        from atlas_camera.core.schema import AtlasPlateRef

        path = str(plate_path or "").strip() or None
        suffix = Path(path).suffix.lower() if path else ""
        inferred_depth = bit_depth if bit_depth and bit_depth != "auto" else (
            "16f/32f" if suffix == ".exr" else "8-bit/proxy"
        )
        plate_ref = AtlasPlateRef(
            image_path=path,
            preview_b64=_image_tensor_to_preview_b64(image, quality=85),
            colorspace=colorspace or "ACEScg",
            bit_depth=inferred_depth,
            role=role or "source",
            is_proxy=not bool(path),
            lut_path=(str(lut_path).strip() or None),
            metadata={
                "path_exists": bool(path and Path(path).is_file()),
                "registered_from": "AtlasRegisterPlate",
            },
        )
        return (image, plate_ref)


class AtlasDeband:
    """🎚 Model-free debanding for 8-bit-born plates (AI images, JPEGs).

    Gradient-gated smoothing: only quantization PLATEAUS (local luma gradient
    below ``band_threshold`` 8-bit steps) are touched; real edges gate to zero
    and pass through bit-exact. The correction is range-clamped to a few
    banding steps so nothing can bleed across an edge, and the whole pipeline
    is float-safe (never quantizes, never clamps HDR >1 values).

    Place BEFORE AtlasRegisterPlate / projection / the sky dome. Deliberately
    takes and returns IMAGE only — it cannot touch an ATLAS_PLATE_REF, so a
    debanded tensor can never masquerade as the registered final plate (P0
    trust tier). If you deband, register the debanded file you save yourself,
    or accept that the registered path refers to the un-debanded original.
    """

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "deband"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {
                "strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "band_threshold": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 8.0, "step": 0.5,
                                             "tooltip": "Largest luma step (8-bit LSB units) still "
                                             "treated as banding. Raise for heavily compressed "
                                             "sources, lower to protect subtle texture."}),
                "radius_px": ("INT", {"default": 24, "min": 2, "max": 128}),
                "preserve_detail": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                              "tooltip": "Sharpens the edge gate: 1.0 = most "
                                              "conservative (touches only clear plateaus)."}),
                "add_grain": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.15, "step": 0.005,
                                        "tooltip": "Triangular dither on gated pixels to break "
                                        "residual contours."}),
            },
        }

    def deband(self, image, strength=0.5, band_threshold=2.0, radius_px=24,
               preserve_detail=0.5, add_grain=0.0):
        from atlas_camera.plate.deband import deband_plate
        torch = _require_torch()
        np = _require_numpy()
        frames = []
        for i in range(image.shape[0]):
            arr = image[i].detach().cpu().numpy().astype(np.float32)
            frames.append(deband_plate(
                arr, strength=float(strength), band_threshold_lsb=float(band_threshold),
                radius_px=int(radius_px), preserve_detail=float(preserve_detail),
                grain=float(add_grain), seed=i))
        out = torch.from_numpy(np.stack(frames, axis=0))
        report = (f"AtlasDeband: strength {float(strength):.2f}, threshold "
                  f"{float(band_threshold):g} LSB, radius {int(radius_px)} px, "
                  f"detail gate {float(preserve_detail):.2f}, grain {float(add_grain):g}. "
                  "Float-safe (no quantize/clamp); edges pass through bit-exact. "
                  "Note: IMAGE-only — the registered plate path (if any) still refers "
                  "to the un-debanded file.")
        return (out, report)


class AtlasGrade:
    """🎨 Nuke-style grade: lift / gamma / gain + saturation + mix.

    For matching an AI patch or clean plate to the source before projection —
    the two-knob fix that shouldn't need a Nuke round trip. Scene-linear
    float-safe (plate/grade.py): highlights never clamp, negative linear
    values skip the gamma pow, alpha passes through UNGRADED, and identity
    knobs are an exact no-op. IMAGE-only — cannot touch an ATLAS_PLATE_REF
    (the registered plate path still refers to the ungraded file).
    """

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "grade"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {
                "lift": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.005}),
                "gamma": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 5.0, "step": 0.01}),
                "gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.01}),
                "saturation": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01}),
                "mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    def grade(self, image, lift=0.0, gamma=1.0, gain=1.0, saturation=1.0, mix=1.0):
        from atlas_camera.plate.grade import grade_plate
        torch = _require_torch()
        np = _require_numpy()
        frames = [grade_plate(image[i].detach().cpu().numpy(),
                              lift=float(lift), gamma=float(gamma), gain=float(gain),
                              saturation=float(saturation), mix=float(mix))
                  for i in range(image.shape[0])]
        out = torch.from_numpy(np.stack(frames, axis=0))
        report = (f"AtlasGrade: lift {float(lift):+.3f}, gamma {float(gamma):.2f}, "
                  f"gain {float(gain):.2f}, saturation {float(saturation):.2f}, "
                  f"mix {float(mix):.2f}. Float-safe (no clamp); alpha untouched.")
        return (out, report)


class AtlasDefocus:
    """🌫 Depth-driven defocus, with rack focus for video.

    Thin-lens CoC -- ``strength_px * |1 - focus/z|`` against the SHARED
    metric ATLAS_DEPTH_MAP (focus in METRES; 0 = median depth), or, with
    ``depth_frames``, per-frame RELATIVE depth from a video depth model
    (Depth Anything etc.), where the thin lens is linear in disparity and
    focus is a 0-1 depth value.

    Rack focus: ``focus_mode`` fg -> bg / bg -> fg picks the two focus values
    from the depth (FG = the subject_matte, or the nearest 10%), and racks
    between them from ``rack_start_frame`` to ``rack_end_frame`` (eased).
    manual racks from focus_distance_m to focus_end (focus_end 0 = no rack).

    Edge-safe (on when ``subject_matte`` is wired): the background is filled
    behind the subject before it is blurred, and the subject is blurred and
    laid back on top -- no sharp-FG halo over a soft BG, the classic gather
    artifact. ``coc`` (pixels / 64, as a MASK) lets the comper drive ZDefocus.
    """

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "MASK")
    RETURN_NAMES = ("image", "coc_preview", "report", "coc")
    FUNCTION = "defocus"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "depth": ("ATLAS_DEPTH_MAP",),
                "focus_distance_m": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10000.0,
                    "step": 0.1, "tooltip": "Focus (start of a rack). Metres with `depth`, 0-1 depth value "
                                            "with `depth_frames`. 0 = auto (median)."}),
                "strength_px": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 64.0, "step": 0.5,
                    "tooltip": "CoC at the infinity limit (metric) / per unit depth (relative), pixels."}),
                "levels": ("INT", {"default": 6, "min": 2, "max": 12}),
                # Comp Kit 2026-11-28, appended last so saved graphs keep their values.
                "depth_frames": ("IMAGE", {"tooltip": "Per-frame relative depth (video depth model). "
                                                      "Overrides `depth`."}),
                "subject_matte": ("MASK", {"tooltip": "The foreground subject: picks the FG focus and turns "
                                                      "on edge-safe compositing."}),
                "focus_mode": (["manual", "fg -> bg", "bg -> fg"], {"default": "manual"}),
                "focus_end": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10000.0, "step": 0.01,
                    "tooltip": "manual mode: focus at the end of the rack. 0 = no rack."}),
                "rack_start_frame": ("INT", {"default": 0, "min": 0, "max": 100000}),
                "rack_end_frame": ("INT", {"default": 0, "min": 0, "max": 100000,
                    "tooltip": "0 = the last frame."}),
                "ease": ("BOOLEAN", {"default": True, "tooltip": "Smoothstep the rack, like a focus puller."}),
                "near_is_bright": ("BOOLEAN", {"default": True,
                    "tooltip": "depth_frames: bright = near (Depth Anything). Off for bright = far."}),
            },
        }

    def defocus(self, image, depth=None, focus_distance_m=0.0, strength_px=8.0, levels=6,
                depth_frames=None, subject_matte=None, focus_mode="manual", focus_end=0.0,
                rack_start_frame=0, rack_end_frame=0, ease=True, near_is_bright=True):
        from atlas_camera.plate.defocus import coc_field, coc_from_disparity, defocus_with_coc
        torch = _require_torch()
        np = _require_numpy()
        import torch.nn.functional as F
        n, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        if depth is None and depth_frames is None:
            raise ValueError("AtlasDefocus: wire `depth` (ATLAS_DEPTH_MAP) or `depth_frames` (IMAGE).")
        relative = depth_frames is not None
        if relative:
            d = depth_frames[..., :3].float().mean(-1, keepdim=True).permute(0, 3, 1, 2)
            d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)[:, 0].clamp(0, 1)
            d = d if near_is_bright else 1.0 - d
            zs = d.cpu().numpy().astype(np.float64)
        else:
            zs = np.asarray(_depth_map_for_solve(depth, w, h), dtype=np.float64)[None]
        matte = None
        if subject_matte is not None:
            mm = subject_matte if subject_matte.dim() == 3 else subject_matte.unsqueeze(0)
            mm = F.interpolate(mm.float().unsqueeze(1), size=(h, w), mode="bilinear",
                               align_corners=False)[:, 0].clamp(0, 1)
            matte = mm.cpu().numpy()

        def z_at(i):
            return zs[min(i, zs.shape[0] - 1)]

        def m_at(i):
            return None if matte is None else matte[min(i, matte.shape[0] - 1)]

        def finite(z):
            return np.isfinite(z) & ((z > 1e-4) if not relative else True)

        def pick(i, which):
            """FG / BG focus value from frame i's depth (and subject matte)."""
            z, m = z_at(i), m_at(i)
            fin = finite(z)
            if m is not None and (m > 0.5).sum() > 50:
                sel = fin & ((m > 0.5) if which == "fg" else (m < 0.1))
            else:
                sel = fin
            vals = z[sel] if sel.any() else z[fin]
            if not vals.size:
                return 0.5 if relative else 5.0
            # disparity: near = high values; metric: near = low values
            q = (90 if relative else 10) if which == "fg" else (10 if relative else 90)
            return float(np.percentile(vals, q))

        def median(i):
            z = z_at(i)
            vals = z[finite(z)]
            return float(np.median(vals)) if vals.size else (0.5 if relative else 5.0)

        if focus_mode == "fg -> bg":
            f_a, f_b = pick(0, "fg"), pick(n - 1, "bg")
        elif focus_mode == "bg -> fg":
            f_a, f_b = pick(0, "bg"), pick(n - 1, "fg")
        else:
            f_a = float(focus_distance_m) if float(focus_distance_m) > 0 else median(0)
            f_b = float(focus_end) if float(focus_end) > 0 else f_a
        r0 = int(rack_start_frame)
        r1 = int(rack_end_frame) if int(rack_end_frame) > 0 else n - 1

        def focus_at(i):
            if r1 <= r0:
                t = 1.0 if i > r0 else 0.0
            else:
                t = min(1.0, max(0.0, (i - r0) / float(r1 - r0)))
            if ease:
                t = t * t * (3 - 2 * t)
            return f_a + (f_b - f_a) * t

        def coc_for(z, f):
            return (coc_from_disparity(z, f, strength_px) if relative
                    else coc_field(z, max(f, 1e-3), strength_px))

        frames, cocs = [], []
        for i in range(n):
            img = image[i].detach().cpu().numpy()
            coc = coc_for(z_at(i), focus_at(i))
            m = m_at(i)
            if m is None:
                out, coc = defocus_with_coc(img, coc, levels=int(levels))
            else:
                out, coc = _defocus_edge_safe(img, coc, m, int(levels))
            frames.append(out)
            cocs.append(coc)
        out = torch.from_numpy(np.stack(frames, axis=0).astype(np.float32))
        coc_all = np.stack(cocs, axis=0).astype(np.float32)
        cmax = float(coc_all.max()) or 1.0
        preview = torch.from_numpy(np.repeat((coc_all[0] / cmax)[..., None], 3, -1)).unsqueeze(0)
        coc_mask = torch.from_numpy(np.clip(coc_all / 64.0, 0.0, 1.0))
        kind = ("relative depth frames" if relative else
                ("metric" if getattr(depth, "is_metric", False) else "RELATIVE (unitless!)") + " depth")
        rack = (f"rack {f_a:.3g} -> {f_b:.3g} over frames {r0}-{r1}" if f_b != f_a else f"focus {f_a:.3g}")
        report = (f"AtlasDefocus: {kind}, {rack} ({focus_mode}), strength {float(strength_px):g} px, "
                  f"{int(levels)} levels, max CoC {cmax:.1f} px; "
                  + ("edge-safe with subject matte." if matte is not None
                     else "gather: slight FG edge bleed at strong settings."))
        return (out, preview, report, coc_mask)


def _defocus_edge_safe(img, coc, m, levels):
    """Fill the BG behind the subject, blur BG and subject apart, lay the
    subject (premultiplied, its matte blurred with it) back over the BG."""
    import numpy as np
    import torch
    from atlas_camera.plate.comp import grow, pushpull_fill
    from atlas_camera.plate.defocus import defocus_with_coc
    m = np.clip(np.asarray(m, np.float32), 0, 1)
    mt = torch.from_numpy(m)[None]
    hole = grow((mt > 0.5).float(), 3)
    bg_img = pushpull_fill(torch.from_numpy(np.asarray(img, np.float32))[None], hole)[0].numpy()
    bg_coc = pushpull_fill(torch.from_numpy(np.asarray(coc, np.float32))[None, ..., None], hole)[0, ..., 0].numpy()
    bg, _ = defocus_with_coc(bg_img, bg_coc, levels=levels)
    sel = m > 0.5
    fg_c = float(np.median(coc[sel])) if sel.any() else 0.0
    fg_coc = np.where(sel, coc, fg_c)
    # premultiplied subject and its matte blurred with the SAME field: the
    # matte spreads exactly as far as the subject's colour does
    fg_pm, _ = defocus_with_coc(np.asarray(img, np.float32) * m[..., None], fg_coc, levels=levels)
    a, _ = defocus_with_coc(m, fg_coc, levels=levels)
    a = np.clip(a, 0, 1)
    out = fg_pm + bg * (1.0 - a[..., None])
    coc_out = np.where(sel, coc, bg_coc)
    return out.astype(np.float32), coc_out.astype(np.float32)


class AtlasApplyLUT:
    """🌈 Apply a .cube LUT (1D/3D, native parser — no OCIO dependency).

    Pairs with AtlasRegisterPlate's recorded ``lut_path``: the plate-ref
    carries the path for the DCC handoff; this node actually applies it
    in-graph for preview/bake. intensity follows the Nuke Vectorfield
    convention (0 bypass, 1 full, up to 2 extrapolates). Trilinear for 3D
    cubes; DOMAIN_MIN/MAX honored. Other LUT formats: convert to .cube.
    """

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "apply"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "lut_path": ("STRING", {"default": ""}),
            },
            "optional": {
                "intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    def apply(self, image, lut_path, intensity=1.0):
        from atlas_camera.plate.lut import apply_lut, parse_cube
        torch = _require_torch()
        np = _require_numpy()
        path = str(lut_path or "").strip()
        if not path or not Path(path).is_file():
            return (image, f"AtlasApplyLUT: LUT file not found: '{path}' — image passed "
                           "through unchanged.")
        try:
            lut = parse_cube(path)
        except ValueError as exc:
            return (image, f"AtlasApplyLUT: {exc} — image passed through unchanged.")
        frames = [apply_lut(image[i].detach().cpu().numpy(), lut,
                            intensity=float(intensity))
                  for i in range(image.shape[0])]
        out = torch.from_numpy(np.stack(frames, axis=0))
        kind = f"3D {lut.size}^3" if lut.is_3d else f"1D {lut.size}"
        title = f" '{lut.title}'" if lut.title else ""
        report = (f"AtlasApplyLUT: {kind} cube{title}, intensity {float(intensity):.2f} "
                  f"({Path(path).name}). Trilinear; domain "
                  f"[{lut.domain_min[0]:g}, {lut.domain_max[0]:g}].")
        return (out, report)


def _plate_colorspace_choices(include_auto: bool = True) -> list:
    """Colourspace combo contents, safe to call at NODE REGISTRATION time.

    INPUT_TYPES runs when ComfyUI imports the pack, long before anyone has
    decided to use this node, so it must never raise or import OpenImageIO
    eagerly — a missing [oiio] extra has to degrade to a usable node that
    explains itself, not break the whole pack's registration.
    """
    head = ["auto"] if include_auto else []
    try:
        from atlas_camera.plate import list_colorspaces, oiio_available

        if oiio_available():
            spaces = list_colorspaces()
            if spaces:
                return head + spaces
    except Exception:  # noqa: BLE001 — registration must survive anything
        pass
    # Names from OIIO's built-in ACES config, so a graph authored without the
    # extra installed still carries valid values once it IS installed.
    return head + ["ACEScg", "ACES2065-1", "ACEScct", "sRGB - Display",
                   "Rec.1886 Rec.709 - Display", "Linear Rec.709 (sRGB)"]


class AtlasLoadPlate:
    """🎞 Colour-managed plate loader — Atlas's own float reader (OpenImageIO).

    Reads EXR/DPX/TIFF/PNG/JPEG as float and converts colour through OCIO,
    replacing the third-party OCIORead in the colour-managed path so Atlas owns
    the float pipeline end to end.

    Why not opencv: its EXR codec is disabled at runtime by default, is absent
    from the opencv-python 5.x wheels entirely, and is shipped by three
    distributions that overwrite each other and arrive as transitive deps of
    unrelated node packs. OpenImageIO is the VFX-industry library and carries a
    BUILT-IN ACES OCIO config, so ACEScg/ACEScct/ACES2065-1 work with nothing
    else installed and no $OCIO to configure ($OCIO is honoured when set).

    Outputs a ready `plate_ref`, so this one node replaces OCIORead +
    AtlasRegisterPlate — and the ref carries the colourspace and bit depth read
    from the FILE rather than typed by hand, which is what the DCC exporters
    want.

    `raw_data` is Nuke's "raw data": pass the file's values through untouched.
    Use it for DATA passes (depth, normals, mattes, UV) — colour-converting
    those corrupts them silently.

    ASSOCIATED ALPHA: EXR alpha is premultiplied, and the conversion correctly
    unpremultiplies, converts, then re-premultiplies. So 0.18 at alpha 0.5
    reads back as 0.317, not 0.461 — that is right, not a bug. Applying a
    transfer function straight to premultiplied values looks merely "a bit
    dark" rather than obviously broken, which is why it is worth stating.

    Needs `[oiio]`.
    """

    RETURN_TYPES = ("IMAGE", "MASK", "ATLAS_PLATE_REF", "STRING")
    RETURN_NAMES = ("image", "alpha", "plate_ref", "report")
    FUNCTION = "load"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_path": ("STRING", {"default": "",
                    "tooltip": "Path to an EXR/DPX/TIFF/PNG/JPEG plate."}),
            },
            "optional": {
                "input_colorspace": (_plate_colorspace_choices(), {"default": "auto",
                    "tooltip": "What the FILE holds. 'auto' infers from the extension "
                               "(EXR/DPX -> ACEScg, 8-bit -> sRGB - Display). A file that "
                               "records its own colourspace always wins over this."}),
                "output_colorspace": (_plate_colorspace_choices(include_auto=False),
                    {"default": "sRGB - Display",
                     "tooltip": "What the IMAGE output should be in. ComfyUI's working "
                                "space is display-referred sRGB."}),
                "raw_data": ("BOOLEAN", {"default": False,
                    "tooltip": "Nuke 'raw data': skip colour conversion entirely. REQUIRED "
                               "for data passes (depth/normals/mattes) — converting data as "
                               "if it were colour corrupts it silently."}),
            },
        }

    def load(self, file_path, input_colorspace="auto",
             output_colorspace="sRGB - Display", raw_data=False, **_extra):
        from atlas_camera.core.schema import AtlasPlateRef
        from atlas_camera.plate import oiio_diagnostics, read_plate

        torch = _require_torch()
        np = _require_numpy()

        path = str(file_path or "").strip()
        if not path:
            raise RuntimeError("AtlasLoadPlate needs a file_path.")
        if not Path(path).is_file() and not Path(path).is_absolute():
            # Resolve a BARE filename against ComfyUI's input directory, the way
            # LoadImage does. Without this a shipped workflow cannot reference a
            # plate at all: an absolute path is banned outright
            # (tests/test_shipping_workflow_paths.py — it broke a Mac reviewer's
            # clone), so the only portable form is a bare name, and that used to
            # fail. Import is local and guarded: `core` never learns about
            # ComfyUI paths, and running outside ComfyUI just skips the lookup.
            try:
                import folder_paths  # ComfyUI-only
                candidate = Path(folder_paths.get_input_directory()) / path
                if candidate.is_file():
                    path = str(candidate)
            except Exception:  # noqa: BLE001 — outside ComfyUI, or no input dir
                pass
        if not Path(path).is_file():
            raise RuntimeError(f"AtlasLoadPlate: no such file: {path}")

        result = read_plate(path, input_colorspace=input_colorspace,
                            output_colorspace=output_colorspace, raw_data=bool(raw_data))

        image = torch.from_numpy(np.ascontiguousarray(result.pixels)).unsqueeze(0)
        if result.alpha is not None:
            alpha = torch.from_numpy(np.ascontiguousarray(result.alpha)).unsqueeze(0)
        else:
            alpha = torch.ones((1, result.height, result.width), dtype=torch.float32)

        # The ref records what the FILE is, not what the preview tensor became —
        # the exporters need the original for the DCC handoff.
        plate_ref = AtlasPlateRef(
            image_path=path,
            preview_b64=_image_tensor_to_preview_b64(image, quality=85),
            colorspace=result.input_colorspace or "unknown",
            bit_depth=result.file_bit_depth or "unknown",
            role="source",
            is_proxy=not result.is_float,
            lut_path=None,
            metadata={"reader": "openimageio", "file_format": result.file_format,
                      "channels": list(result.channel_names)},
        )

        report = (f"{Path(path).name} · {result.summary()}\n"
                  f"backend: {oiio_diagnostics()}")
        if not result.is_float:
            report += ("\nNOTE: this is an integer file, so plate_ref is marked proxy — "
                       "wire a float EXR/DPX for a true colour-managed DCC handoff.")
        return (image, alpha, plate_ref, report)


class AtlasAttachSourcePlate:
    """Attach a registered source plate to an Atlas solve."""

    RETURN_TYPES = ("ATLAS_SOLVE",)
    FUNCTION = "attach"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "solve": ("ATLAS_SOLVE",),
                "plate_ref": ("ATLAS_PLATE_REF",),
            },
            "optional": {
                "source_name": ("STRING", {"default": "",
                    "tooltip": "Blank = the PRIMARY source plate (the original behaviour). "
                               "A ProjectionSource name (e.g. 'photo_2' from a multi-view "
                               "solve) retargets that source's plate instead, which is the "
                               "only way a converted plate reaches a NON-anchor camera - "
                               "without it a two-photo rig delivers one ACEScg plate and "
                               "one still tagged Linear Rec.709, and only the anchor plate "
                               "renders correctly in Nuke."}),
            },
        }

    def attach(self, solve, plate_ref, source_name=""):
        name = str(source_name or "").strip()
        if not name:
            return (_clone_solve_with_metadata(solve, source_plate=plate_ref),)

        out = copy.deepcopy(solve)
        sources = list(getattr(out, "projection_sources", None) or [])
        matched = [s for s in sources if s.name == name]
        if not matched:
            known = ", ".join(sorted(s.name for s in sources)) or "(none)"
            raise RuntimeError(
                f"AtlasAttachSourcePlate: no projection source named {name!r} on this "
                f"solve. Known sources: {known}. Leave source_name blank to attach the "
                f"primary source plate.")
        for source in matched:
            source.plate_ref = plate_ref
            # image_b64 is the browser preview built from the OLD plate; leaving a
            # stale one would show the pre-conversion pixels in the viewport while
            # the exporters reference the new file.
            source.image_b64 = plate_ref.preview_b64 or source.image_b64
        return (out,)


class AtlasLoadRAW:
    """📷 Camera RAW loader (NEF / CR2 / CR3 / RAF / ARW) — [raw] extra.

    One node replaces the ACR round-trip: rawpy demosaic -> IMAGE tensor for
    solve/preview, EXIF focal + camera-model->sensor lookup -> `raw_meta`
    (wire into a solve node's raw_meta input so the solve stops guessing
    intrinsics), optional lensfun undistort ([raw-lens]), and a scene-linear
    EXR sidecar + ATLAS_PLATE_REF so RAW slots into the OCIO Output Desk path
    exactly where OCIORead does. The EXR and the tensor share one demosaic
    and one undistort grid — geometrically identical by construction.
    """

    RETURN_TYPES = ("IMAGE", "ATLAS_PLATE_REF", "ATLAS_RAW_META", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("image", "plate_ref", "raw_meta", "focal_length_mm",
                    "sensor_width_mm", "report")
    FUNCTION = "load"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_path": ("STRING", {"default": "",
                    "tooltip": "Path to a camera RAW file (.nef .cr2 .cr3 .raf .arw .dng). "
                               "Relative paths are resolved from ComfyUI's input folder."}),
            },
            "optional": {
                # Widget order below is FROZEN (positional serialization) —
                # new widgets append at the end only.
                "undistort": ("BOOLEAN", {"default": True,
                    "tooltip": "Lensfun geometry correction from the EXIF lens model "
                               "([raw-lens] extra). Skipped with a report line when no "
                               "profile matches (common for Fuji X — in-body corrections)."}),
                "half_size": ("BOOLEAN", {"default": False,
                    "tooltip": "Half-resolution demosaic for fast iteration on 36-100MP files."}),
                "white_balance": (["camera", "auto"], {"default": "camera"}),
                "exposure_ev": ("FLOAT", {"default": 0.0, "min": -6.0, "max": 6.0,
                                          "step": 0.1}),
                "write_exr": ("BOOLEAN", {"default": True,
                    "tooltip": "Write a scene-linear EXR sidecar and reference it in "
                               "plate_ref (needs the OpenImageIO [oiio] extra; OpenCV is "
                               "not used). On failure the plate_ref degrades to proxy."}),
                "output_dir": ("STRING", {"default": "atlas_exports/raw_plates"}),
                "colorspace": ("STRING", {"default": "Linear Rec.709 (sRGB)",
                    "tooltip": "Colorspace TAG for the sidecar. rawpy's linear output has "
                               "sRGB/Rec.709 primaries — NOT ACEScg; convert downstream "
                               "via OCIO. Retag only if your config names it differently."}),
                "headroom": ("FLOAT", {"default": 6.0, "min": 0.25, "max": 64.0,
                    "step": 0.25,
                    "tooltip": "Highlight headroom factor, applied to the scene-linear EXR "
                               "(display/solve tensor unaffected). Matches rawtoaces' "
                               "--headroom default of 6.0: sensor clip lands ~6x above 1.0 so "
                               "diffuse white sits near 1.0, which is what ACES scene-linear "
                               "expects. 1.0 = raw clip-normalised (pre-2026-08 behaviour, "
                               "reads ~2.6 stops dark under an ACES view transform)."}),
                # LINK input, so it takes no positional slot and the frozen
                # widget order above is untouched. Without it the developed EXR
                # was the one file outside the delivery tree that every DCC
                # export lands inside — and on the VFX lane it is the file the
                # whole colour story is about.
                "project": ("ATLAS_PROJECT", {"tooltip": "Optional delivery project from AtlasProject — routes the developed EXR into the project tree's plates/ lane and supersedes output_dir."}),
            },
        }

    @staticmethod
    def _resolve_input_path(file_path):
        """Resolve portable workflow paths against ComfyUI's input folder."""
        raw_path = str(file_path or "").strip()
        path = Path(raw_path).expanduser()
        if not raw_path or path.is_absolute() or path.is_file():
            return path
        try:
            import folder_paths  # ComfyUI runtime module; intentionally optional in tests.
            return Path(folder_paths.get_input_directory()) / path
        except (ImportError, AttributeError, TypeError):
            return path

    @classmethod
    def IS_CHANGED(cls, file_path, **kwargs):
        path = cls._resolve_input_path(file_path)
        try:
            stat = os.stat(path)
            return f"{path}:{stat.st_mtime_ns}:{stat.st_size}:{sorted(kwargs.items())}"
        except OSError:
            return f"{path}:missing:{sorted(kwargs.items())}"

    def load(self, file_path, undistort=True, half_size=False, white_balance="camera",
             exposure_ev=0.0, write_exr=True, output_dir="atlas_exports/raw_plates",
             colorspace="Linear Rec.709 (sRGB)", headroom=6.0, project=None):
        output_dir = _project_routed_dir(project, output_dir, "plates")
        np = _require_numpy()
        torch = _require_torch()
        from atlas_camera.core.schema import AtlasPlateRef
        try:
            from atlas_camera.raw import import_raw
        except ImportError as exc:
            raise RuntimeError(
                "AtlasLoadRAW requires the [raw] extra. "
                "Install with: pip install -e .[raw]") from exc

        path = self._resolve_input_path(file_path)
        if not str(file_path or "").strip() or not path.is_file():
            raise RuntimeError(f"AtlasLoadRAW: RAW file not found: {str(path)!r}")

        result = import_raw(str(path), undistort=bool(undistort),
                            half_size=bool(half_size),
                            white_balance=white_balance,
                            exposure_ev=float(exposure_ev),
                            headroom=float(headroom))

        image = torch.from_numpy(
            np.ascontiguousarray(result.display_srgb)).unsqueeze(0)

        exr_path, exr_warning = (None, None)
        if write_exr:
            exr_path, exr_warning = self._write_exr_sidecar(
                result.linear_rgb, str(path), output_dir,
                headroom=result.headroom)

        # 'auto' is a WIDGET value, not a colourspace — recording it on the ref
        # hands Nuke/Maya a string they cannot resolve. The sidecar is written
        # (and tagged) as scene-linear Rec.709, which is what rawpy's linear
        # output actually is, so say that.
        resolved_colorspace = (colorspace if colorspace and colorspace != "auto"
                               else "Linear Rec.709 (sRGB)")

        report_lines = result.summary_lines()
        if exr_path:
            report_lines.append(f"linear EXR: {exr_path} ({resolved_colorspace})")
        elif exr_warning:
            report_lines.append(exr_warning)

        plate_ref = AtlasPlateRef(
            image_path=(str(exr_path) if exr_path else None),
            preview_b64=_image_tensor_to_preview_b64(image, quality=85),
            colorspace=resolved_colorspace,
            bit_depth="16f" if exr_path else "8-bit/proxy",
            role="source",
            is_proxy=exr_path is None,
            metadata={
                "registered_from": "AtlasLoadRAW",
                "raw_source": str(path),
                "camera_model": result.camera_model,
                "undistort_status": result.undistort_status,
            },
        )
        return (image, plate_ref, result,
                float(result.focal_length_mm or 0.0),
                float(result.sensor_width_mm or 36.0),
                "\n".join(report_lines))

    @staticmethod
    def _write_exr_sidecar(linear_rgb, raw_path, output_dir, *, headroom=6.0):
        """Write the scene-linear half-float EXR. Returns (path, warning).

        Writes through OpenImageIO, NOT opencv. opencv's EXR codec is disabled
        at runtime by default, is absent entirely from the opencv-python 5.x
        wheels, and is shipped by three distributions that overwrite each other
        and arrive as transitive deps of unrelated node packs — so on a machine
        with (say) mediapipe installed, the sidecar silently failed and there
        was nothing the user could do about it from Atlas's side.

        Note the old failure message advised setting OPENCV_IO_ENABLE_OPENEXR=1.
        That can only lift a RUNTIME disable of a codec that was COMPILED IN; on
        a 5.x wheel the codec does not exist, so the advice was a dead end. The
        fallback below now reports what is actually wrong.

        The written file is TAGGED with its colourspace, so it can be read back
        correctly with no out-of-band knowledge — something opencv's writer
        cannot do at all. It also records ``atlas:headroom``: the pixels have
        been multiplied by that factor, and a plate that has been scaled has to
        say by how much or any downstream re-grade is guesswork. The value is
        passed in from the import result rather than re-read from a widget, so
        the attribute cannot drift from the pixels it describes.
        """
        from atlas_camera.plate import oiio_available, oiio_diagnostics, write_exr

        if not oiio_available():
            return None, ("EXR sidecar skipped: OpenImageIO missing "
                          "(pip install -e .[oiio]). " + oiio_diagnostics())

        out_dir = Path(str(output_dir or "atlas_exports/raw_plates"))
        out_dir.mkdir(parents=True, exist_ok=True)
        exr_path = out_dir / (Path(raw_path).stem + "_linear.exr")
        try:
            # rawpy's linear output carries sRGB/Rec.709 primaries, so that is
            # what the file is tagged as — never ACEScg. OCIO converts later.
            write_exr(str(exr_path), linear_rgb, bit_depth="half",
                      source_colorspace="Linear Rec.709 (sRGB)",
                      extra_attribs={"atlas:source_raw": str(raw_path),
                                     "atlas:headroom": float(headroom)})
        except Exception as exc:  # noqa: BLE001 — report, never fail the load
            return None, (f"EXR sidecar FAILED: {exc} · plate_ref downgraded to "
                          f"proxy. Backend: {oiio_diagnostics()}")
        if not exr_path.is_file():
            return None, ("EXR sidecar FAILED: writer reported success but no "
                          "file appeared · plate_ref downgraded to proxy.")
        return str(exr_path), None


# ---------------------------------------------------------------------------
# Track 1 — New Python-only nodes
# ---------------------------------------------------------------------------

class AtlasSolveFromImage:
    """Solve camera from a ComfyUI IMAGE tensor (no file path needed)."""
    # `report` APPENDED 2026-08-17. A solver returning only the solve said
    # nothing about the SCALE TIER, and an `assumed` scale is a structurally
    # valid solve that exports cleanly and is wrong — roughly 10x too small on
    # wide exteriors. The only signal was a health gate the artist had to know
    # to wire, and one shipped quickstart did not. Appended last: slot 0 is
    # unchanged, so saved graphs and AtlasInput's expansion keep their wires.
    RETURN_TYPES = ("ATLAS_SOLVE", "STRING")
    RETURN_NAMES = ("solve", "report")
    FUNCTION = "solve"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "focal_length_mm": ("FLOAT", {"default": 0.0, "min": 0.0,
                    "tooltip": "0 = auto-detect, or EXIF via a wired raw_meta"}),
                "sensor_width_mm": ("FLOAT", {"default": 36.0, "min": 0.01}),
                "detect_vanishing_points": ("BOOLEAN", {"default": True,
                    "tooltip": "Run line/VP detection. Off = metadata-only solve "
                               "(no fx, cam_y=0 -> black depth/blockout)."}),
                # Link input (not a widget — saved-workflow-safe): AtlasLoadRAW's
                # metadata; supplies EXIF focal + measured sensor unless the
                # widgets above are explicitly set.
                "raw_meta": ("ATLAS_RAW_META",),
            },
        }

    def solve(self, image, focal_length_mm=0.0, sensor_width_mm=36.0,
              detect_vanishing_points=True, raw_meta=None):
        tmp = _save_image_tensor_to_tmp(image)
        try:
            focal_hint, sensor_w, sensor_h = _resolve_raw_hints(
                focal_length_mm, sensor_width_mm, raw_meta)
            hints: dict[str, Any] = {}
            if focal_hint:
                hints["focal_length_mm"] = focal_hint
                hints["sensor_width_mm"] = sensor_w
                if sensor_h:
                    hints["sensor_height_mm"] = sensor_h
            solve = solve_still_image(tmp, intrinsics_hint=hints or None,
                                      detect_vanishing_points=detect_vanishing_points)
            _stamp_raw_provenance(solve, raw_meta)
            return (solve, _with_input_warning(
                image, _solve_summary(solve, node_name="AtlasSolveFromImage")))
        finally:
            os.unlink(tmp)


class AtlasConstrainedSolve:
    """Guided solve using line constraints JSON (from Atlas UI or hand-crafted)."""
    RETURN_TYPES = ("ATLAS_SOLVE",)
    FUNCTION = "solve"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "constraints_json": ("STRING", {"default": "{}", "multiline": True,
                                                "tooltip": "Atlas constraints dict with line_groups and scale_constraints"}),
            },
            "optional": {
                "focal_length_mm": ("FLOAT", {"default": 0.0, "min": 0.0}),
                "sensor_width_mm": ("FLOAT", {"default": 36.0, "min": 0.01}),
            },
        }

    def solve(self, image, constraints_json, focal_length_mm=0.0, sensor_width_mm=36.0):
        constraints = json.loads(constraints_json)
        tmp = _save_image_tensor_to_tmp(image)
        try:
            hint: dict[str, Any] | None = None
            if focal_length_mm and focal_length_mm > 0:
                hint = {"focal_length_mm": focal_length_mm, "sensor_width_mm": sensor_width_mm}
            return (solve_from_constraints(tmp, constraints, intrinsics_hint=hint),)
        finally:
            os.unlink(tmp)


class AtlasLearnedSolveFromImage:
    """Solve a camera from a ComfyUI IMAGE using the learned GeoCalib prior.

    Robust alternative to vanishing-point detection for AI-generated images:
    predicts focal length and gravity (up-vector) directly from image content, so
    it does not depend on clean straight edges converging to consistent VPs.
    Requires the [neural] extra (torch + geocalib) in ComfyUI's venv.
    """
    # `report` APPENDED 2026-08-17. A solver returning only the solve said
    # nothing about the SCALE TIER, and an `assumed` scale is a structurally
    # valid solve that exports cleanly and is wrong — roughly 10x too small on
    # wide exteriors. The only signal was a health gate the artist had to know
    # to wire, and one shipped quickstart did not. Appended last: slot 0 is
    # unchanged, so saved graphs and AtlasInput's expansion keep their wires.
    RETURN_TYPES = ("ATLAS_SOLVE", "STRING")
    RETURN_NAMES = ("solve", "report")
    FUNCTION = "solve"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "height_mode": (["measure_from_depth", "assume"], {"default": "measure_from_depth",
                    "tooltip": "measure_from_depth = fit the ground plane with Depth Anything V2 "
                               "(no assumed eye height); assume = use camera_height_m."}),
                "camera_height_m": ("FLOAT", {"default": 1.6, "min": 0.01, "max": 1000.0,
                    "tooltip": "Fallback / assumed camera height when not measured or low-confidence."}),
                "depth_model": (list(_DEPTH_MODEL_CHOICES),
                    {"default": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
                    "tooltip": "Metric depth backend (fed the solved focal). V2-Metric-Outdoor "
                               "(DEFAULT) / V2-Metric-Indoor: Apache, transformers-only (NO extra "
                               "install), best all-round; Outdoor wins on sky/exterior scenes. "
                               "MoGe-2 (Ruicheng/moge-*): MIT, cleanest on ENCLOSED/INTERIOR shots "
                               "but masks sky (poor outdoors) — needs [moge]. DA3* (EXPERIMENTAL): "
                               "strong metric, heavy deps, DA3NESTED is non-commercial CC BY-NC — "
                               "needs [neural-da3]. (4-scene A/B 2026-07-13.)"}),
                "sensor_width_mm": ("FLOAT", {"default": 36.0, "min": 0.01}),
                "weights": (["pinhole", "simple_radial"], {"default": "pinhole",
                    "tooltip": "pinhole = no lens distortion (best for clean AI renders)."}),
                "device": (["auto", "cuda", "mps", "cpu"], {"default": "auto"}),
                # APPENDED 2026-07-18 (positional widget rule: new widgets go last).
                "focal_length_mm": ("FLOAT", {"default": 0.0, "min": 0.0,
                    "tooltip": "0 = GeoCalib predicts the focal. >0 (or a wired AtlasLoadRAW "
                               "raw_meta) = trusted focal (e.g. EXIF) wins; GeoCalib still "
                               "supplies gravity/roll."}),
                # Link input (not a widget — saved-workflow-safe).
                "raw_meta": ("ATLAS_RAW_META",),
            },
        }

    def solve(self, image, height_mode="measure_from_depth", camera_height_m=1.6,
              depth_model="depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
              sensor_width_mm=36.0, weights="pinhole", device="auto",
              focal_length_mm=0.0, raw_meta=None):
        from atlas_camera.core.solver import solve_still_image_learned
        focal_hint, sensor_w, sensor_h = _resolve_raw_hints(
            focal_length_mm, sensor_width_mm, raw_meta)
        tmp = _save_image_tensor_to_tmp(image)
        try:
            h, w = int(image.shape[1]), int(image.shape[2])
            camera_height = "auto" if height_mode == "measure_from_depth" else camera_height_m
            solve = solve_still_image_learned(
                tmp,
                image_size=(w, h),
                camera_height=camera_height,
                sensor_width_mm=sensor_w,
                sensor_height_mm=sensor_h,
                focal_length_mm_hint=focal_hint,
                weights=weights,
                depth_model=depth_model,
                device=None if device == "auto" else device,
            )
            _stamp_raw_provenance(solve, raw_meta)
            return (solve, _with_input_warning(
                image, _solve_summary(solve, node_name="AtlasLearnedSolveFromImage")))
        finally:
            os.unlink(tmp)


def _with_input_warning(image, report: str) -> str:
    """Put a scene-referred-input warning at the TOP of a solve report."""
    from atlas_camera.comfy.node_helpers import _scene_referred_input_warning
    warning = _scene_referred_input_warning(image)
    return f"{warning}\n{report}" if warning else report


class AtlasScaleOverride:
    """📐 Manual metric-scale dial for a solve — the artist's scale override.

    Single-image camera recovery has an inherent SCALE ambiguity: with no ground
    plane to fit and no known-size reference, the solve falls back to an assumed
    ~1.6 m eye height (`scale_source=assumed_default`), which is often far off for
    elevated vistas (a cityscape overlook can read ~10× too small). Metric scale
    is PROPORTIONAL to camera height (`scale = −cam_y/g`, with g fixed by the
    depth), so this node rescales the solve by a single factor — multiplying the
    camera position and both extrinsics matrices' translation columns — and EVERY
    downstream metric follows: geometry distances, the 📏 Band Box cutoffs, and
    the DCC-export camera positions. The projection is purely angular, so the
    view/texture mapping is pixel-identical — only the metric numbers move.

    `scale` is a plain multiplier (10.0 = ten times as far/big — the "1:10" case).
    `camera_height_m` (0 = off) instead SETS an absolute camera height when you
    know the real vantage, and the node computes the factor for you. Composable
    companion node (works after ANY solve); stamps `scale_source="manual_override"`.
    """
    RETURN_TYPES = ("ATLAS_SOLVE", "STRING")
    RETURN_NAMES = ("solve", "report")
    FUNCTION = "override"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"solve": ("ATLAS_SOLVE",)},
            "optional": {
                "scale": ("FLOAT", {"default": 1.0, "min": 0.001, "max": 100000.0, "step": 0.1,
                    "tooltip": "Metric scale multiplier — 10.0 = the whole scene is 10× as far/big "
                               "(the single-image '1:10' case). Metric scale ∝ camera height, so this "
                               "uniformly rescales every downstream distance (geometry, 📏 cutoffs, "
                               "DCC-export cameras); the projected view is unchanged. Ignored when "
                               "camera_height_m > 0."}),
                "camera_height_m": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000000.0, "step": 0.1,
                    "tooltip": "Absolute override: SET the camera height in metres when you know the "
                               "real vantage (the node computes the factor). 0 = use the scale "
                               "multiplier instead."}),
            },
        }

    def override(self, solve, scale=1.0, camera_height_m=0.0):
        out = copy.deepcopy(solve)
        extr = out.camera.extrinsics
        vm = [list(r) for r in extr.camera_view_matrix]   # world->cam
        # Camera WORLD position p = -R_wc^T @ t_wc (robust: some solves leave the
        # camera_position field at 0 but always populate the view matrix). The
        # translation column scales by the same factor, so p_new = p * factor.
        t = [vm[0][3], vm[1][3], vm[2][3]]
        p = [-(vm[0][k] * t[0] + vm[1][k] * t[1] + vm[2][k] * t[2]) for k in range(3)]
        cur_h = p[1]
        if float(camera_height_m) > 0.0 and abs(cur_h) > 1e-6:
            factor = float(camera_height_m) / abs(cur_h)
        else:
            factor = float(scale)
        if not (factor > 0.0):
            factor = 1.0

        for r in range(3):
            vm[r][3] = vm[r][3] * factor
        extr.camera_view_matrix = tuple(tuple(r) for r in vm)
        extr.camera_position = tuple(c * factor for c in p)
        wm = [list(r) for r in extr.camera_world_matrix]
        for r in range(3):
            wm[r][3] = wm[r][3] * factor
        extr.camera_world_matrix = tuple(tuple(r) for r in wm)
        meta = dict(getattr(out, "debug_metadata", None) or {})
        meta["scale_override"] = factor
        meta["scale_source"] = "manual_override"
        out.debug_metadata = meta
        try:
            out.camera.confidence = out.camera.confidence.with_metric("scale", 1.0)
        except Exception:  # noqa: BLE001 — hand-built solves without a model
            pass

        new_h = extr.camera_position[1]
        report = (
            f"AtlasScaleOverride: ×{factor:.4g}  |  camera height {cur_h:.2f} m → {new_h:.2f} m\n"
            "  Rescales ALL downstream metric — geometry distances, 📏 Band Box cutoffs, and DCC "
            "export cameras — uniformly; the projection/view is unchanged (angular). Insert between "
            "the solve and the geometry/viewport nodes.")
        return (out, report)


class AtlasRollTrim:
    """🎚 Manual roll trim for a solve — level a leaning solve by eye.

    GeoCalib's gravity estimate can drift a few degrees on AI-generated plates
    with no true horizon (measured live: −5.6° solved vs ~−2.6° implied by the
    architecture's verticals on a sci-fi interior), and the classical VP
    cross-check often finds nothing on greebled/non-rectilinear scenes. This is
    the roll counterpart of `AtlasScaleOverride`'s scale dial: rotate the
    recovered camera about its own VIEW AXIS by `roll_deg` and let everything
    downstream follow. The camera position and view direction are INVARIANT —
    only the camera's up/right spin — so framing is preserved and the fix is
    purely orientational.

    Wire it between the solve and the depth/derive nodes (like the scale
    dial): geometry back-projects through the view matrix, so a trim applied
    AFTER derivation leaves already-built geometry in the old frame (the
    report warns if the incoming solve carries proxy geometry). Pure Python,
    zero deps; composable after any solve; stamps
    `debug_metadata["roll_trim_deg"]` (accumulates across chained trims).
    """
    RETURN_TYPES = ("ATLAS_SOLVE", "STRING")
    RETURN_NAMES = ("solve", "report")
    FUNCTION = "trim"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"solve": ("ATLAS_SOLVE",)},
            "optional": {
                "roll_deg": ("FLOAT", {"default": 0.0, "min": -45.0, "max": 45.0, "step": 0.05,
                    "tooltip": "Extra roll (degrees) about the recovered camera's view axis. "
                               "0 = no-op. Positive rotates the projected scene counter-clockwise "
                               "on screen (the horizon's right end rises); negative clockwise. "
                               "Dial until verticals/horizon read level. Position and view "
                               "direction never move."}),
            },
        }

    def trim(self, solve, roll_deg=0.0):
        import math
        out = copy.deepcopy(solve)
        d = float(roll_deg)
        if abs(d) < 1e-9:
            return (out, "AtlasRollTrim: 0.00° — no-op (dial roll_deg to level the solve)")
        extr = out.camera.extrinsics
        c, s = math.cos(math.radians(d)), math.sin(math.radians(d))

        # V' = Rz(d) @ V — an extra roll in the CAMERA frame, left-multiplied
        # onto the world→cam view matrix. Rz preserves the camera z axis, so
        # the view direction is untouched; the rigid inverse below shows the
        # position is too (Rz's translation is zero).
        vm = [list(r) for r in extr.camera_view_matrix]
        rz = ((c, -s, 0.0, 0.0), (s, c, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        vm2 = [[sum(rz[r][k] * vm[k][col] for k in range(4)) for col in range(4)] for r in range(4)]
        extr.camera_view_matrix = tuple(tuple(row) for row in vm2)

        # Rigid inverse → world matrix; R_cw (columns = camera axes in world)
        # is the transpose of the view rotation block.
        r_wc = [[vm2[r][k] for k in range(3)] for r in range(3)]
        t_wc = [vm2[r][3] for r in range(3)]
        r_cw = [[r_wc[k][r] for k in range(3)] for r in range(3)]
        pos = [-sum(r_cw[r][k] * t_wc[k] for k in range(3)) for r in range(3)]
        extr.camera_world_matrix = tuple(
            tuple([*r_cw[r], pos[r]]) for r in range(3)
        ) + ((0.0, 0.0, 0.0, 1.0),)
        extr.camera_rotation_matrix = tuple(tuple(row) for row in r_cw)
        extr.camera_position = tuple(pos)

        # Recompute the stored horizon LINE for the rolled camera (no longer a
        # single image row): the vanishing line of world-horizontal planes is
        # the set of pixels whose backprojected rays have zero world-Y
        # direction — linear in (u, v). Ray(u,v) ∝ ((u-cx)/fx, -(v-cy)/fy, -1)
        # in the camera frame; world-Y component = R_cw row 1 · ray = 0.
        horizon_note = ""
        intr = out.camera.intrinsics
        if out.horizon_line is not None and intr.fx_px and intr.image_width:
            fx = float(intr.fx_px)
            fy = float(intr.fy_px or intr.fx_px)
            spec = CameraSpec.from_intrinsics(intr)
            cx, cy = spec.cx, spec.cy
            w = float(intr.image_width)
            a = r_cw[1][0] / fx
            b = -r_cw[1][1] / fy
            cc = -r_cw[1][0] * cx / fx + r_cw[1][1] * cy / fy - r_cw[1][2]
            if abs(b) > 1e-12:
                y_at = lambda u: (-cc - a * u) / b  # noqa: E731
                y0, y1 = y_at(0.0), y_at(w)
                out.horizon_line.endpoints_px = ((0.0, y0), (w, y1))
                out.horizon_line.line_coefficients = (a, b, cc)
                tilt = math.degrees(math.atan2(y1 - y0, w))
                horizon_note = f"  |  horizon tilt now {tilt:+.2f}°"
                meta_ce = dict((out.debug_metadata or {}).get("camera_estimation") or {})
                meta_ce["horizon_angle"] = tilt
                meta = dict(out.debug_metadata or {})
                meta["camera_estimation"] = meta_ce
                out.debug_metadata = meta

        meta = dict(out.debug_metadata or {})
        meta["roll_trim_deg"] = float(meta.get("roll_trim_deg", 0.0)) + d
        out.debug_metadata = meta

        geom_warn = ""
        scene = getattr(out, "projection_scene", None)
        if scene is not None and getattr(scene, "proxy_geometry", None):
            geom_warn = ("\n  ⚠ this solve already carries derived geometry, built in the UN-trimmed "
                         "frame — wire AtlasRollTrim BEFORE the depth/derive nodes instead.")
        report = (
            f"AtlasRollTrim: {d:+.2f}° about the view axis{horizon_note}\n"
            "  Camera position and view direction unchanged — only up/right rotate; every "
            "downstream derive/export follows. Composable after any solve." + geom_warn)
        return (out, report)


class AtlasGravityOverride:
    """🎚 ABSOLUTE gravity override — set the solve's pitch and roll directly.

    `AtlasRollTrim` is a RELATIVE dial; this is the absolute version, born from
    the D810 haze incident's second act: gravity was flipped, and the flipped
    estimate itself was ~7° off in pitch and ~9° in roll, so simply un-flipping
    it still left the scene leaning. (It also subsumes the removed
    `AtlasPitchTrim` — set pitch here directly instead of trimming relative.)
    When you know the true angles (crop-probe, level references, or by eye),
    set them here: ``pitch_deg`` (positive = looking DOWN) and ``roll_deg``
    re-pose the camera about its own position. Horizontal heading is preserved
    by default; enable ``heading_override`` to set an absolute Atlas world yaw
    (0 = camera faces -Z, +90 = +X). Position never moves.

    Wire it between the solve and the depth/derive nodes, like the other
    dials. Stamps `debug_metadata["gravity_override"]`.
    """
    RETURN_TYPES = ("ATLAS_SOLVE", "STRING")
    RETURN_NAMES = ("solve", "report")
    FUNCTION = "override"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"solve": ("ATLAS_SOLVE",)},
            "optional": {
                "pitch_deg": ("FLOAT", {"default": 0.0, "min": -89.0, "max": 89.0, "step": 0.05,
                    "tooltip": "ABSOLUTE camera pitch: positive = looking DOWN that many "
                               "degrees below the horizon, negative = up, 0 = level."}),
                "roll_deg": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 0.05,
                    "tooltip": "ABSOLUTE roll about the view axis (0 = level horizon). "
                               "Same screen direction as AtlasRollTrim: positive turns "
                               "the projected scene counter-clockwise."}),
                # APPENDED: saved workflows store widgets positionally.
                "heading_override": ("BOOLEAN", {"default": False,
                    "tooltip": "Off preserves solved heading. On uses heading_deg "
                               "to align the world X/Z grid."}),
                "heading_deg": ("FLOAT", {"default": 0.0, "min": -180.0,
                    "max": 180.0, "step": 0.05,
                    "tooltip": "Absolute world heading: 0 faces Atlas -Z; +90 "
                               "faces +X."}),
            },
        }

    def override(self, solve, pitch_deg=0.0, roll_deg=0.0,
                 heading_override=False, heading_deg=0.0):
        import math

        from atlas_camera.core.camera_math import look_at_view_matrix

        out = copy.deepcopy(solve)
        extr = out.camera.extrinsics

        wm = extr.camera_world_matrix
        fwd = (-float(wm[0][2]), -float(wm[1][2]), -float(wm[2][2]))
        old_pitch = math.degrees(math.asin(max(-1.0, min(1.0, fwd[1]))))
        # Preserve heading unless the appended explicit override is engaged.
        # The switch is essential for old positional workflows: a newly
        # defaulted 0-degree widget must not erase a non-zero solved heading.
        hx, hz = fwd[0], fwd[2]
        norm = math.hypot(hx, hz)
        if norm < 1e-9:
            hx, hz = 0.0, -1.0  # straight up/down: canonical -Z heading
            norm = 1.0
        hx, hz = hx / norm, hz / norm
        old_heading = math.degrees(math.atan2(hx, -hz))
        if heading_override:
            h = math.radians(float(heading_deg))
            hx, hz = math.sin(h), -math.cos(h)

        p = math.radians(float(pitch_deg))  # positive = down
        new_fwd = (hx * math.cos(p), -math.sin(p), hz * math.cos(p))
        eye = tuple(float(v) for v in extr.camera_position)
        target = (eye[0] + new_fwd[0], eye[1] + new_fwd[1], eye[2] + new_fwd[2])
        view, _world, _rot3 = look_at_view_matrix(eye, target)
        vm = [list(r) for r in view]

        d = float(roll_deg)
        if abs(d) > 1e-9:
            c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
            rz = ((c, -s, 0.0, 0.0), (s, c, 0.0, 0.0),
                  (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
            vm = [[sum(rz[r][k] * vm[k][col] for k in range(4)) for col in range(4)]
                  for r in range(4)]

        r_cw = _extrinsics_from_view(extr, vm)
        _recompute_horizon_line(out, r_cw)

        meta = dict(out.debug_metadata or {})
        meta["gravity_override"] = {"pitch_deg": float(pitch_deg),
                                    "roll_deg": float(roll_deg),
                                    "previous_pitch_deg": round(old_pitch, 2)}
        if heading_override:
            meta["gravity_override"].update({
                "heading_override": True,
                "heading_deg": float(heading_deg),
                "previous_heading_deg": round(old_heading, 2),
            })
        out.debug_metadata = meta

        geom_warn = ""
        scene = getattr(out, "projection_scene", None)
        if scene is not None and getattr(scene, "proxy_geometry", None):
            geom_warn = ("\n  ⚠ this solve already carries derived geometry, built in the "
                         "old frame — wire AtlasGravityOverride BEFORE the derive nodes.")
        report = (
            f"AtlasGravityOverride: pitch {old_pitch:+.1f}° → {-float(pitch_deg):+.1f}° "
            f"(looking {'down' if pitch_deg > 0 else 'up' if pitch_deg < 0 else 'level'}), "
            f"roll set to {float(roll_deg):+.1f}°" +
            (f", heading {old_heading:+.1f}° → {float(heading_deg):+.1f}°\n"
             if heading_override else "\n") +
            ("  Absolute orientation; heading set from the world XYZ control and "
             if heading_override else
             "  Absolute orientation; heading preserved and ") +
            "position preserved. Every downstream derive/export follows." + geom_warn)
        return (out, report)


class AtlasGravityCompass:
    """Interactive high-level gravity direction control.

    The frontend presents these ordinary, serializable values as a draggable
    3D gravity compass.  Keeping the solve operation here (and delegating to
    ``AtlasGravityOverride``) means API/headless workflows behave identically
    to the graphic control and the established absolute-orientation math has
    one source of truth.
    """
    RETURN_TYPES = ("ATLAS_SOLVE", "STRING")
    RETURN_NAMES = ("solve", "report")
    FUNCTION = "orient"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"solve": ("ATLAS_SOLVE",)},
            "optional": {
                "apply_override": ("BOOLEAN", {"default": False,
                    "tooltip": "Off passes the solve through unchanged. Dragging the "
                               "compass enables this automatically."}),
                "pitch_deg": ("FLOAT", {"default": 0.0, "min": -89.0,
                    "max": 89.0, "step": 0.05,
                    "tooltip": "Absolute camera pitch. Positive looks down; the 3D "
                               "compass is the intended control."}),
                "roll_deg": ("FLOAT", {"default": 0.0, "min": -180.0,
                    "max": 180.0, "step": 0.05,
                    "tooltip": "Absolute camera roll. Positive turns the projected "
                               "scene counter-clockwise."}),
                # APPENDED: saved workflows store widgets positionally.
                "heading_override": ("BOOLEAN", {"default": False,
                    "tooltip": "Enable the central world XYZ heading ring."}),
                "heading_deg": ("FLOAT", {"default": 0.0, "min": -180.0,
                    "max": 180.0, "step": 0.05,
                    "tooltip": "Absolute world heading used to align the grid."}),
            },
        }

    def orient(self, solve, apply_override=False, pitch_deg=0.0, roll_deg=0.0,
               heading_override=False, heading_deg=0.0):
        if not apply_override:
            return (solve,
                    "AtlasGravityCompass: USE SOLVE — pass-through; learned gravity "
                    "is unchanged. Drag the compass to activate an override.")

        out, base_report = AtlasGravityOverride().override(
            solve, pitch_deg=float(pitch_deg), roll_deg=float(roll_deg),
            heading_override=bool(heading_override),
            heading_deg=float(heading_deg))
        meta = dict(out.debug_metadata or {})
        meta["gravity_compass"] = {
            "active": True,
            "pitch_deg": float(pitch_deg),
            "roll_deg": float(roll_deg),
        }
        if heading_override:
            meta["gravity_compass"].update({
                "heading_override": True,
                "heading_deg": float(heading_deg),
            })
        out.debug_metadata = meta
        return (out, "AtlasGravityCompass: OVERRIDE ACTIVE\n  " + base_report)


class AtlasReferenceScaleSolve:
    """Fix a solve's metric scale from a known-size reference object.

    The most reliable way to set absolute camera height: mark the pixel box of a
    known object (person, door, car, …) and Atlas solves the metric camera height
    by single-view geometry using the solve's orientation + focal — no assumed
    eye height. Composable after any solve node (e.g. the learned GeoCalib solve).
    """
    RETURN_TYPES = ("ATLAS_SOLVE", "FLOAT")
    RETURN_NAMES = ("solve", "camera_height_m")
    FUNCTION = "apply"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "solve": ("ATLAS_SOLVE",),
                "reference_id": (_reference_id_choices(), ),
                "bbox_x0": ("FLOAT", {"default": 0.0, "min": 0.0, "step": 1.0}),
                "bbox_y0": ("FLOAT", {"default": 0.0, "min": 0.0, "step": 1.0,
                                      "tooltip": "Top edge (smaller y) of the object box."}),
                "bbox_x1": ("FLOAT", {"default": 100.0, "min": 0.0, "step": 1.0}),
                "bbox_y1": ("FLOAT", {"default": 400.0, "min": 0.0, "step": 1.0,
                                      "tooltip": "Bottom edge (larger y) — the object's base on the ground."}),
            },
            "optional": {
                "height_override_m": ("FLOAT", {"default": 0.0, "min": 0.0,
                    "tooltip": "0 = use the reference's registry height; else override in metres."}),
                "storey_count": ("INT", {"default": 0, "min": 0, "max": 200,
                    "tooltip": "COUNT THE STOREYS. On any plate with buildings this "
                               "is the anchor that survives a high vantage, where "
                               "people and cars are too small to measure. Pick one "
                               "building visible base-to-roof, count its levels, and "
                               "put the number here — the real height is count x "
                               "storey_height_m, so you never type a product. "
                               "0 = off. Overrides height_override_m when set."}),
                "storey_height_m": ("FLOAT", {"default": 3.0, "min": 0.5, "max": 10.0,
                    "step": 0.1,
                    "tooltip": "Metres per storey. 3.0 matches the building_story_3m "
                               "registry entry; the NYC birdseye doctrine measured a "
                               "prewar tenement at 3.5. Prewar and commercial floors "
                               "run taller than modern residential — this is a real "
                               "difference, so it is a dial rather than a constant."}),
            },
        }

    def apply(self, solve, reference_id, bbox_x0, bbox_y0, bbox_x1, bbox_y1,
              height_override_m=0.0, storey_count=0, storey_height_m=3.0):
        from atlas_camera.core.solver import apply_reference_scale
        ref: dict[str, Any] = {
            "reference_id": reference_id,
            "bbox_px": [bbox_x0, bbox_y0, bbox_x1, bbox_y1],
        }
        if height_override_m and height_override_m > 0:
            ref["height_m"] = height_override_m
        if storey_count and int(storey_count) > 0:
            # The count wins over a typed product. The count is what the artist
            # verified by eye and what AtlasVLMScaleCues reports; a stale
            # override silently beating it is the error this widget removes.
            ref["height_m"] = float(int(storey_count)) * float(storey_height_m)
            ref["storey_count"] = int(storey_count)
        apply_reference_scale(solve, [ref])
        return (solve, float(solve.camera.extrinsics.camera_position[1]))


class AtlasAssessImage:
    """VLM pre-flight for the whole DMP pipeline — wire it directly after
    LoadImage, BEFORE anything else consumes the photo.

    A vision-language model (Ollama / LM Studio / llama.cpp locally, or the
    `openai` provider — any OpenAI-compatible cloud endpoint + api_key, for
    users without local models; the same provider layer as
    `AtlasVLMScaleCues`) analyzes the photo against an
    expert instruction prompt encoding Atlas Camera's full settings knowledge
    (`inference.assessor.ATLAS_ASSESSMENT_SYSTEM_PROMPT`): scene type /
    depth-model choice, sky separation, depth-band layer design, disocclusion
    fill, edge mattes, relief tuning, scale-reference opportunities, and an
    honest camera-move viability rubric (score + max orbit degrees + what
    breaks first). The `report` output is human-readable (wire to a
    Show Text node); `settings_json` is the machine-readable
    recommended_settings block.

    STAGED 5-LAYER PLAN: the assessment also divides the photo into the
    staged master workflow's five fixed layers (sky + far/bg/mid/fg depth
    bands) and emits one SAM3 prompt STRING output per layer
    (`sam_prompt_*`) — wire them into the sky SAM3Segment and the four SAM
    SCOPE rows' prompt inputs so each row's segmentation prompt comes from
    the assessment instead of hand-typing. Not every image has every layer:
    an absent layer (no sky, empty mid band, ...) yields "" and the report
    says to leave that stage bypassed; only sky falls back to the literal
    "sky" (a no-match prompt there returns an empty mask, which IS the
    correct sky mask for a skyless photo).

    EXECUTION PAUSE — opt-in since 2026-07-11 (`auto_continue`, default ON):
    by default the node is ADVISORY: the assessment runs, its staged
    prompts/geometry flow downstream, and the same queue continues — the ✅
    solve gate (and the 📐 patch gate) are the workflow's checkpoints. With
    `auto_continue` OFF the original hard gate returns: while `proceed` is
    False the `image` output returns ExecutionBlocker — everything
    downstream of the photo is silently skipped, so the first Queue costs
    only the assessment; ▶ Continue Workflow approves THIS image (the
    assessment is cached per image+provider, so continuing never re-runs the
    VLM). Same native pause mechanism as 📐 Extract Angle gating.

    Advisory only, per the LLM-confirm principle: the VLM never changes a
    setting itself — it recommends, the artist decides. Fails soft to a
    "provider unreachable" report; `proceed` still works without an
    assessment.
    """
    RETURN_TYPES = ("IMAGE", "STRING", "STRING",
                    "STRING", "STRING", "STRING", "STRING", "STRING",
                    "STRING", "STRING", "STRING", "STRING",
                    "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("image", "report", "settings_json",
                    "sam_prompt_sky", "sam_prompt_far", "sam_prompt_bg",
                    "sam_prompt_mid", "sam_prompt_fg",
                    "geom_far", "geom_bg", "geom_mid", "geom_fg",
                    "band_far", "band_bg", "band_mid", "band_fg")
    FUNCTION = "assess"
    CATEGORY = "Atlas"
    ASSESS_OUTPUT_SLOTS = _ASSESS_OUTPUT_SLOTS
    # OUTPUT_NODE so the assessment ALWAYS runs and shows its report on the


    # node itself (ui.text, rendered by atlas_assess.js) — without this, a
    # graph where nothing consumed `report` gave zero visible output (found
    # live: "the VLM did nothing").
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "provider": (["ollama", "lmstudio", "llamacpp", "openai"], {"default": "ollama",
                    "tooltip": "VLM backend. ollama/lmstudio/llamacpp are local servers; "
                               "'openai' is any OpenAI-compatible CLOUD endpoint (api.openai.com "
                               "by default, OpenRouter etc. via base_url) for users without local "
                               "models — needs api_key. Blank model/base_url use each provider's "
                               "own defaults (same conventions as AtlasVLMScaleCues)."}),
                "model": ("STRING", {"default": "",
                    "tooltip": "Vision model id; blank = provider default (ollama: gemma3:4b)."}),
                "base_url": ("STRING", {"default": ""}),
                "extra_instructions": ("STRING", {"default": "", "multiline": True,
                    "tooltip": "Optional artist notes appended to the assessment request — e.g. "
                               "'the camera move is a slow dolly-in on the tower'. The VLM tailors "
                               "band/patch advice to the intended move."}),
                "proceed": ("BOOLEAN", {"default": False,
                    "tooltip": "OFF = the image output is paused (downstream skipped) so you can "
                               "read the report and apply settings first. Turn ON (or click "
                               "▶ Continue Workflow) and re-queue to run the full pipeline. "
                               "A ▶ Continue click approves THIS image only (see approved_for); "
                               "a manual toggle here is an unconditional override."}),
                "approved_for": ("STRING", {"default": "",
                    "tooltip": "Managed by ▶ Continue Workflow: the fingerprint of the image the "
                               "current proceed=True was approved for. When the input image "
                               "changes, the gate re-arms automatically instead of running a "
                               "stale approval. Leave empty when toggling proceed by hand "
                               "(empty = unconditional)."}),
                # APPENDED last (widgets_values is positional — never insert).
                "api_key": ("STRING", {"default": "",
                    "tooltip": "API key for the 'openai' cloud provider (ignored by local "
                               "providers). SAVED INTO THE WORKFLOW FILE — prefer leaving this "
                               "blank and setting the OPENAI_API_KEY environment variable so "
                               "shared workflows never carry your key."}),
                "offload_model": ("BOOLEAN", {"default": False,
                    "tooltip": "Free the VLM's VRAM after a SUCCESSFUL assessment so the heavy "
                               "pipeline (depth/SAM/LaMa) doesn't fight it for memory — the "
                               "assessment is cached per image, so ▶ Continue never reloads the "
                               "model. Per provider: ollama = keep_alive:0 (clean unload); "
                               "lmstudio = request ttl for JIT loads + the 'lms' CLI when on "
                               "PATH for GUI-loaded models; llamacpp = NOT possible (the server "
                               "owns its model — restart it to free VRAM); openai = nothing "
                               "local. A failed assessment keeps the model warm for the retry. "
                               "The report shows what actually happened."}),
                "auto_continue": ("BOOLEAN", {"default": True,
                    "tooltip": "ON (default): advisory mode — the assessment runs, its SAM "
                               "prompts/geometry flow downstream, and the SAME queue continues "
                               "without a ▶ Continue click; the ✅ solve gate (and the later 📐 "
                               "patch gate) become the workflow's checkpoints. Turn OFF to "
                               "restore the hard per-image gate: the image output blocks until "
                               "▶ Continue Workflow approves THIS image."}),
                "offload_ttl_s": ("INT", {"default": 2, "min": 1, "max": 3600,
                    "tooltip": "LM Studio only, with offload_model ON: idle seconds before "
                               "the VLM auto-evicts. 2 = free RAM immediately after each "
                               "assessment. 120-300 = linger so a BATCH of plates skips the "
                               "~10-20s reload per image, then free. Reload is automatic "
                               "(JIT) either way — the next assessment brings it back."}),
            },
        }

    def assess(self, image, provider="ollama", model="", base_url="",
               extra_instructions="", proceed=False, approved_for="",
               api_key="", offload_model=False, auto_continue=True,
               offload_ttl_s=2, **_extra):
        # **_extra: API-format exports can serialize the ▶ Continue Workflow
        # BUTTON widget as a bogus input key — tolerate unknown kwargs.
        import hashlib

        from atlas_camera.inference.assessor import (
            assess_image,
            staged_layer_bands,
            staged_layer_geometry,
            staged_layer_prompts,
        )

        # Cache per image+provider settings so flipping `proceed` (which
        # re-executes this node) doesn't re-run a 30-120s VLM call.
        key_src = image.cpu().numpy().tobytes()
        key = hashlib.md5(key_src).hexdigest() + f"|{provider}|{model}|{base_url}|{extra_instructions}"
        cached = _ATLAS_ASSESS_CACHE.get(key)
        if cached is None:
            tmp = _save_image_tensor_to_tmp(image)
            try:
                cached = assess_image(
                    tmp, provider=provider, model=model,
                    base_url=base_url.strip() or None,
                    api_key=api_key.strip() or None,
                    extra_instructions=extra_instructions,
                    offload_model=bool(offload_model),
                    offload_ttl_s=int(offload_ttl_s))
            finally:
                os.unlink(tmp)
            # Never cache FAILED assessments: the user typically starts the
            # provider after seeing the failure report — the retry must
            # actually retry.
            if cached.ok:
                if len(_ATLAS_ASSESS_CACHE) >= 8:
                    _ATLAS_ASSESS_CACHE.pop(next(iter(_ATLAS_ASSESS_CACHE)))
                _ATLAS_ASSESS_CACHE[key] = cached

        settings_json = json.dumps(
            (cached.payload or {}).get("recommended_settings", {}), indent=1) if cached.ok else "{}"

        # ▶ Continue approvals are per-image: a non-empty approved_for that
        # doesn't match the CURRENT image re-arms the gate (found live — the
        # proceed widget persists, so a new image sailed through the previous
        # image's approval). An empty approved_for with proceed=True is the
        # manual unconditional override.
        # auto_continue (default ON): advisory mode — never block; the solve
        # gate downstream is the first checkpoint. OFF restores the hard
        # per-image ▶ Continue gate with its stale-approval re-arming (whose
        # explanation advisory mode has no reason to show).
        gate = Gate.for_image(image, proceed=proceed, approved_for=approved_for,
                              bypass=bool(auto_continue))
        report = cached.report
        if not auto_continue:
            report = gate.annotate(
                report,
                "the input image changed since ▶ Continue was clicked — review the "
                "fresh assessment below, then ▶ Continue again for this image.",
                sep="\n\n")
        img_out = gate.route(image)
        # Staged 5-layer SAM prompts + per-band geometry recommendations —
        # plain strings, NOT gated: everything they feed (SAM3 nodes /
        # AtlasCleanPlateLayer) also consumes the gated image via the plate
        # rail, so the image blocker already pauses it. geom_* wires into
        # AtlasCleanPlateLayer.geometry_override ("" = no recommendation,
        # the layer node's own band_geometry combo applies).
        sam = staged_layer_prompts(cached.payload if cached.ok else {})
        geom = staged_layer_geometry(cached.payload if cached.ok else {})
        # Watertight band boundaries (jointly derived — adjacent bands share
        # edges by construction); "" when no assessment = nodes keep widgets.
        band = staged_layer_bands(cached.payload if cached.ok else {})

        # ui.text renders the report directly on the node (atlas_assess.js);
        # ui.fingerprint is what the ▶ button stamps into approved_for.
        # ui.sam_prompts / ui.sam_geometry let the frontend mirror the
        # resolved values into LINKED widgets — a widget converted to a
        # linked input keeps displaying its stale typed text otherwise
        # (found live: values flowed at execution but were invisible).
        return gate.envelope(
            report,
            (img_out, report, settings_json,
             sam["sky"], sam["far"], sam["bg"], sam["mid"], sam["fg"],
             geom["far"], geom["bg"], geom["mid"], geom["fg"],
             band["far"], band["bg"], band["mid"], band["fg"]),
            ui={"sam_prompts": [sam["sky"], sam["far"], sam["bg"],
                                sam["mid"], sam["fg"]],
                "sam_geometry": [geom["far"], geom["bg"],
                                 geom["mid"], geom["fg"]],
                "sam_bands": [band["far"], band["bg"],
                              band["mid"], band["fg"]]})


class AtlasSolveGate:
    """✅ Solve-confirm checkpoint — pause the heavy graph until the artist
    approves the camera solve.

    The third gate in the established family (AtlasAssessImage gates the
    whole graph on VLM pre-flight; 📐 pauses the patch branch): wire
    `preview_solve → viewport` for an always-live view of the incoming or
    compass-corrected camera and `solve → the heavy stack` (grid-1024 band
    layers, sky dome, Fixer, exports — the minutes). The first Queue costs a
    solve and a thumbnail-grade preview; check the camera in ℹ/📊, drag the
    compass if gravity is wrong, click ✅ Approve Solve, and the re-queue runs
    the expensive graph exactly once, on the orientation you signed off.

    Approval is fingerprint-scoped to (solve camera + source image): a new
    photo OR a re-solve with different settings re-arms the gate instead of
    sailing through a stale approval (the persisted-gating rule every gate
    here follows). Empty `approved_for` with proceed=True stays the manual
    unconditional override. Outside a ComfyUI runtime the gate degrades to
    pass-through (no ExecutionBlocker available).
    """
    RETURN_TYPES = ("ATLAS_SOLVE", "STRING", "ATLAS_SOLVE")
    RETURN_NAMES = ("solve", "report", "preview_solve")
    FUNCTION = "gate"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "solve": ("ATLAS_SOLVE",),
                "source_image": ("IMAGE", {"tooltip":
                    "The photo this solve came from — part of the approval "
                    "identity, so swapping the image re-arms the gate."}),
            },
            "optional": {
                "proceed": ("BOOLEAN", {"default": False, "tooltip":
                    "While off, the solve output returns ExecutionBlocker and "
                    "everything downstream of the gate is silently paused. "
                    "The ✅ Approve Solve button sets this and re-queues."}),
                "approved_for": ("STRING", {"default": "", "tooltip":
                    "Fingerprint of the solve+image the current approval was "
                    "given for (stamped by ✅). Mismatch re-arms the gate. "
                    "Leave empty when toggling proceed by hand to approve "
                    "unconditionally."}),
                # APPENDED: saved workflows store widgets positionally.
                "apply_override": ("BOOLEAN", {"default": False,
                    "tooltip": "Use the gate's visual gravity compass instead "
                               "of the incoming solved gravity."}),
                "pitch_deg": ("FLOAT", {"default": 0.0, "min": -89.0,
                    "max": 89.0, "step": 0.05,
                    "tooltip": "Absolute camera pitch; positive looks down."}),
                "roll_deg": ("FLOAT", {"default": 0.0, "min": -180.0,
                    "max": 180.0, "step": 0.05,
                    "tooltip": "Absolute camera roll; positive turns the scene "
                               "counter-clockwise."}),
                # APPENDED: saved workflows store widgets positionally.
                "heading_override": ("BOOLEAN", {"default": False,
                    "tooltip": "Enable the central world XYZ heading ring to "
                               "align the horizontal grid."}),
                "heading_deg": ("FLOAT", {"default": 0.0, "min": -180.0,
                    "max": 180.0, "step": 0.05,
                    "tooltip": "Absolute Atlas world heading: 0 faces -Z; +90 "
                               "faces +X."}),
            },
        }

    def gate(self, solve, source_image, proceed=False, approved_for="",
             apply_override=False, pitch_deg=0.0, roll_deg=0.0,
             heading_override=False, heading_deg=0.0, **_extra):
        # **_extra: API-format exports can serialize the button widget as a
        # bogus input key — tolerate unknown kwargs (AssessImage precedent).
        import math as _math

        np = _require_numpy()

        reviewed_solve = solve
        if apply_override:
            reviewed_solve, _ = AtlasGravityOverride().override(
                solve, pitch_deg=float(pitch_deg), roll_deg=float(roll_deg),
                heading_override=bool(heading_override),
                heading_deg=float(heading_deg))
            meta = dict(reviewed_solve.debug_metadata or {})
            meta["gravity_compass"] = {
                "active": True, "approved_at_solve_gate": False,
                "pitch_deg": float(pitch_deg), "roll_deg": float(roll_deg),
            }
            if heading_override:
                meta["gravity_compass"].update({
                    "heading_override": True,
                    "heading_deg": float(heading_deg),
                })
            reviewed_solve.debug_metadata = meta

        # Fingerprint the REVIEWED orientation, not the raw input. Changing
        # the compass therefore re-arms a previous approval.
        gate = Gate.for_solve(reviewed_solve, source_image,
                              proceed=proceed, approved_for=approved_for)
        if apply_override:
            reviewed_solve.debug_metadata["gravity_compass"][
                "approved_at_solve_gate"] = bool(gate.approved)
        intr = reviewed_solve.camera.intrinsics
        extr = reviewed_solve.camera.extrinsics
        try:
            vm = np.array(extr.camera_view_matrix, dtype=np.float64)
            fwd = np.linalg.inv(vm)[:3, :3] @ np.array([0.0, 0.0, -1.0])
            # Atlas artist convention: positive pitch means looking DOWN.
            pitch = -_math.degrees(_math.asin(max(-1.0, min(1.0, float(fwd[1])))))
        except Exception:
            pitch = float("nan")
        fov = (2 * _math.degrees(_math.atan((intr.image_width or 0) /
               (2 * intr.fx_px))) if intr.fx_px else float("nan"))
        cam_h = (extr.camera_position or (0, float("nan"), 0))[1]
        meta = reviewed_solve.debug_metadata or {}
        from atlas_camera.core.scene_health import scale_health
        sh = scale_health(reviewed_solve)
        lines = [
            "✅ SOLVE APPROVED — heavy graph running." if gate.passed else
            "⏸ SOLVE GATE — downstream paused. Review, then ✅ Approve Solve.",
            (f"focal: {intr.focal_length_mm:.1f}mm ({fov:.1f}° hFOV) on "
             f"{intr.sensor_width_mm}mm") if intr.focal_length_mm else "focal: n/a",
            f"camera height: {cam_h:.2f}m  (scale: {sh.status} / "
            f"{meta.get('scale_source', 'n/a')})",
            f"pitch: {pitch:+.1f}°  (positive = down)",
            (f"gravity: COMPASS OVERRIDE  pitch {float(pitch_deg):+.1f}° / "
             f"roll {float(roll_deg):+.1f}°" +
             (f" / heading {float(heading_deg):+.1f}°" if heading_override else "")
             if apply_override else
             "gravity: incoming solve"),
            (f"confidence: {reviewed_solve.confidence:.2f}  ({reviewed_solve.source_method})"
             if getattr(reviewed_solve, "confidence", None) is not None else ""),
        ]
        if not sh.safe_to_export:
            lines.insert(1, f"⚠ SCALE NOT VERIFIED — {sh.detail}")
        report = gate.annotate(
            "\n".join(l for l in lines if l),
            "the solve or image changed since approval — review and ✅ Approve again.")
        # preview_solve is deliberately UNGATED: it lets the viewport show
        # exactly what the artist is about to approve.  The existing solve
        # and report slots stay in positions 0/1 for saved workflows.
        return gate.envelope(
            report, (gate.route(reviewed_solve), report, reviewed_solve),
            ui={"source_image": [_image_tensor_to_preview_b64(
                source_image, quality=78, max_side=1024)]})


class AtlasSceneHealthGate:
    """🩺 Scene-health checkpoint before the exporters — Gate 4 of the family.

    Runs core.scene_health.evaluate_scene_health (the SAME red-flag engine
    AtlasDebugReport renders) and, when the level is warn/fail, holds the
    solve until the artist clicks ✅ Acknowledge & Continue. Ship-closed
    approval-gate semantics (the SolveGate pattern, `_solve_fingerprint`
    identity) rather than a hard fail — per the engineering-recommendations
    doctrine: the user may OVERRIDE a warning but never LOSE it. Every
    execution (blocked or flowing) stamps
    ``debug_metadata["scene_health"] = {**report, acknowledged, evaluated_at}``
    onto the solve (in place — additive metadata, geometry untouched), so an
    acknowledged warning rides into every DCC export, review report, and
    manifest downstream. ``pass_through_on_pass`` (default ON) means a clean
    scene flows with zero clicks — the gate only costs friction when
    something is actually wrong.
    """

    RETURN_TYPES = ("ATLAS_SOLVE", "STRING")
    RETURN_NAMES = ("solve", "report")
    FUNCTION = "gate"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "solve": ("ATLAS_SOLVE",),
                "source_image": ("IMAGE",),
            },
            "optional": {
                "depth": ("ATLAS_DEPTH_MAP", {
                    "tooltip": "Shared AtlasDepthMap — enables the negative-depth check."}),
                "status_1": ("STRING", {"forceInput": True, "default": ""}),
                "status_2": ("STRING", {"forceInput": True, "default": ""}),
                "status_3": ("STRING", {"forceInput": True, "default": ""}),
                "status_4": ("STRING", {"forceInput": True, "default": ""}),
                "pass_through_on_pass": ("BOOLEAN", {"default": True,
                    "tooltip": "A PASS-level report flows without a click; warn/fail "
                               "always needs ✅ Acknowledge & Continue."}),
                "proceed": ("BOOLEAN", {"default": False,
                    "tooltip": "Acknowledge the current flags and let the solve flow. "
                               "Ships OFF; the ✅ button sets it + the fingerprint."}),
                "approved_for": ("STRING", {"default": "",
                    "tooltip": "Fingerprint of the acknowledged solve+image; a re-solve "
                               "or swapped photo re-arms the gate."}),
            },
        }

    def gate(self, solve, source_image, depth=None,
             status_1="", status_2="", status_3="", status_4="",
             pass_through_on_pass=True, proceed=False, approved_for="", **_extra):
        import datetime

        from atlas_camera.core.scene_health import evaluate_scene_health

        statuses = {f"status_{i}": s for i, s in
                    enumerate((status_1, status_2, status_3, status_4), 1) if s}
        health = evaluate_scene_health(
            solve, depth, scope_statuses=statuses,
            matte_coverage_fn=AtlasDebugReport._matte_coverage)
        # A clean report is its own bypass: pass_through_on_pass lets a
        # flag-free scene flow with zero clicks, while warn/fail still needs
        # the explicit acknowledgement.
        gate = Gate.for_solve(
            solve, source_image, proceed=proceed, approved_for=approved_for,
            bypass=(health.level == "pass" and bool(pass_through_on_pass)))
        approval = gate.approved
        effective = gate.passed

        # The indelible stamp — acknowledged=True only for an explicit
        # override of a warn/fail report, never for a clean pass-through.
        meta = getattr(solve, "debug_metadata", None)
        if isinstance(meta, dict):
            meta["scene_health"] = {
                **health.to_dict(),
                "acknowledged": bool(approval and health.level != "pass"),
                "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            }

        marks = {"fail": "✖", "warn": "⚠"}
        lines = []
        if health.level == "pass":
            lines.append("🩺 SCENE HEALTH: PASS — no flags."
                         + ("" if effective else "  (pass_through_on_pass is OFF — ✅ to continue.)"))
        else:
            state = ("acknowledged — exporting WITH warnings recorded" if effective
                     else "downstream paused. Review, fix, or ✅ Acknowledge & Continue.")
            lines.append(f"🩺 SCENE HEALTH: {health.level.upper()} "
                         f"({len(health.flags)} flag(s)) — {state}")
            for f in health.flags:
                lines.append(f"  {marks.get(f.severity, '•')} {f.message}")
        report = gate.annotate(
            "\n".join(lines),
            "the solve or image changed since the acknowledgement — review and ✅ again.")
        return gate.envelope(report, (gate.route(solve), report))


class AtlasVLMScaleCues:
    """Detect scale-reference objects with a local vision-language model.

    Runs a local VLM (LM Studio / llama.cpp / Ollama) to find known-size objects
    (people, doors, cars, …) and emits ``scale_references`` JSON for
    AtlasApplyScaleReferences. Requires a running local VLM server — or, for
    users without local models, the ``openai`` provider: any OpenAI-compatible
    cloud endpoint via ``base_url`` + ``api_key``. The model must return pixel
    bounding boxes. Advisory only — nothing is applied without the artist
    confirming in AtlasApplyScaleReferences.
    """
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("scale_references", "summary")
    FUNCTION = "analyze"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {
                "provider": (["ollama", "lmstudio", "llamacpp", "openai"], {"default": "ollama",
                    "tooltip": "ollama/lmstudio/llamacpp are local; 'openai' is any "
                               "OpenAI-compatible cloud endpoint (needs api_key)."}),
                "model": ("STRING", {"default": ""}),
                "base_url": ("STRING", {"default": "", "tooltip": "Blank = provider default URL"}),
                "min_confidence": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                # APPENDED last (widgets_values is positional — never insert).
                "api_key": ("STRING", {"default": "",
                    "tooltip": "API key for the 'openai' cloud provider (ignored by local "
                               "providers). SAVED INTO THE WORKFLOW FILE — prefer the "
                               "OPENAI_API_KEY environment variable for shared workflows."}),
            },
        }

    def analyze(self, image, provider="ollama", model="", base_url="", min_confidence=0.0,
                api_key=""):
        from atlas_camera.inference.multimodal_helper import (
            create_multimodal_provider,
            scale_references_from_observation,
        )
        from atlas_camera.reference_data import load_scale_references

        tmp = _save_image_tensor_to_tmp(image)
        try:
            candidate_ids = [r.id for r in load_scale_references()]
            prov = create_multimodal_provider(provider, model=model, base_url=base_url or None,
                                              api_key=api_key.strip() or None)
            obs = prov.analyze_image(tmp, candidate_reference_ids=candidate_ids)
            # The node is the only place that knows the plate's pixel size, so
            # it is the only place that can check whether a counted facade is
            # fully inside the frame. A truncated one measures the camera
            # confidently and wrongly.
            shape = getattr(image, "shape", None)
            image_size = ((int(shape[2]), int(shape[1]))
                          if shape is not None and len(shape) >= 3 else None)
            refs = scale_references_from_observation(
                obs, min_confidence=min_confidence, image_size=image_size)
            lines = [obs.summary or "VLM analysis complete."]
            for r in refs:
                target = r.get("reference_id") or f"{r.get('height_m')} m"
                storeys = (f"  {r['storey_count']} storeys x "
                           f"{r['storey_height_m']:g} m" if r.get("storey_count") else "")
                lines.append(f"• {r.get('label')} → {target}{storeys}  "
                             f"bbox={r['bbox_px']}  conf={r['confidence']:.2f}")
            # Never drop a reference silently — gate doctrine.
            lines.extend(str(w) for w in (obs.warnings or []))
            if not refs:
                lines.append("(no usable scale references detected)")
            return (json.dumps(refs), "\n".join(str(s) for s in lines if s))
        except Exception as exc:  # provider offline / model missing — fail soft
            return ("[]", f"VLM scale cues unavailable: {exc}")
        finally:
            os.unlink(tmp)


class AtlasApplyScaleReferences:
    """Apply VLM/JSON scale references to a solve — only when the artist confirms.

    Takes ``scale_references`` JSON (from AtlasVLMScaleCues or hand-written) and,
    when ``confirm`` is on, rescales the solve's metric camera height via single-view
    geometry. With ``confirm`` off the references are recorded as candidates only
    (LLM cues are never auto-promoted; the toggle is the one-click confirmation).
    """
    RETURN_TYPES = ("ATLAS_SOLVE", "FLOAT", "STRING")
    RETURN_NAMES = ("solve", "camera_height_m", "report")
    FUNCTION = "apply"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "solve": ("ATLAS_SOLVE",),
                "scale_references": ("STRING", {"default": "[]", "multiline": True,
                    "tooltip": "JSON list of scale references (from AtlasVLMScaleCues)."}),
            },
            "optional": {
                "confirm": ("BOOLEAN", {"default": False,
                    "tooltip": "Confirm to actually rescale the camera. Off = record candidates only."}),
                "min_confidence": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    def apply(self, solve, scale_references, confirm=False, min_confidence=0.0):
        from atlas_camera.core.solver import apply_reference_scale
        try:
            refs = json.loads(scale_references) if scale_references.strip() else []
        except json.JSONDecodeError:
            refs = []
        if not isinstance(refs, list):
            refs = []
        if min_confidence > 0:
            refs = [r for r in refs if float(r.get("confidence", 1.0)) >= min_confidence]

        apply_reference_scale(solve, refs, adopt=bool(confirm))
        rs = solve.debug_metadata.get("reference_scale", {})
        report = json.dumps({
            "confirmed": bool(confirm),
            "adopted": rs.get("adopted"),
            "scale_source": solve.debug_metadata.get("scale_source"),
            "camera_height_m": rs.get("camera_height_m"),
            "confidence": rs.get("confidence"),
            "references_in": len(refs),
        }, indent=2)
        return (solve, float(solve.camera.extrinsics.camera_position[1]), report)


class AtlasFaceScaleReference:
    """🙂 Metric camera height from a person's FACE — the reference that survives a crop.

    `AtlasReferenceScaleSolve` is still the stronger anchor whenever the subject's
    feet are visible: an object standing on the ground pins scale with no stature
    assumption at all. Reach for this node when that is impossible — a half-body
    portrait, a seated subject, a figure behind a car or a wall, a tight crop.
    A face is visible in all of those, and a face has a known size.

    Mark the feature one of two ways:
      * wire a `face_mask` (`AtlasSAM3Mask` with concepts like "human face" or
        "human head" is the intended source, but any segmenter's MASK works), or
      * type a `bbox_override` of "x0,y0,x1,y1" to mark it by hand.

    `metric` says WHAT the marked box spans, because a face mask (chin to
    hairline) and a head mask (chin to crown) are different real dimensions —
    0.185 m against 0.235 m. Getting it wrong scales the measured subject
    DISTANCE by that same ~21%; camera height moves less, in proportion to how
    far the anchor sits from camera level, so a face near lens height shifts it
    only centimetres. The node supplies the constant for whichever you pick.

    Accuracy, stated plainly. This is a **tier-1.5** anchor — better than the
    assumed default, weaker than a ground reference — because two assumptions
    compound: the anthropometric constant has population spread, and `stature_m`
    is assumed on top of it. The report carries an uncertainty band from the
    former; the latter is yours to judge. Interpupillary distance is NOT the
    precision win it is often claimed to be (~5.6% CV against stature's ~4-6%);
    its value is that it is measurable when nothing else is.

    Like `AtlasApplyScaleReferences`, rescaling is gated behind `confirm` — an
    automatically detected reference is never auto-promoted.

    Measures a distance between two image points and nothing else: no face
    embedding, descriptor or landmark set is computed or written to the solve,
    so no biometric identifier can persist into an exported solve JSON.
    """
    RETURN_TYPES = ("ATLAS_SOLVE", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("solve", "camera_height_m", "measurement", "report")
    FUNCTION = "measure"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        from atlas_camera.core.face_scale import DEFAULT_STATURE_M, face_metric_choices
        return {
            "required": {
                "solve": ("ATLAS_SOLVE",),
                "metric": (face_metric_choices(), {"default": "head_chin_to_crown",
                    "tooltip": "What the marked box spans. A face mask (chin to "
                               "hairline, 0.185 m) and a head mask (chin to crown, "
                               "0.235 m) differ by ~21% — the mix-up scales the "
                               "measured subject distance by that much."}),
            },
            "optional": {
                "face_mask": ("MASK", {"tooltip": "Face/head mask — e.g. AtlasSAM3Mask "
                              "with concepts='human face'. Its bounding box is measured."}),
                "bbox_override": ("STRING", {"default": "", "tooltip":
                    "Mark by hand as 'x0,y0,x1,y1' in pixels. Wins over face_mask."}),
                "stature_m": ("FLOAT", {"default": DEFAULT_STATURE_M, "min": 0.5, "max": 2.5,
                    "step": 0.01, "tooltip": "Assumed standing height of THIS subject. "
                    "Enters the result directly — the dominant error term."}),
                "size_override_m": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0,
                    "step": 0.001, "tooltip": "0 = use the population constant for the "
                    "chosen metric; else the subject's measured size in metres."}),
                "confirm": ("BOOLEAN", {"default": False,
                    "tooltip": "Confirm to actually rescale the solve. Off = measure "
                               "and report only."}),
            },
        }

    @staticmethod
    def _bbox_from_override(text):
        parts = [p.strip() for p in str(text or "").replace(";", ",").split(",") if p.strip()]
        if len(parts) != 4:
            raise ValueError(
                f"bbox_override needs 4 numbers 'x0,y0,x1,y1', got {len(parts)}: {text!r}")
        try:
            x0, y0, x1, y1 = (float(p) for p in parts)
        except ValueError as exc:
            raise ValueError(f"bbox_override is not numeric: {text!r}") from exc
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    @staticmethod
    def _bbox_from_mask(mask):
        np = _require_numpy()
        m = mask[0] if getattr(mask, "ndim", 2) == 3 else mask
        arr = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
        ys, xs = np.nonzero(np.asarray(arr) > 0.5)
        if xs.size == 0:
            raise ValueError(
                "face_mask is empty — the segmenter matched nothing. SAM3 misses are "
                "SILENT, so check its report and try a different concept word "
                "('human face', 'human head', 'person's head').")
        return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

    def measure(self, solve, metric="head_chin_to_crown", face_mask=None,
                bbox_override="", stature_m=None, size_override_m=0.0, confirm=False):
        from atlas_camera.core.face_scale import (
            DEFAULT_STATURE_M, FACE_METRICS, camera_height_from_face,
        )
        from atlas_camera.core.solver import rescale_camera_height
        np = _require_numpy()

        if stature_m is None:
            stature_m = DEFAULT_STATURE_M

        if str(bbox_override or "").strip():
            bbox = self._bbox_from_override(bbox_override)
            source = "bbox_override"
        elif face_mask is not None:
            bbox = self._bbox_from_mask(face_mask)
            source = "face_mask"
        else:
            raise ValueError(
                "AtlasFaceScaleReference: nothing marked — wire a face_mask or type a "
                "bbox_override 'x0,y0,x1,y1'.")

        x0, y0, x1, y1 = bbox
        # A mask bounding box is measured along the metric's own axis: the
        # vertical metrics want the box's top/bottom at its horizontal centre,
        # the horizontal ones its left/right at the vertical centre. Measuring
        # the wrong axis is silently plausible, so it follows the table.
        if FACE_METRICS[metric]["axis"] == "vertical":
            mid_x = (x0 + x1) / 2.0
            point_a, point_b = (mid_x, y0), (mid_x, y1)
        else:
            mid_y = (y0 + y1) / 2.0
            point_a, point_b = (x0, mid_y), (x1, mid_y)

        K = solve.camera.intrinsics
        fx = float(K.fx_px or 0.0)
        fy = float(K.fy_px or fx)
        cam_spec = CameraSpec.from_intrinsics(K)
        cx, cy = cam_spec.cx, cam_spec.cy
        # View-matrix convention (CLAUDE.md): the world->cam rotation comes from
        # the 4x4's rotation block, never the transpose-ambiguous bare 3x3.
        world_to_cam = np.asarray(
            solve.camera.extrinsics.camera_view_matrix, dtype=np.float64)[:3, :3]

        result = camera_height_from_face(
            point_a, point_b, metric=metric, rotation=world_to_cam,
            fx=fx, fy=fy, cx=cx, cy=cy, stature_m=float(stature_m),
            size_override_m=float(size_override_m) or None)

        payload = result.to_dict()
        payload.update({
            "marked_from": source,
            "bbox_px": [x0, y0, x1, y1],
            "stature_m": float(stature_m),
            "trust_tier": "1.5_face_reference",
        })

        adopted = bool(confirm and result.camera_height)
        if adopted:
            rescale_camera_height(solve, result.camera_height)
            solve.source_method = f"{solve.source_method}+face_scale"
            solve.debug_metadata["scale_source"] = "face_reference"
            solve.camera.confidence = solve.camera.confidence.with_metric(
                "scale", float(result.consistency))
        solve.debug_metadata["face_scale"] = {**payload, "adopted": adopted}

        spec = FACE_METRICS.get(metric, {})
        lines = [
            f"AtlasFaceScaleReference: {spec.get('label', metric)} from {source}",
            f"  box {int(x1 - x0)}x{int(y1 - y0)} px | assumed size "
            f"{result.real_size_m if result.real_size_m else '-'} m | stature {stature_m:.2f} m",
        ]
        if result.camera_height:
            band = f" ±{result.camera_height_sd:.3f}" if result.camera_height_sd else ""
            lines += [
                f"  camera height {result.camera_height:.3f}{band} m "
                f"(anthropometric spread only — the stature assumption is on top)",
                f"  subject distance {result.distance_m:.2f} m | consistency "
                f"{result.consistency:.2f}",
                f"  {'RESCALED' if adopted else 'measured only — set confirm to rescale'}",
                "  tier-1.5: prefer AtlasReferenceScaleSolve when the feet are visible.",
            ]
        else:
            lines.append(f"  NO RESULT: {result.reason}")

        return (solve, float(result.camera_height or 0.0),
                json.dumps(payload, indent=2), "\n".join(lines))


_RECORD3D_CONFIDENCE_FLOOR = {"any": 0, "medium": 1, "high": 2}


def _record3d_frame_outputs(frame, solve, *, rgb_size, depth_resolution,
                            min_confidence, device_hint, warnings, header,
                            source_label="Capture"):
    """A Record3DFrame + its solve -> the shared node outputs.

    Used by BOTH the `.r3d` loader and the live USB stream. The device hands
    over the same payload either way, so the confidence gating, the NEAREST
    resample and the metric-depth bookkeeping must be identical — duplicating
    them per node is how a streamed depth map quietly ends up on a different
    scale from a captured one.

    Returns ``(image, depth_result, confidence_mask, report_lines)``. The solve's
    ``debug_metadata`` is updated in place.
    """
    from atlas_camera.inference.depth_estimator import DepthResult
    from atlas_camera.core.solver import _resize_depth

    np = _require_numpy()
    torch = _require_torch()
    rgb_w, rgb_h = rgb_size

    # ---- colour -------------------------------------------------------------
    # A streamed frame arrives already decoded; a captured one is JPEG bytes.
    # Preferring the array avoids a pointless re-encode AND the quality loss it
    # would cost.
    image = None
    if getattr(frame, "rgb_array", None) is not None:
        arr = np.asarray(frame.rgb_array)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32) / (255.0 if arr.dtype == np.uint8 else 1.0)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            image = torch.from_numpy(np.ascontiguousarray(arr[:, :, :3]))[None]
    elif frame.rgb_jpeg:
        try:
            from PIL import Image
            pil = Image.open(io.BytesIO(frame.rgb_jpeg))
            image = _pil_to_image_tensor(pil)
            if (pil.width, pil.height) != (rgb_w, rgb_h):
                warnings.append(
                    f"Colour frame decoded at {pil.width}x{pil.height} but metadata "
                    f"says {rgb_w}x{rgb_h}; intrinsics follow the metadata.")
        except Exception as exc:  # noqa: BLE001 - a bad JPEG must not kill the solve
            warnings.append(f"Colour frame could not be decoded ({exc}); emitting black.")
    if image is None:
        image = torch.zeros((1, rgb_h, rgb_w, 3), dtype=torch.float32)
        warnings.append(f"No colour frame in this {source_label.lower()} — image output is black.")

    # ---- depth + confidence -------------------------------------------------
    depth_result = None
    conf_mask = torch.zeros((1, rgb_h, rgb_w), dtype=torch.float32)
    if frame.depth is not None:
        depth = np.asarray(frame.depth, dtype=np.float32).copy()
        floor = _RECORD3D_CONFIDENCE_FLOOR[min_confidence]
        rejected = 0
        if frame.confidence is not None and floor > 0:
            keep = np.asarray(frame.confidence) >= floor
            rejected = int((~keep).sum())
            depth[~keep] = np.nan
        elif floor > 0:
            warnings.append(
                f"{source_label} carries no .conf plane — min_confidence could not be applied.")

        conf_src = (np.asarray(frame.confidence).astype(np.float32) / 2.0
                    if frame.confidence is not None
                    else np.ones_like(depth, dtype=np.float32))

        if depth_resolution == "colour_frame":
            depth = _resize_depth(depth, rgb_w, rgb_h)
            conf_src = _resize_depth(conf_src, rgb_w, rgb_h)
        conf_mask = torch.from_numpy(np.ascontiguousarray(conf_src)).unsqueeze(0)

        valid = np.isfinite(depth) & (depth > 0)
        depth_result = DepthResult(
            depth=depth,
            is_metric=True,  # ARKit sceneDepth is metres, measured
            model_id="record3d/arkit_scene_depth",
            image_width=int(depth.shape[1]),
            image_height=int(depth.shape[0]),
            near=float(depth[valid].min()) if valid.any() else 0.0,
            far=float(depth[valid].max()) if valid.any() else 0.0,
            metadata={
                "source": "measured_lidar",
                "native_width": frame.depth_size[0],
                "native_height": frame.depth_size[1],
                "resampled_to": depth_resolution,
                "resample_filter": "nearest",
                "min_confidence": min_confidence,
                "rejected_px": rejected,
                "device": device_hint,
            },
        )
        solve.debug_metadata["record3d_depth"] = depth_result.summary()
    else:
        warnings.append(f"{source_label} has no depth frames — camera solve only.")

    native = f"{frame.depth_size[0]}x{frame.depth_size[1]}" if frame.depth_size[0] else "none"
    lines = [
        header,
        f"  colour {rgb_w}x{rgb_h} | depth {native}"
        + (f" -> {depth_result.image_width}x{depth_result.image_height}"
           if depth_result is not None and depth_resolution == "colour_frame" else ""),
        f"  MEASURED intrinsics fx={solve.camera.intrinsics.fx_px:.1f} "
        f"cx={solve.camera.intrinsics.cx_px:.1f} cy={solve.camera.intrinsics.cy_px:.1f}",
        f"  MEASURED pose {tuple(round(v, 3) for v in solve.camera.extrinsics.camera_position)} m "
        "(ARKit, gravity-aligned — no -Z canonicalization applied)",
    ]
    if depth_result is not None:
        lines.append(
            f"  metric depth {depth_result.near:.2f}–{depth_result.far:.2f} m, "
            f"{depth_result.metadata['rejected_px']} px below '{min_confidence}' confidence")
    if warnings:
        lines.append("")
        lines.extend(f"  NOTE: {w}" for w in warnings)

    solve.debug_metadata["warnings"] = warnings
    return image, depth_result, conf_mask, lines


class AtlasLoadRecord3D:
    """📱 Load a Record3D `.r3d` iPhone/iPad capture — MEASURED camera + metric depth.

    A third solve source alongside vanishing points and the learned prior, and
    the only one whose numbers are measured rather than inferred: Apple's
    factory per-lens intrinsics and a gravity-aligned ARKit pose in metres.

    Read the depth honestly. ARKit's LiDAR ``sceneDepth`` is **256x192** no
    matter how large the colour frame is — roughly 0.05 MP against a 12-48 MP
    plate. It is not a high-resolution surface and upsampling it here invents
    no detail (the resample is deliberately NEAREST, so every output sample is
    a real measurement rather than an interpolation that would read as
    structure downstream). What it IS is metric ground truth: wire it into
    ``AtlasDepthCombine`` as ``depth_base`` with a MoGe/Depth-Anything estimate
    as ``depth_detail_src`` in ``high_freq_detail`` mode, and the monocular
    model supplies the resolution while the LiDAR pins the scale. That collapses
    Atlas's tier-2 (estimated depth) and tier-3 (assumed camera height) scale
    guessing into a tier-1 measurement.

    ``min_confidence`` gates on ARKit's own per-pixel confidence: rejected
    pixels become NaN, which the relief mesh already treats as a hole and tears
    around — the same mechanism as any other invalid depth, not a new one.
    """
    RETURN_TYPES = ("IMAGE", "ATLAS_SOLVE", "ATLAS_DEPTH_MAP", "MASK", "STRING")
    RETURN_NAMES = ("image", "solve", "depth", "confidence_mask", "report")
    FUNCTION = "load"
    CATEGORY = "Atlas/advanced"

    _CONFIDENCE_FLOOR = {"any": 0, "medium": 1, "high": 2}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "capture_path": ("STRING", {"default": "", "tooltip":
                    "Path to a Record3D .r3d file, or to an already-extracted capture folder."}),
            },
            "optional": {
                "frame_index": ("INT", {"default": 0, "min": 0, "max": 100000,
                    "tooltip": "Which frame of the capture to solve. A capture is a "
                               "camera MOVE — every frame shares one world origin."}),
                "depth_resolution": (["colour_frame", "native"], {"default": "colour_frame",
                    "tooltip": "colour_frame: nearest-upsample the 256x192 depth to the plate "
                               "size so it lines up with the image. native: leave it at sensor "
                               "resolution."}),
                "min_confidence": (["any", "medium", "high"], {"default": "medium",
                    "tooltip": "ARKit per-pixel confidence floor. Rejected pixels become NaN "
                               "(a hole the relief mesh tears around)."}),
            },
        }

    def load(self, capture_path, frame_index=0, depth_resolution="colour_frame",
             min_confidence="medium"):
        from atlas_camera.importers.record3d import Record3DCapture

        _require_numpy()
        _require_torch()

        path = str(capture_path or "").strip()
        if not path:
            raise ValueError("AtlasLoadRecord3D: capture_path is empty — point it at a .r3d file.")

        with Record3DCapture.open(path) as capture:
            index = max(0, min(int(frame_index), capture.n_frames - 1))
            frame = capture.frame(index)
            solve = capture.solve(index)
            rgb_w, rgb_h = capture.rgb_size
            warnings = list(capture.warnings)
            device_hint, n_frames, fps = capture.device_hint, capture.n_frames, capture.fps

        if index != int(frame_index):
            warnings.append(
                f"frame_index {int(frame_index)} is past the end — clamped to {index} "
                f"of {n_frames} frames.")

        image, depth_result, conf_mask, report_lines = _record3d_frame_outputs(
            frame, solve,
            rgb_size=(rgb_w, rgb_h),
            depth_resolution=depth_resolution,
            min_confidence=min_confidence,
            device_hint=device_hint,
            warnings=warnings,
            header=f"AtlasLoadRecord3D: frame {index + 1}/{n_frames} @ {fps:g}fps — {device_hint}",
        )
        return (image, solve, depth_result, conf_mask, "\n".join(report_lines))


class AtlasStreamRecord3D:
    """📲 Grab a LIVE frame from a Record3D USB stream — measured camera + metric depth.

    The streaming twin of ``AtlasLoadRecord3D``. Record3D publishes the same
    payload over USB that it writes into a ``.r3d`` — RGB, LiDAR depth,
    per-pixel confidence, Apple's calibrated intrinsics and a gravity-aligned
    ARKit pose — so this is a second SOURCE into one pipeline rather than a
    second pipeline. Both route through
    ``importers.record3d.build_measured_solve``, which is what keeps a streamed
    camera and a captured one from disagreeing about a scene the device measured
    identically.

    Point the phone, run the graph, get a solve. No file, no transfer, no cloud —
    which is the practical difference: iterating on framing costs one graph run
    instead of a capture-export-copy round trip.

    REQUIREMENTS, in the order they usually bite:
      1. ``pip install record3d`` in the ComfyUI environment.
      2. Record3D open on the phone in USB streaming mode, phone unlocked.
      3. **Windows only:** Apple Mobile Device Support, which ships with iTunes
         or the Apple Devices app. It provides the libusbmuxd transport. Without
         it the device list comes back EMPTY rather than erroring, so a missing
         driver is indistinguishable from an unplugged phone — the node's error
         says so rather than leaving it to be guessed at.

    ``settle_frames`` exists because ARKit's tracking is still converging in the
    first moments of a stream: an early pose can correct itself a beat later, and
    a solve built from one is measured but measured badly — while looking
    entirely legitimate afterwards. Discarding a few frames costs a fraction of a
    second and removes the failure mode.

    Depth is ARKit's 256x192 ``sceneDepth``, exactly as in the file path: low
    resolution but METRIC ground truth. The productive use is the same — feed it
    to ``AtlasDepthCombine`` as ``depth_base`` with a MoGe estimate as
    ``depth_detail_src``, so the monocular model supplies resolution while the
    LiDAR pins scale.
    """
    RETURN_TYPES = ("IMAGE", "ATLAS_SOLVE", "ATLAS_DEPTH_MAP", "MASK", "STRING")
    RETURN_NAMES = ("image", "solve", "depth", "confidence_mask", "report")
    FUNCTION = "grab"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "device_index": ("INT", {"default": 0, "min": 0, "max": 8,
                    "tooltip": "Which connected device to stream from. 0 unless you have "
                               "more than one phone attached."}),
                "settle_frames": ("INT", {"default": 5, "min": 0, "max": 120,
                    "tooltip": "Frames to discard before grabbing. ARKit tracking is still "
                               "converging when a stream opens, and an early pose can correct "
                               "itself afterwards — costing you a wrong solve that looks right."}),
                "timeout_s": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 120.0, "step": 1.0,
                    "tooltip": "How long to wait for frames before giving up."}),
                "depth_resolution": (["colour_frame", "native"], {"default": "colour_frame",
                    "tooltip": "colour_frame: nearest-upsample the 256x192 depth to the plate "
                               "size so it lines up with the image. native: leave it at sensor "
                               "resolution."}),
                "min_confidence": (["any", "medium", "high"], {"default": "medium",
                    "tooltip": "ARKit per-pixel confidence floor. Rejected pixels become NaN "
                               "(a hole the relief mesh tears around)."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # A live source must never serve ComfyUI's cache: the phone has moved
        # since the last run, so an identical widget signature does NOT mean an
        # identical result. NaN never compares equal, which forces re-execution.
        return float("nan")

    def grab(self, device_index=0, settle_frames=5, timeout_s=10.0,
             depth_resolution="colour_frame", min_confidence="medium"):
        from atlas_camera.importers.record3d import Record3DStreamSource

        warnings: list[str] = []
        with Record3DStreamSource.connect(int(device_index)) as src:
            src.wait_for_frame(timeout=float(timeout_s),
                               settle_frames=int(settle_frames))
            frame = src.frame()
            solve = src.solve(frame)
            device_hint = src.device_hint
            frames_seen = src._frames_seen

        rgb_w = frame.intrinsics.image_width
        rgb_h = frame.intrinsics.image_height

        image, depth_result, conf_mask, report_lines = _record3d_frame_outputs(
            frame, solve,
            rgb_size=(rgb_w, rgb_h),
            depth_resolution=depth_resolution,
            min_confidence=min_confidence,
            device_hint=device_hint,
            warnings=warnings,
            header=(f"AtlasStreamRecord3D: LIVE frame after {settle_frames} settle "
                    f"frame(s) — {device_hint}"),
            source_label="Stream",
        )
        report_lines.insert(1, f"  {frames_seen} frame(s) seen on this connection")
        return (image, solve, depth_result, conf_mask, "\n".join(report_lines))


class AtlasLoadSolveJSON:
    """Load a previously saved AtlasSolve from a JSON file."""
    RETURN_TYPES = ("ATLAS_SOLVE",)
    FUNCTION = "load"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "json_path": ("STRING", {"default": "atlas_solve.json"}),
            }
        }

    def load(self, json_path):
        return (load_solve_json(json_path),)


class AtlasDecomposeSolve:
    """Break an ATLAS_SOLVE into its typed component outputs."""
    RETURN_TYPES = ("ATLAS_CAMERA", "FLOAT", "STRING", "INT", "INT", "STRING", "FLOAT")
    RETURN_NAMES = ("camera", "confidence", "source_method", "image_width", "image_height", "solve_json", "horizon_angle_deg")
    FUNCTION = "decompose"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"solve": ("ATLAS_SOLVE",)}}

    def decompose(self, solve):
        horizon_deg = float(
            (solve.debug_metadata or {})
            .get("camera_estimation", {})
            .get("horizon_angle", 0.0)
        )
        return (
            solve.camera,
            float(solve.confidence),
            str(solve.source_method),
            int(solve.camera.intrinsics.image_width),
            int(solve.camera.intrinsics.image_height),
            solve.to_json(),
            horizon_deg,
        )


class AtlasDecomposeCamera:
    """Extract intrinsic and extrinsic floats from an ATLAS_CAMERA for downstream routing."""
    RETURN_TYPES = ("FLOAT", "FLOAT", "FLOAT", "FLOAT",
                    "FLOAT", "FLOAT", "FLOAT",
                    "FLOAT", "FLOAT")
    RETURN_NAMES = ("fx", "fy", "cx", "cy",
                    "cam_x", "cam_y", "cam_z",
                    "focal_mm", "fov_h_deg")
    FUNCTION = "decompose"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"camera": ("ATLAS_CAMERA",)}}

    def decompose(self, camera):
        intr = camera.intrinsics
        extr = camera.extrinsics
        fx = intr.fx_px or 0.0
        fy = intr.fy_px or fx
        spec = CameraSpec.from_intrinsics(intr)
        cx, cy = spec.cx, spec.cy
        pos = extr.camera_position
        focal_mm = intr.focal_length_mm or 0.0
        fov_h = 0.0
        if fx > 0 and intr.image_width > 0:
            fov_h = math.degrees(2 * math.atan(intr.image_width / (2.0 * fx)))
        return (
            float(fx), float(fy), float(cx), float(cy),
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(focal_mm), float(fov_h),
        )


class AtlasSplitEquirect:
    """🌐 Split a 360° equirectangular panorama into perspective Atlas views.

    Atlas is pinhole end to end — `AtlasIntrinsics` is fx/fy/cx/cy and every
    solver, relief mesh and projection path assumes it — so an equirect is NOT
    modelled as an equirect camera. It is cut into N perspective crops, each of
    which is already a valid Atlas camera, and fed to the existing multi-camera
    machinery.

    WHY: a single perspective plate has no data for what the camera never saw,
    which is the whole reason AtlasOcclusionGraph / AtlasMoveBudget /
    AtlasPathGuidedHoleRepair exist. A 360° capture supplies that coverage as
    REAL measured geometry instead of inventing it.

    Wire `view` -> AtlasAddPatchView.patch_image and `exact_view` ->
    its `exact_view_override`. Unlike an AI novel view, these angles are
    EXACTLY KNOWN rather than estimated, which is why they go in through the
    exact path rather than the named-view combos.

    WIRE `focal_mm` -> AtlasLearnedSolveFromImage.focal_length_mm. The crop's
    intrinsics are not estimated, they are CONSTRUCTED — we chose the FOV, so
    the focal is exact. Letting the solver guess it instead throws that away,
    and measurably: on an 8K parish-road panorama, four views recovered their
    FOV to within 1.6, 10.2, 9.1 and 3.8 degrees when guessed, and to 0.000
    degrees on all four when told. One of them also fell back to
    scale_source=assumed_default while guessing and reached depth_ground_plane
    once the focal was known — a wrong focal poisons the ground-plane fit that
    metric scale depends on.

USE MoGe FOR THE DEPTH, NOT V2-Outdoor. The usual exterior doctrine does
    not hold for panorama crops: a 90deg square crop is framing V2-Metric-Outdoor
    was not trained on, and it mis-scales badly. Measured on two 8K panoramas,
    four views each, both backends internally consistent (stdev 0.04-0.4) so
    this is systematic rather than noise:

        parish road      V2-Outdoor 5.57 m   MoGe-2 1.22 m   (4.56x)
        urban street 02  V2-Outdoor 6.00 m   MoGe-2 1.40 m   (4.30x)

    MoGe's numbers are plausible tripod heights for street panoramas; V2's are
    not. The FOV is exact either way — this is purely a metric-scale failure.

    KEEP pitch_deg AT 0. Tilting the ring down does not "see more ground and fit
    better"; it removes the horizon and the ground fit stops working entirely —
    at -20/-40/-60 every view fell back to scale_source=assumed_default (height
    pinned at the 1.6 default, stdev exactly 0.0000, 0/6 measured).

        EVERY VIEW SHARES ONE CAMERA HEIGHT — they share an optical centre by
    construction, so any disagreement between them is estimation noise, not
    geometry. Solving each crop independently does NOT know that: on the parish
    -road panorama four views measured 5.31 / 6.22 / 5.69 / 5.46 m, a 0.9 m
    spread across cameras that physically cannot differ. So solve ONE view to
    get the height, then feed the rest `height_mode="assume"` with that value
    (or the median of a few) rather than letting each re-estimate. Both inputs
    already exist on AtlasLearnedSolveFromImage; no extra node is needed.

    Two advantages over ComfyUI core's `MoGePanoramaInference`, which merges 12
    views into one equirect depth map: that merge disables per-view metric scale
    and does not stitch MoGe-2 normals. Here each crop stays a separate
    perspective solve, so metric scale survives per view and AtlasMogeNormals
    still works — at the cost of running depth N times instead of once.
    """
    RETURN_TYPES = ("IMAGE", "STRING", "FLOAT", "IMAGE", "STRING")
    RETURN_NAMES = ("view", "exact_view", "focal_mm", "all_views", "report")
    FUNCTION = "split"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "equirect": ("IMAGE", {"tooltip": "Equirectangular 360x180 panorama, "
                             "normally 2:1 (e.g. 4096x2048). One image per run."}),
            },
            "optional": {
                "n_views": ("INT", {"default": 12, "min": 1, "max": 64,
                    "tooltip": "Crops around the ring. 12 at 90deg FOV is ComfyUI core's "
                               "default and gives generous overlap — overlap is what lets "
                               "neighbouring depths agree where they meet."}),
                "fov_deg": ("FLOAT", {"default": 90.0, "min": 20.0, "max": 150.0, "step": 1.0,
                    "tooltip": "Horizontal/vertical FOV of each square crop. Wider = fewer "
                               "views to cover the circle, but more lens distortion for the "
                               "solver to fit."}),
                "size": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 64,
                    "tooltip": "Crop side length in pixels."}),
                "view_index": ("INT", {"default": 0, "min": 0, "max": 63,
                    "tooltip": "Which view leaves the `view`/`exact_view` outputs. "
                               "Clamped to n_views-1. `all_views` always carries the batch."}),
                "pitch_deg": ("FLOAT", {"default": 0.0, "min": -80.0, "max": 80.0, "step": 1.0,
                    "tooltip": "Tilt of the whole ring. 0 keeps the horizon level, which is "
                               "what the ground-plane scale fit wants."}),
                "yaw_offset_deg": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0,
                    "step": 1.0,
                    "tooltip": "Rotate the ring — use it to move a seam off your subject."}),
            },
        }

    def split(self, equirect, n_views=12, fov_deg=90.0, size=1024, view_index=0,
              pitch_deg=0.0, yaw_offset_deg=0.0):
        from atlas_camera.core.equirect import split_equirect

        np = _require_numpy()
        torch = _require_torch()

        arr = equirect[0].detach().cpu().numpy() if hasattr(equirect, "detach") \
            else np.asarray(equirect)[0]
        src_h, src_w = arr.shape[0], arr.shape[1]

        crops, angles, intr = split_equirect(
            arr, n_views=int(n_views), fov_deg=float(fov_deg), size=int(size),
            pitch_deg=float(pitch_deg), yaw_offset_deg=float(yaw_offset_deg))

        batch = torch.from_numpy(np.stack(crops).astype(np.float32))
        idx = max(0, min(int(view_index), len(crops) - 1))
        yaw, pitch = angles[idx]
        # The camera does not translate for a panorama — every view shares one
        # optical centre — so distance_scale is exactly 1.0, not an estimate.
        exact = (f"azimuth_deg={yaw:.4f} elevation_deg={pitch:.4f} "
                 f"distance_scale=1.0000")
        # The crop's focal is CONSTRUCTED, not estimated: fx came from the FOV we
        # asked for. Convert to mm on the 36mm full-frame reference the solve
        # nodes use, so it can be wired straight into focal_length_mm.
        focal_mm = float(intr[0]) * 36.0 / float(size)

        aspect = src_w / float(src_h) if src_h else 0.0
        lines = [
            f"split {src_w}x{src_h} equirect into {len(crops)} view(s) at "
            f"{fov_deg:.0f}deg FOV, {size}x{size} each",
            f"emitting view {idx}/{len(crops) - 1}: {exact}",
            f"intrinsics fx={intr[0]:.2f} cx={intr[2]:.2f} (shared by every view)",
            f"focal {focal_mm:.4f} mm @ 36mm sensor — EXACT, not estimated; wire it "
            f"into the solve's focal_length_mm",
            f"ring coverage {len(crops) * fov_deg:.0f}deg over 360deg "
            f"({len(crops) * fov_deg / 360.0:.1f}x overlap)",
        ]
        if abs(aspect - 2.0) > 0.05:
            # Not fatal — a partial panorama still samples correctly, it simply
            # has no data outside its coverage — but say so, because a non-2:1
            # input is usually a cropped pano the artist thinks is full.
            lines.append(f"WARNING: aspect {aspect:.2f}:1, expected 2:1 for a full "
                         "360x180 panorama — views outside the covered band will "
                         "sample clamped edge rows")
        return (batch[idx:idx + 1], exact, focal_mm, batch, "\n".join(lines))


class AtlasEquirectMultiView:
    """🌐 Panorama in, MULTI-CAMERA solve out — the whole ring in one node.

    `AtlasSplitEquirect` emits one crop at a time; turning the rest into geometry
    meant chaining an `AtlasAddPatchView` per view. That is wrong twice over, and
    the first reason is why this node exists:

    **`AtlasAddPatchView` MOVES the camera.** It builds patch cameras with
    `camera_math.orbit_camera`, which rotates the camera's offset from a ground
    pivot and re-aims — displacing the eye by roughly ``2*r*sin(delta/2)``,
    metres at a typical pivot distance. Panorama views share ONE optical centre
    and differ only in direction, so orbiting them registers their geometry in
    the wrong place. Here every view is the SAME eye with a different rotation
    (`core.equirect.view_camera_at`), and `distance_scale` is exactly 1.0 — not
    an estimate, a fact about panoramas.

    Second reason: chaining eleven patch nodes killed the ComfyUI server, since
    each link deep-copies a whole solve and holds its own depth map. This
    processes views sequentially and releases each depth before the next.

    ONE SHARED SCALE, ONE SHARED HEIGHT. Because every view shares an eye and the
    focal is exact, the ground scale is computed ONCE from the primary and reused
    for all of them — no per-view ground fits, no overlap registration. The
    height is the MEDIAN of `height_samples` independently solved views (median,
    not mean: on a real panorama one view read 6.37 m against a 5.91-6.08
    cluster and dragged the average). The report prints every sample and names
    the furthest out, so a bad view is visible rather than averaged away.

    `n_views` DEFAULTS TO 4, not the full 12, because that is where the
    measurement points: 2->4 closes the ring for movement (z dolly 0.233 ->
    0.983 m) and then plateaus, so views 5-12 buy projection coverage (torn
    11.7% -> 5.5%) rather than camera freedom. Cheap default, informed upgrade.

    Use MoGe: V2-Metric-Outdoor mis-scales 90deg panorama crops ~4.4x. Keep
    `pitch_deg` at 0 — tilting removes the horizon and the ground fit stops
    working entirely.
    """
    RETURN_TYPES = ("ATLAS_SOLVE", "IMAGE", "STRING")
    RETURN_NAMES = ("solve", "all_views", "report")
    FUNCTION = "build"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "equirect": ("IMAGE", {"tooltip": "Equirectangular 360x180 panorama, normally 2:1."}),
            },
            "optional": {
                "n_views": ("INT", {"default": 4, "min": 2, "max": 32,
                    "tooltip": "Cameras around the ring; each costs one depth pass. 4 is the measured sweet spot — going 2->4 closes the +-90deg gap that makes a sideways dolly disocclude (safe z dolly jumps 4.2x, 0.233 -> 0.983 m) and the budget then PLATEAUS. Beyond 4 you are buying projection coverage, not camera freedom: torn frame keeps falling (11.7% at 4, 7.4% at 8, 5.5% at 12) while the move budget drifts slightly DOWN. Raise it when the projection quality matters more than the runtime."}),
                "fov_deg": ("FLOAT", {"default": 90.0, "min": 20.0, "max": 150.0, "step": 1.0}),
                "size": ("INT", {"default": 1024, "min": 128, "max": 4096, "step": 64}),
                "depth_model": (["Ruicheng/moge-2-vitl-normal",
                                 "Ruicheng/moge-2-vitb-normal",
                                 "Ruicheng/moge-2-vits-normal"],
                    {"default": "Ruicheng/moge-2-vitl-normal",
                     "tooltip": "MoGe. V2-Metric-Outdoor mis-scales panorama crops ~4.4x "
                                "(measured on two 8K plates), so it is deliberately not "
                                "offered here."}),
                "height_samples": ("INT", {"default": 4, "min": 1, "max": 32,
                    "tooltip": "Views solved independently to establish the ONE shared camera "
                               "height, taken as their MEDIAN. They share an optical centre, so "
                               "any spread between them is estimation noise, not geometry."}),
                "pitch_deg": ("FLOAT", {"default": 0.0, "min": -80.0, "max": 80.0, "step": 1.0,
                    "tooltip": "Ring tilt. KEEP AT 0 — tilting removes the horizon and the "
                               "ground-plane fit stops working (measured: 0/6 views reached a "
                               "measured scale at -20/-40/-60)."}),
                "yaw_offset_deg": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0,
                    "tooltip": "Rotate the whole ring — moves a seam off your subject."}),
                "relief_grid": ("INT", {"default": 256, "min": 32, "max": 1024, "step": 32}),
                "device": (["auto", "cuda", "mps", "cpu"], {"default": "auto"}),
                "max_side": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 64,
                    "tooltip": "Cap the longer edge before depth inference (0 = off). With N "
                               "views the cost multiplies, so this matters more here than on a "
                               "single plate."}),
            },
        }

    def build(self, equirect, n_views=4, fov_deg=90.0, size=1024,
              depth_model="Ruicheng/moge-2-vitl-normal", height_samples=4,
              pitch_deg=0.0, yaw_offset_deg=0.0, relief_grid=256, device="auto",
              max_side=0):
        import statistics
        from atlas_camera.core.equirect import (
            equirect_to_perspective, intrinsics_for_view, perspective_view_angles,
            view_camera_at)
        from atlas_camera.core.intrinsics import build_intrinsics
        from atlas_camera.core.proxy_geometry import relief_mesh_primitive
        from atlas_camera.core.relief_mesh import build_relief_mesh, estimate_ground_scale
        from atlas_camera.core.schema import LatentCamera, ProjectionSource
        from atlas_camera.core.solver import solve_still_image_learned
        from atlas_camera.inference.depth_estimator import estimate_depth
        from atlas_camera.comfy.node_helpers import _replace_proxy_role_geometry

        np = _require_numpy()
        torch = _require_torch()

        pano = (equirect[0].detach().cpu().numpy() if hasattr(equirect, "detach")
                else np.asarray(equirect)[0])
        n = int(n_views)
        angles = perspective_view_angles(n, pitch_deg=float(pitch_deg),
                                         yaw_offset_deg=float(yaw_offset_deg))
        fx, fy, cx, cy = intrinsics_for_view(int(size), float(fov_deg))
        focal_mm = fx * 36.0 / float(size)
        dev = None if device == "auto" else device

        def crop_of(i):
            yaw, pitch = angles[i]
            c, _ = equirect_to_perspective(pano, yaw_deg=yaw, pitch_deg=pitch,
                                           fov_deg=float(fov_deg), size=int(size))
            return np.asarray(c, dtype=np.float32)

        def as_tmp(arr):
            return _save_image_tensor_to_tmp(torch.from_numpy(arr[None]))

        # --- 1. ONE shared height, from independently solved samples ----------
        # Median, not mean: on a real panorama one view read 6.37 m against a
        # 5.91-6.08 cluster and would have dragged an average.
        step = max(1, n // max(1, int(height_samples)))
        sample_idx = list(range(0, n, step))[:max(1, int(height_samples))]
        samples = []
        for i in sample_idx:
            tmp = as_tmp(crop_of(i))
            try:
                s = solve_still_image_learned(
                    tmp, camera_height="auto", depth_model=depth_model,
                    focal_length_mm_hint=focal_mm, sensor_width_mm=36.0)
                samples.append((i, float(s.camera.extrinsics.camera_position[1])))
            finally:
                os.unlink(tmp)
        heights = [h for _, h in samples]
        shared_h = float(statistics.median(heights)) if heights else 1.6
        spread = (max(heights) - min(heights)) if len(heights) > 1 else 0.0
        worst = (max(samples, key=lambda kv: abs(kv[1] - shared_h))[0]
                 if samples else -1)

        # --- 2. Primary solve, height PINNED to the consolidated value --------
        tmp = as_tmp(crop_of(0))
        try:
            solve = solve_still_image_learned(
                tmp, camera_height=shared_h, depth_model=depth_model,
                focal_length_mm_hint=focal_mm, sensor_width_mm=36.0)
        finally:
            os.unlink(tmp)
        eye = tuple(float(v) for v in solve.camera.extrinsics.camera_position)
        intr = build_intrinsics(image_width=int(size), image_height=int(size),
                                focal_length_mm=focal_mm, sensor_width_mm=36.0)

        # --- 3. ONE shared ground scale, taken from the primary ---------------
        # Every view shares this eye and this focal, so a per-view ground fit
        # would only re-derive the same number with more noise. Computing it once
        # gives one consistent metric world by construction.
        tmp = as_tmp(crop_of(0))
        try:
            first_depth = estimate_depth(tmp, model_id=depth_model, device=dev,
                                         focal_px=fx, max_side=int(max_side))
        finally:
            os.unlink(tmp)
        prim_extr = view_camera_at(eye, *angles[0])
        scale, _ = estimate_ground_scale(
            np.asarray(first_depth.depth, dtype=np.float64),
            view_matrix=prim_extr.camera_view_matrix, fx=fx, fy=fy, cx=cx, cy=cy,
            horizon_y=None)
        del first_depth

        # --- 4. One ProjectionSource per view, processed sequentially ---------
        sources = []
        primary_prims = []
        for i in range(n):
            yaw, pitch = angles[i]
            crop = crop_of(i)
            tmp = as_tmp(crop)
            try:
                d = estimate_depth(tmp, model_id=depth_model, device=dev,
                                   focal_px=fx, max_side=int(max_side))
            finally:
                os.unlink(tmp)
            extr = view_camera_at(eye, yaw, pitch)
            mesh = build_relief_mesh(
                np.asarray(d.depth, dtype=np.float64),
                view_matrix=extr.camera_view_matrix, fx=fx, fy=fy, cx=cx, cy=cy,
                grid_long_edge=int(relief_grid), scale=float(scale))
            if i == 0:
                # The primary's geometry must also land in the SCENE, not only in
                # its ProjectionSource. Downstream consumers distinguish the two:
                # AtlasMoveBudget refuses a solve that "has proxy primitives but
                # no relief mesh", so without this the node returns something
                # that looks complete and cannot actually be measured.
                primary_prims = [relief_mesh_primitive(mesh)]
            name = f"equirect_{int(round(yaw)):03d}"
            sources.append(ProjectionSource(
                camera=LatentCamera(intrinsics=intr, extrinsics=extr, name=name),
                name=name,
                image_b64=_image_tensor_to_preview_b64(torch.from_numpy(crop[None])),
                proxy_geometry=[relief_mesh_primitive(mesh)],
                azimuth_deg=float(yaw), elevation_deg=float(pitch),
                distance_scale=1.0,      # a FACT about panoramas, not an estimate
                priority=0.0 if i == 0 else 1.0,
                metadata={"equirect_view_index": i, "shared_height_m": shared_h,
                          "shared_ground_scale": float(scale)},
            ))
            # Release before the next view. This is the difference between 12
            # views and a dead server: the node chain it replaces held every
            # solve copy and every depth map at once.
            del d, mesh

        out = _replace_proxy_role_geometry(
            solve, primary_prims,
            {"equirect_multiview": {"n_views": n, "shared_height_m": shared_h,
                                    "shared_ground_scale": float(scale),
                                    "height_samples": dict(samples),
                                    "height_spread_m": spread}},
            {"derive_node": "AtlasEquirectMultiView"})
        out.projection_sources.extend(sources)

        lines = [
            f"{n} views @ {fov_deg:.0f}deg from a {pano.shape[1]}x{pano.shape[0]} panorama",
            f"focal {focal_mm:.4f} mm — EXACT, from the requested FOV, never guessed",
            f"ONE eye shared by every view: ({eye[0]:.4f}, {eye[1]:.4f}, {eye[2]:.4f})",
            f"ONE ground scale {scale:.6f} from the primary — no per-view refit",
            "",
            f"height {shared_h:.4f} m = MEDIAN of {len(samples)} sampled view(s)",
            "  " + ", ".join(f"v{i}={h:.4f}" for i, h in samples),
            f"  spread {spread:.4f} m across cameras that SHARE an optical centre — "
            f"that spread is estimation noise, not geometry",
        ]
        if samples and spread > 0.0:
            lines.append(f"  furthest from the median: view {worst} "
                         f"({dict(samples)[worst]:.4f} m)")
        batch = torch.from_numpy(np.stack([crop_of(i) for i in range(n)]))
        return (out, batch, "\n".join(lines))
