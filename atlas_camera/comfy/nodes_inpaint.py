"""Atlas ComfyUI nodes — inpaint group.

Extracted verbatim from nodes.py during modularization; no behavior
change. Registered/exported via atlas_camera.comfy.node_registry.
"""
from __future__ import annotations

import base64
import copy
import io
import json

from atlas_camera.comfy.node_helpers import (
    _BAND_GEOMETRY_CHOICES,
    _apply_band_split,
    _b64_png_to_mask,
    _band_resolution_validity,
    _comfy_registry,
    _extend_edge_colors,
    _flood_mask_to_frame_borders,
    _graph_builder,
    _image_tensor_to_pil,
    _mask_to_b64_png,
    _metric_depth_and_validity,
    _native_sam3_available,
    _parse_band_override,
    _require_numpy,
    _require_pil,
    _require_torch,
    _resolve_band_geometry,
    _resolve_exclude_mask,
    _seg_coverage,
    build_segmentation_cascade,
)
from atlas_camera.comfy.sam3_core_backend import HF_BACKEND as _SAM3_HF_BACKEND




class _RegisteredPlateDepth:
    """A DepthResult-shaped view of a clean plate's depth, scale-registered to
    the primary (see AtlasCleanPlateLayer.plate_depth). Only the fields the
    inpaint-layer path reads: depth, image size, is_metric, model_id, metadata."""

    def __init__(self, depth, plate_result, primary_result):
        import numpy as np
        self.depth = depth
        self.image_height, self.image_width = int(depth.shape[0]), int(depth.shape[1])
        self.is_metric = bool(getattr(primary_result, "is_metric", True))
        self.model_id = f"{getattr(plate_result, 'model_id', 'plate')}+registered"
        self.metadata = dict(getattr(plate_result, "metadata", None) or {})
        self.metadata["registered_to"] = str(getattr(primary_result, "model_id", ""))
        self.near = float(np.nanmin(depth)) if np.isfinite(depth).any() else 0.0
        self.far = float(np.nanmax(depth)) if np.isfinite(depth).any() else 0.0
        self.normal = None
        self.points = None


_NO_FOCAL_LAYER_REPORT = (
    "no usable focal length on the solve, so NO layer was built and the solve "
    "passed through unchanged. hole_mask is all-ONES: every pixel is "
    "uncovered, because nothing was added. Wire a solve that carries fx "
    "(AtlasSolveFromImage / AtlasLearnedSolveFromImage)."
)


def _layer_report(node_name, out, hole_t, ext_t) -> str:
    """What a layer node added, so a SKIP cannot pass for a success.

    The guards above used to return two all-ZERO masks and nothing else, and
    an all-zero hole_mask is what a FLAWLESS layer produces — downstream
    (AtlasPlanarHolePatch, the inpaint router) could not tell the two apart.
    """
    n = len(list(getattr(out, "projection_sources", None) or []))
    try:
        holes = float(hole_t.mean()) * 100.0
        extend = float(ext_t.mean()) * 100.0
    except Exception:  # noqa: BLE001 — a report must never fail a layer
        holes = extend = float("nan")
    return (f"{node_name}: {n} projection source(s) on the solve; "
            f"hole_mask {holes:.1f}% of frame, extend_mask {extend:.1f}%")


class AtlasScopeMask:
    """🎯 Per-band scope exclude builder — `sky ∪ NOT(grow(segment))`, with
    SELF-DISARMING fallbacks so a scope row can stay permanently active.

    Replaces the staged master's hand-built GrowMask → InvertMask →
    MaskComposite scope rows. The v4 design relied on the ARTIST bypassing a
    row when its layer is absent; with `AtlasAssessImage` auto-feeding the
    prompts that became a live trap (found on a real run): an ACTIVE row
    whose prompt is "" (VLM says the layer is absent), or whose prompt the
    segmenter simply can't match ("desert floor and boulder" scored 0.0%
    coverage on SAM3), inverted an EMPTY segment into an exclude-everything
    mask and silently emptied the whole layer to zero mesh.

    Fallback rule: no prompt, no segment wired, or segment coverage below
    `min_coverage_pct` → the output is the plain sky mask (= band-only
    behavior, exactly what a bypassed row used to forward). The `status`
    output says which path fired. `segment_mask` is LAZY: with an empty
    prompt the segmenter branch is never even executed.

    FAILURE MODES COVERED vs NOT: the fallbacks handle empty/no-match
    RESULTS. A SAM3Segment ERROR (model not installed, VRAM OOM) still
    aborts the whole queue — by design, a crashed segmenter is a config
    problem to surface, not to paper over.

    REQUIRED COMPANION when the output feeds percentile band nodes: wire
    the plain SKY mask into those nodes' `band_ref_mask` too. A scoped
    exclude changes each layer's depth POPULATION, so identical near/far
    percentages resolve to different metres per layer — adjacent bands
    drift apart into real metric gaps (debug-report finding, 2026-07-11).
    `band_ref_mask` pins band-edge resolution to one shared population.
    """
    RETURN_TYPES = ("MASK", "STRING")
    RETURN_NAMES = ("exclude_mask", "status")
    FUNCTION = "build"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sky_mask": ("MASK", {"tooltip": "The always-on base exclusion (SAM sky mask). "
                                                 "Every fallback path returns exactly this."}),
            },
            "optional": {
                "prompt": ("STRING", {"default": "",
                    "tooltip": "The scope prompt — wire the same sam_* rail that feeds this "
                               "row's SAM3Segment. Empty = this layer is unscoped/absent: the "
                               "node returns the sky mask alone and (via lazy evaluation) the "
                               "segmenter never runs."}),
                "segment_mask": ("MASK", {"lazy": True,
                    "tooltip": "The SAM3 segment for this band's content. Only evaluated when "
                               "prompt is non-empty."}),
                "grow_px": ("INT", {"default": 16, "min": 0, "max": 256, "step": 1,
                    "tooltip": "Dilate the segment before inverting (keeps silhouettes from "
                               "clipping — the old GrowMask 16 default)."}),
                "min_coverage_pct": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 50.0,
                    "step": 0.1,
                    "tooltip": "If the segment covers less than this % of the frame, treat the "
                               "prompt as a NO-MATCH and fall back to band-only instead of "
                               "excluding the whole layer."}),
                "fallback_mask": ("MASK", {"lazy": True,
                    "tooltip": "Geometry-prior fallback, tried BEFORE band-only when the SAM "
                               "prompt no-matches — wire an AtlasSemanticMask (fixed ADE20K "
                               "vocabulary, can't miss the way free-text prompts can). Lazy: "
                               "only evaluated on an actual no-match."}),
            },
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"},
        }

    @staticmethod
    def _wired(dynprompt, unique_id, name):
        """True when `name` is an actual graph link on this node. A lazy kwarg
        is None BOTH when unevaluated and when unconnected, and asking the
        executor for an unconnected input raises NodeInputError ("no input to
        that node at all") — so wiring must be read from the prompt graph."""
        try:
            return isinstance(dynprompt.get_node(unique_id)["inputs"].get(name), list)
        except Exception:
            return False

    def check_lazy_status(self, sky_mask, prompt="", segment_mask=None,
                          grow_px=16, min_coverage_pct=0.2, fallback_mask=None,
                          dynprompt=None, unique_id=None, **_extra):
        if not (prompt or "").strip():
            return []
        if segment_mask is None:
            if self._wired(dynprompt, unique_id, "segment_mask"):
                return ["segment_mask"]
            return []  # unwired: build() falls back to band-only
        # Segment arrived — pull the fallback only when it will actually be
        # used (coverage no-match). Same computation as build()'s, so the two
        # can never disagree on a borderline segment.
        if (_seg_coverage(segment_mask) < float(min_coverage_pct) / 100.0
                and fallback_mask is None
                and self._wired(dynprompt, unique_id, "fallback_mask")):
            return ["fallback_mask"]
        return []

    def build(self, sky_mask, prompt="", segment_mask=None, grow_px=16,
              min_coverage_pct=0.2, fallback_mask=None, **_extra):
        torch = _require_torch()
        import torch.nn.functional as F

        sky = sky_mask if sky_mask.dim() == 3 else sky_mask.unsqueeze(0)
        prompt = (prompt or "").strip()
        if not prompt:
            return (sky, "band-only (no scope prompt — layer absent or unscoped)")
        if segment_mask is None:
            return (sky, f"band-only (prompt '{prompt}' but no segment wired)")

        def _scope_with(seg_in, label):
            """Try scoping with one segment. Returns (excl, status, cov);
            excl/status are None when the segment's coverage no-matches."""
            seg = seg_in if seg_in.dim() == 3 else seg_in.unsqueeze(0)
            if tuple(seg.shape[1:]) != tuple(sky.shape[1:]):
                seg = F.interpolate(seg.unsqueeze(1).float(), size=tuple(sky.shape[1:]),
                                    mode="nearest").squeeze(1)
            cov = _seg_coverage(seg)
            if cov < float(min_coverage_pct) / 100.0:
                return None, None, cov
            grown = seg
            if grow_px and int(grow_px) > 0:
                k = int(grow_px) * 2 + 1
                grown = F.max_pool2d(seg.unsqueeze(1).float(), k, stride=1,
                                     padding=k // 2).squeeze(1)
            excl = torch.clamp(sky.float() + (1.0 - (grown > 0.5).float()), 0.0, 1.0)
            status = (f"scoped to '{prompt}' via {label} ({cov:.1%} segment, "
                      f"grown {int(grow_px)}px)")
            return excl, status, cov

        excl, status, coverage = _scope_with(segment_mask, "SAM segment")
        if excl is not None:
            return (excl, status)
        if fallback_mask is not None:
            fb_excl, fb_status, _fb_cov = _scope_with(fallback_mask, "semantic FALLBACK")
            if fb_excl is not None:
                return (fb_excl, f"{fb_status} — SAM prompt no-matched at {coverage:.2%}")
        return (sky, f"band-only FALLBACK — segment for '{prompt}' covered "
                     f"{coverage:.2%} of the frame (no-match); scoping skipped "
                     "so the layer keeps its full band")


class AtlasSemanticMask:
    """🧩 Named-class semantic mask via SegFormer/ADE20K.

    A promptless, deterministic alternative to SAM3 text segmentation:
    SegFormer assigns every pixel one of ADE20K's 150 fixed scene classes
    ("sky", "floor", "building", "tree", "person", ...). Two intended roles:
    a native sky-mask source when ComfyUI-RMBG isn't installed, and a
    geometry-prior fallback for `AtlasScopeMask.fallback_mask` when a
    free-text SAM prompt no-matches (a fixed vocabulary can't miss the way
    "desert floor and boulder" did). b0 is tiny (~15MB) and CPU-viable.
    Needs `[neural]` (transformers)."""
    RETURN_TYPES = ("MASK", "STRING")
    RETURN_NAMES = ("mask", "report")
    FUNCTION = "segment"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        from atlas_camera.inference.semantic_segmenter import SEGFORMER_MODELS
        return {
            "required": {
                "image": ("IMAGE",),
                "classes": ("STRING", {"default": "sky",
                    "tooltip": "Comma-separated ADE20K class names (sky, floor, building, "
                               "tree, person, road, water, mountain, ceiling, wall, ...). "
                               "The mask is the UNION of all matched classes."}),
            },
            "optional": {
                "model": (list(SEGFORMER_MODELS), {"default": SEGFORMER_MODELS[0],
                    "tooltip": "b0 = fastest/smallest, b4 = most accurate."}),
                "device": (["auto", "cuda", "mps", "cpu"], {"default": "auto"}),
            },
        }

    def segment(self, image, classes="sky", model=None, device="auto", **_extra):
        from atlas_camera.inference.semantic_segmenter import (
            DEFAULT_SEGFORMER_MODEL, available_labels, semantic_class_mask)
        torch = _require_torch()

        pil = _image_tensor_to_pil(image)
        dev = None if device == "auto" else device
        model_id = model or DEFAULT_SEGFORMER_MODEL
        mask_np, matched, coverage = semantic_class_mask(
            pil, classes, model_id=model_id, device=dev)
        mask = torch.from_numpy(mask_np.astype("float32")).unsqueeze(0)
        if matched:
            report = (f"matched {sorted(set(matched))} -> {coverage:.1%} of frame "
                      f"({model_id.rsplit('/', 1)[-1]})")
        else:
            labels = ", ".join(sorted(available_labels(model_id, dev))[:40])
            report = (f"NO MATCH for '{classes}' — mask is empty. "
                      f"ADE20K classes include: {labels}, ...")
        return (mask, report)


def _is_oom(exc: BaseException) -> bool:
    """Torch/accelerator out-of-memory, by name (no torch import needed)."""
    return (type(exc).__name__ == "OutOfMemoryError"
            or "out of memory" in str(exc).lower())


def _sam3_checkpoint_choices():
    from atlas_camera.comfy.sam3_core_backend import sam3_checkpoint_choices
    return sam3_checkpoint_choices()


class AtlasSAM3Mask:
    """🪄 Native SAM3 concept mask via transformers — no triton/comfyui-rmbg
    dependency.

    The third-party `SAM3Segment` node (comfyui-rmbg) hard-requires triton,
    which does not exist on Mac (MPS) / CPU / AMD — those users could never
    load real SAM3 and always fell back to `AtlasSemanticMask` (SegFormer).
    This node loads SAM3 straight from `transformers>=5.5.4`
    (`Sam3Model`/`Sam3Processor`), so it works everywhere `[sam3]` installs:
    CUDA, CPU, and MPS alike (MPS support is best-effort — the underlying
    sam3_concept_mask() falls back to CPU automatically if an op isn't yet
    supported on MPS).

    `AtlasInput`'s sky/scope cascade now prefers this node over
    `AtlasSemanticMask`, which remains the learned fallback tier when
    `transformers<5.5.4` (or `[sam3]` isn't installed).

    `facebook/sam3` is GATED on Hugging Face (Meta's SAM-License-1.0).
    One-time setup: request access at https://huggingface.co/facebook/sam3,
    then `hf auth login` (or set HF_TOKEN). A gated-repo failure is caught
    and returned as the `report` string rather than raised — it's a one-time
    auth step, not a broken install. See INSTALL.md.
    """
    RETURN_TYPES = ("MASK", "STRING")
    RETURN_NAMES = ("mask", "report")
    FUNCTION = "segment"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "concepts": ("STRING", {"default": "sky",
                    "tooltip": "Comma-separated open-vocabulary concepts (e.g. 'sky', "
                               "'person, vehicle'). The mask is the UNION of all detected "
                               "instances across every concept."}),
            },
            "optional": {
                "confidence_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0,
                    "step": 0.01}),
                "device": (["auto", "cuda", "mps", "cpu"], {"default": "auto"}),
                # APPENDED 2026-07-21 (positional widgets_values rule): the
                # per-instance view. SAM3 has always returned a stack from
                # post_process_instance_segmentation; `merged` just unions it.
                # Exposing `separate` is what lets AtlasInstanceMask /
                # AtlasSegmentedSDXLInpaint stop calling the third-party
                # SAM3Segment, which hard-requires triton and therefore cannot
                # load on Mac/CPU/AMD at all.
                "output_mode": (["merged", "separate"], {"default": "merged",
                    "tooltip": "merged = one union mask (the default, and what every "
                               "sky/scope consumer wants). separate = an (N,H,W) stack, "
                               "one instance per slice, ordered LARGEST FIRST — feed "
                               "AtlasInstanceMask to pick one."}),
                "max_instances": ("INT", {"default": 0, "min": 0, "max": 128,
                    "tooltip": "separate mode only: keep at most N instances (largest "
                               "first). 0 = unlimited. Ignored when merged."}),
                # APPENDED 2026-07-25 (positional rule): joined onto `concepts`
                # with a comma. Exists so two upstream STRING outputs (e.g.
                # AtlasAssessImage's sam_prompt_fg AND sam_prompt_mid) can feed
                # one mask without a string-concat node — found live when a
                # ghost-town plate's VLM put the road in fg and the car (the
                # actual occluder) in mid, and an fg-only mask painted out the
                # road while leaving the car standing.
                "concepts_extra": ("STRING", {"forceInput": True,
                    "tooltip": "Additional comma-separated concepts, unioned with "
                               "`concepts`. Wire a second sam_prompt output here."}),
                # APPENDED 2026-10-02 (positional rule): run SAM3 through
                # ComfyUI's OWN model stack from a checkpoint (Comfy-Org's
                # sam3.1_multiplex_fp16) instead of the gated HF repo. The HF
                # value stays first and default, so saved graphs are unchanged.
                # Values are FIXED: a disk-listed combo failed validation
                # on any machine without the same file. Append-only from here.
                "sam3_checkpoint": (_sam3_checkpoint_choices(), {
                    "default": _SAM3_HF_BACKEND,
                    "tooltip": "hf:facebook/sam3 = transformers + gated Hugging Face repo "
                               "(the original path). core:auto = ComfyUI's core SAM3 "
                               "(SAM3_Detect) on the first *sam3* file in "
                               "models/checkpoints, sorted (e.g. sam3.1_multiplex_fp16): "
                               "no HF login, no [sam3] extra. `device` is ignored on "
                               "that path (ComfyUI manages it)."}),
                # APPENDED 2026-10-03 (positional rule): an exact core checkpoint
                # file. A STRING, not a combo, so it can be linked and a saved
                # graph never fails validation for a file another machine lacks.
                "sam3_checkpoint_override": ("STRING", {"default": "",
                    "tooltip": "Exact core SAM3 checkpoint file in models/checkpoints "
                               "(e.g. sam3.1_multiplex_fp16.safetensors). Non-empty = "
                               "core path with THIS file, whatever sam3_checkpoint says. "
                               "Missing file -> empty mask + report naming it."}),
            },
        }

    # Names ONLY sam3_checkpoint, deliberately no **kwargs: ComfyUI's
    # validate_inputs skips its built-in list/min/max checks for every input
    # VALIDATE_INPUTS names -- and for ALL inputs if it takes **kwargs. Naming
    # just this one lets a legacy saved filename through without unguarding
    # any other widget.
    @classmethod
    def VALIDATE_INPUTS(cls, sam3_checkpoint=None):
        from atlas_camera.comfy.sam3_core_backend import validate_checkpoint_choice
        return validate_checkpoint_choice(sam3_checkpoint)

    # Widget values only (linked inputs arrive as None). Constant on the HF
    # path; on the core path it tracks the resolved file + mtime, so a
    # checkpoint installed after an empty-mask run re-executes on re-queue.
    @classmethod
    def IS_CHANGED(cls, sam3_checkpoint=None, sam3_checkpoint_override="", **_):
        from atlas_camera.comfy.sam3_core_backend import checkpoint_cache_token
        return checkpoint_cache_token(sam3_checkpoint, sam3_checkpoint_override)

    def segment(self, image, concepts="sky", confidence_threshold=0.5, device="auto",
                output_mode="merged", max_instances=0, concepts_extra="",
                sam3_checkpoint=None, sam3_checkpoint_override="", **_extra):
        extra = (concepts_extra or "").strip()
        if extra:
            concepts = f"{concepts}, {extra}" if (concepts or "").strip() else extra
        from atlas_camera.comfy.sam3_core_backend import wants_core
        if wants_core(sam3_checkpoint, sam3_checkpoint_override):
            return self._segment_core(image, concepts, confidence_threshold,
                                      output_mode, max_instances, sam3_checkpoint,
                                      sam3_checkpoint_override)
        from atlas_camera.inference.sam3_segmenter import (
            DEFAULT_SAM3_MODEL, Sam3GatedRepoError, sam3_concept_mask,
            sam3_instance_masks)
        torch = _require_torch()

        pil = _image_tensor_to_pil(image)
        dev = None if device == "auto" else device
        empty = torch.zeros((1, pil.height, pil.width), dtype=torch.float32)

        if str(output_mode) == "separate":
            try:
                instances, matched = sam3_instance_masks(
                    pil, concepts, model_id=DEFAULT_SAM3_MODEL, device=dev,
                    confidence_threshold=confidence_threshold,
                    max_instances=int(max_instances))
            except Sam3GatedRepoError as exc:
                return (empty, str(exc))
            if not instances:
                return (empty, f"NO MATCH for '{concepts}' — no instances "
                               f"({DEFAULT_SAM3_MODEL}).")
            import numpy as np
            stack = torch.from_numpy(
                np.stack(instances).astype("float32"))
            sizes = ", ".join(f"{float(m.mean()):.1%}" for m in instances[:8])
            return (stack, f"matched {sorted(set(matched))} -> {len(instances)} "
                           f"instance(s), largest first [{sizes}] "
                           f"({DEFAULT_SAM3_MODEL})")

        try:
            mask_np, matched, coverage = sam3_concept_mask(
                pil, concepts, model_id=DEFAULT_SAM3_MODEL, device=dev,
                confidence_threshold=confidence_threshold)
        except Sam3GatedRepoError as exc:
            return (empty, str(exc))
        mask = torch.from_numpy(mask_np.astype("float32")).unsqueeze(0)
        if matched:
            report = (f"matched {sorted(set(matched))} -> {coverage:.1%} of frame "
                      f"({DEFAULT_SAM3_MODEL})")
        else:
            report = f"NO MATCH for '{concepts}' — mask is empty ({DEFAULT_SAM3_MODEL})."
        return (mask, report)

    def _segment_core(self, image, concepts, confidence_threshold, output_mode,
                      max_instances, choice, override=""):
        """Same outputs and report shape as the HF path, via core SAM3_Detect.

        Failure contract (mirrors the HF path): a MISSING
        checkpoint is a per-machine install gap -> empty mask + a report
        naming the file (as the HF gated repo is). ANY other failure -- load
        error, OOM, core API drift -- RAISES with the checkpoint named, never
        a silent empty mask that a downstream sky card would build on.
        """
        import numpy as np

        from atlas_camera.comfy.sam3_core_backend import (
            Sam3CheckpointMissing, core_checkpoint_label, core_sam3_instances,
            resolve_core_checkpoint)
        torch = _require_torch()
        h, w = int(image.shape[1]), int(image.shape[2])
        empty = torch.zeros((1, h, w), dtype=torch.float32)
        try:
            ckpt_name = resolve_core_checkpoint(choice, override)
        except Sam3CheckpointMissing as exc:
            return (empty, f"core SAM3 checkpoint MISSING — {exc}. Mask is empty; "
                           f"put the file in models/checkpoints or use hf:facebook/sam3.")
        label = core_checkpoint_label(choice, override, ckpt_name)
        try:
            instances, matched = core_sam3_instances(
                image, concepts, ckpt_name=ckpt_name,
                confidence_threshold=float(confidence_threshold))
        except Exception as exc:
            msg = f"core SAM3 ({ckpt_name}) FAILED — {type(exc).__name__}: {exc}"
            if _is_oom(exc):
                # Keep the OOM's type so ComfyUI's handler still recognises it
                # (and unloads models); name the checkpoint as a note.
                if hasattr(exc, "add_note"):   # py>=3.11
                    exc.add_note(msg)
                raise
            raise RuntimeError(msg) from exc
        ckpt_name = label
        if not instances:
            return (empty, f"NO MATCH for '{concepts}' — mask is empty ({ckpt_name}).")
        if str(output_mode) == "separate":
            if int(max_instances) > 0:
                instances = instances[: int(max_instances)]
            stack = torch.from_numpy(np.stack(instances).astype("float32"))
            sizes = ", ".join(f"{float(m.mean()):.1%}" for m in instances[:8])
            return (stack, f"matched {sorted(set(matched))} -> {len(instances)} "
                           f"instance(s), largest first [{sizes}] ({ckpt_name})")
        union = np.any(np.stack(instances), axis=0)
        mask = torch.from_numpy(union.astype("float32")).unsqueeze(0)
        return (mask, f"matched {sorted(set(matched))} -> {float(union.mean()):.1%} "
                      f"of frame ({ckpt_name})")


def _align_span(lo: int, hi: int, limit: int, mult: int) -> tuple[int, int]:
    """Grow ``[lo, hi)`` so its length is a multiple of ``mult``, inside
    ``[0, limit)``. Growth is symmetric where possible, shifted inward at the
    borders; when the whole axis is shorter than one multiple, fall back to
    the largest multiple of 8 that fits (an even VAE latent grid)."""
    span = hi - lo
    target = ((span + mult - 1) // mult) * mult
    if target > limit:
        target = (limit // mult) * mult
        if target == 0:
            target = (limit // 8) * 8
        if target <= 0:
            return lo, hi                     # degenerate axis: leave it be
    grow = target - span
    if grow < 0:                              # shrink case (fallback target)
        lo = max(0, min(lo, limit - target))
        return lo, lo + target
    lo = lo - grow // 2
    hi = hi + (grow - grow // 2)
    if lo < 0:
        hi -= lo
        lo = 0
    if hi > limit:
        lo -= hi - limit
        hi = limit
        lo = max(0, lo)
    return lo, hi


class AtlasInpaintCrop:
    """✂ Crop a padded box around the inpaint mask BEFORE the inpaint model.

    The quality lever for LaMa-class inpainters, found by reading the
    installed comfyui-inpaint-nodes source: INPAINT_InpaintWithModel squashes
    the ENTIRE image to a 256×256 square for LaMa (512 for MAT), inpaints
    there, and bilinear-upscales back — on a 4K plate that is a 16× linear
    downscale, which IS the documented "LaMa smears fine structure" ceiling.
    Cropping first spends that fixed internal budget on the hole's
    neighborhood instead of the whole frame.

    `context_pad_px` is the quality/context tradeoff slider: tight = more
    effective resolution in the fill, but less surrounding texture for the
    model to sample; wide = more context, softer fill. Orchestration only
    (a tensor crop) — the inpainting itself stays in the external node
    packs, per the repo's GPL scope boundary.

    Pair with `AtlasInpaintStitch` (wire `crop_region` across). Multiple
    disjoint holes are covered by ONE union bounding box — if holes span the
    whole frame the crop degrades gracefully toward the full image, i.e.
    today's behavior, never worse.
    """
    RETURN_TYPES = ("IMAGE", "MASK", "ATLAS_CROP_REGION")
    RETURN_NAMES = ("cropped_image", "cropped_mask", "crop_region")
    FUNCTION = "crop"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK", {"tooltip": "The inpaint mask (e.g. INPAINT_ExpandMask's "
                                             "output). The crop is its bounding box plus "
                                             "context_pad_px on every side."}),
            },
            "optional": {
                "context_pad_px": ("INT", {"default": 128, "min": 16, "max": 2048, "step": 8,
                    "tooltip": "THE quality slider: padding around the mask's bounding box. "
                               "Tight (32-64) = the inpainter's fixed internal resolution is "
                               "spent almost entirely on the hole → maximum detail, but little "
                               "surrounding texture to sample. Wide (256+) = more context, "
                               "softer fill. 128 is a good 4K-plate default."}),
                # Comp Kit 2026-11-28 (appended last so saved graphs keep their values).
                "bbox_mode": (["union", "first", "track", "stabilize"], {"default": "union",
                    "tooltip": "union: one box covering the mask on EVERY frame (video). first: frame 0 "
                               "only (the old behaviour). track: a fixed-size window that FOLLOWS the "
                               "subject frame by frame (whole-pixel moves, smoothed); stitch nodes paste each "
                               "frame back in place. stabilize: follows AND rescales, so the subject keeps one "
                               "size in every crop frame (a far runner is magnified to their near size); "
                               "bilinear resampling both ways. Identical for stills."}),
                "align": (["64", "32", "8"], {"default": "64",
                    "tooltip": "Snap the crop to this multiple: 64 for SD-family, 32 for LTX."}),
                "prefill": (["off", "pushpull"], {"default": "off",
                    "tooltip": "pushpull: fill the masked pixels of the crop smoothly from their "
                               "surroundings, so a generative model sees a neutral hole, not the object."}),
                "track_smooth_frames": ("INT", {"default": 9, "min": 1, "max": 99, "step": 2,
                    "tooltip": "track mode: smooth the window's path over this many frames (no jitter)."}),
                "stabilize_margin_pct": ("FLOAT", {"default": 30.0, "min": 0.0, "max": 500.0, "step": 1.0,
                    "tooltip": "stabilize mode: context round the subject, % of its stabilised size per side."}),
                "stabilize_blur_sigma": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 64.0, "step": 0.5,
                    "tooltip": "stabilize mode: blur the mask before taking its box, so stray pixels are "
                               "ignored. 0 = off."}),
            },
        }

    def crop(self, image, mask, context_pad_px=128, bbox_mode="union", align="64", prefill="off",
             track_smooth_frames=9, stabilize_margin_pct=30.0, stabilize_blur_sigma=6.0):
        torch = _require_torch()
        import torch.nn.functional as F

        h, w = int(image.shape[1]), int(image.shape[2])
        m = mask if mask.dim() == 3 else mask.unsqueeze(0)
        if tuple(m.shape[1:]) != (h, w):
            m = F.interpolate(m.unsqueeze(1).float(), size=(h, w), mode="nearest").squeeze(1)
        step = int(align) if str(align) in ("64", "32", "8") else 64
        if bbox_mode == "stabilize" and bool((m > 0.5).any()):
            # Position + scale stabilised crop (after cinestyle Spatial Stabilize, MIT): the subject keeps one
            # size in every frame. The region carries the per-frame centre + scale for the way back.
            from atlas_camera.plate.comp import stabilize_gather, stabilize_geometry
            n = max(int(image.shape[0]), int(m.shape[0]))
            if m.shape[0] != n:
                m = m[torch.clamp(torch.arange(n, device=m.device), max=m.shape[0] - 1)]
            geo = stabilize_geometry(m, margin_pct=float(stabilize_margin_pct), align=step,
                                     smooth=int(track_smooth_frames), blur_sigma=float(stabilize_blur_sigma))
            crop_img = stabilize_gather(image, geo)
            crop_m = stabilize_gather(m.float(), geo).clamp(0, 1)
            if prefill == "pushpull":
                from atlas_camera.plate.comp import pushpull_fill
                crop_img = pushpull_fill(crop_img, crop_m).to(image.dtype)
            region = {"x0": 0, "y0": 0, "x1": geo["crop_w"], "y1": geo["crop_h"], "width": w, "height": h,
                      "mode": "stabilize", **geo}
            return (crop_img, crop_m, region)
        if bbox_mode == "track" and bool((m > 0.5).any()):
            # Tracking window (after cinestyle Spatial Stabilize, MIT):
            # fixed size, whole-pixel offsets per frame, path smoothed.
            from atlas_camera.plate.comp import gather_crops, track_windows
            n = max(int(image.shape[0]), int(m.shape[0]))
            if m.shape[0] != n:
                m = m[torch.clamp(torch.arange(n, device=m.device), max=m.shape[0] - 1)]
            cw, ch, offs = track_windows(m, pad=max(0, int(context_pad_px)), align=step,
                                         smooth=int(track_smooth_frames))
            crop_img = gather_crops(image, offs, cw, ch)
            crop_m = gather_crops(m, offs, cw, ch)
            if prefill == "pushpull":
                from atlas_camera.plate.comp import pushpull_fill
                crop_img = pushpull_fill(crop_img, crop_m).to(image.dtype)
            x0, y0 = offs[0]
            region = {"x0": x0, "y0": y0, "x1": x0 + cw, "y1": y0 + ch, "width": w, "height": h,
                      "frames": [[int(a), int(b)] for a, b in offs]}
            return (crop_img, crop_m, region)
        # union over every frame (video), or frame 0 only -- the old behaviour,
        # which cropped a moving subject out of its own box after frame 0.
        hot = (m[0] > 0.5) if bbox_mode == "first" else (m > 0.5).any(0)
        ys, xs = torch.nonzero(hot, as_tuple=True)
        if len(ys) == 0:
            # Empty mask: nothing to inpaint — pass through, full-frame region.
            region = {"x0": 0, "y0": 0, "x1": w, "y1": h, "width": w, "height": h}
            return (image, m, region)
        pad = max(0, int(context_pad_px))
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + 1 + pad)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + 1 + pad)
        # Snap the crop to multiples of 64. Two reasons, both found live:
        # SD-family models want it anyway, and an unaligned crop (538x1446 on
        # the overpass plate) reaches the VAE as an odd latent grid whose
        # attention strides trip torch/cu130's cuDNN SDPA —
        # "RuntimeError: query is not correctly aligned (strideM)" — killing
        # the queue inside InpaintModelConditioning's vae.encode. Growth is
        # outward (more context, never less), shifted inward at frame borders;
        # an image smaller than the aligned span falls back to its largest
        # 8-multiple, which keeps the latent grid even.
        y0, y1 = _align_span(y0, y1, h, step)
        x0, x1 = _align_span(x0, x1, w, step)
        region = {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "width": w, "height": h}
        crop_img = image[:, y0:y1, x0:x1, :]
        crop_m = m[:, y0:y1, x0:x1]
        if prefill == "pushpull":
            from atlas_camera.plate.comp import pushpull_fill
            n = crop_img.shape[0]
            cm = crop_m if crop_m.shape[0] == n else crop_m[
                torch.clamp(torch.arange(n, device=crop_m.device), max=crop_m.shape[0] - 1)]
            crop_img = pushpull_fill(crop_img, cm).to(image.dtype)
        return (crop_img, crop_m, region)


class AtlasInpaintStitch:
    """✂ Paste an inpainted crop back into the original frame.

    The other half of `AtlasInpaintCrop` — wire its `crop_region` output
    here. If the inpainted crop comes back at a different size (an upscale
    model on the inpaint node, a generative inpainter snapping to
    multiples-of-8), it is resized to the region first.

    By default the whole rectangle is pasted — exact for LaMa/MAT, whose
    node already returns original pixels outside the mask. For generative
    inpainters that re-render the entire crop, wire the SAME mask into
    `mask` (and optionally feather it) so only masked pixels land back.
    """
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "stitch"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_image": ("IMAGE",),
                "inpainted_crop": ("IMAGE",),
                "crop_region": ("ATLAS_CROP_REGION",),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional: restrict the paste to these pixels "
                                             "(full-frame mask, same one the crop used). Needed "
                                             "only for inpainters that re-render the whole crop; "
                                             "LaMa/MAT return original pixels outside the mask, "
                                             "so the default whole-rect paste is already exact."}),
                "feather_px": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1,
                    "tooltip": "Soften the mask edge by this many pixels when a mask is wired "
                               "(box blur) — hides seams from generative inpainters. 0 = hard."}),
            },
        }

    def stitch(self, original_image, inpainted_crop, crop_region, mask=None, feather_px=0):
        _require_torch()
        import torch.nn.functional as F

        x0, y0, x1, y1 = (int(crop_region[k]) for k in ("x0", "y0", "x1", "y1"))
        rh, rw = y1 - y0, x1 - x0
        crop = inpainted_crop
        if tuple(crop.shape[1:3]) != (rh, rw):
            crop = F.interpolate(crop.permute(0, 3, 1, 2), size=(rh, rw),
                                 mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        if crop_region.get("mode") == "stabilize":
            return (self._stitch_stabilized(original_image, inpainted_crop, crop_region, mask, feather_px),)
        if crop_region.get("frames"):
            # Tracked crop (AtlasInpaintCrop bbox_mode=track): each frame
            # goes back to its own window position.
            return (self._stitch_tracked(original_image, crop, crop_region, mask, feather_px),)
        out = original_image.clone()
        if mask is None:
            out[:, y0:y1, x0:x1, :] = crop.to(out.dtype)
            return (out,)
        m = mask if mask.dim() == 3 else mask.unsqueeze(0)
        h, w = int(original_image.shape[1]), int(original_image.shape[2])
        if tuple(m.shape[1:]) != (h, w):
            m = F.interpolate(m.unsqueeze(1).float(), size=(h, w), mode="nearest").squeeze(1)
        m = m[:, y0:y1, x0:x1].unsqueeze(1).float()
        if feather_px and int(feather_px) > 0:
            k = int(feather_px) * 2 + 1
            m = F.avg_pool2d(F.pad(m, (k // 2,) * 4, mode="replicate"), k, stride=1)
        m = m.squeeze(1).unsqueeze(-1).clamp(0, 1)
        region_orig = out[:, y0:y1, x0:x1, :]
        out[:, y0:y1, x0:x1, :] = region_orig * (1.0 - m) + crop.to(out.dtype) * m
        return (out,)

    @staticmethod
    def _stitch_stabilized(original_image, crop, crop_region, mask, feather_px):
        """bbox_mode=stabilize: inverse-warp each processed crop frame back. ``mask`` may be crop-sized (the crop
        node's cropped_mask) or full-frame; without one the whole crop goes back."""
        import torch
        import torch.nn.functional as F
        from atlas_camera.plate.comp import over, stabilize_gather, stabilize_scatter

        n = len(crop_region["scales"])

        def idx(x):
            return x[torch.clamp(torch.arange(n, device=x.device), max=x.shape[0] - 1)] if x.shape[0] != n else x

        orig = idx(original_image)
        h, w = int(orig.shape[1]), int(orig.shape[2])
        ch, cw = int(crop_region["crop_h"]), int(crop_region["crop_w"])
        crop = idx(crop)[..., :3].float()
        if tuple(crop.shape[1:3]) != (ch, cw):
            crop = F.interpolate(crop.permute(0, 3, 1, 2), size=(ch, cw), mode="bilinear",
                                 align_corners=False).permute(0, 2, 3, 1)
        if mask is None:
            a = torch.ones((n, ch, cw), device=crop.device)
        else:
            m = idx(mask if mask.dim() == 3 else mask.unsqueeze(0)).float()
            if tuple(m.shape[1:]) == (ch, cw):
                a = m
            else:
                if tuple(m.shape[1:]) != (h, w):
                    m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="nearest").squeeze(1)
                a = stabilize_gather(m, crop_region)
        if feather_px and int(feather_px) > 0:
            k = int(feather_px) * 2 + 1
            a = F.avg_pool2d(F.pad(a.unsqueeze(1), (k // 2,) * 4, mode="replicate"), k, stride=1).squeeze(1)
        rgb, al = stabilize_scatter(crop, a.clamp(0, 1), crop_region, h, w)
        base = orig[..., :3].float()
        out = over(rgb.to(base.device), al.to(base.device), base)
        out = torch.where(al.to(base.device).unsqueeze(-1) > 0, out, base)   # plate exact outside
        if orig.shape[-1] > 3:
            out = torch.cat([out, orig[..., 3:].float()], -1)
        return out.to(orig.dtype)

    @staticmethod
    def _stitch_tracked(original_image, crop, crop_region, mask, feather_px):
        import torch
        import torch.nn.functional as F
        from atlas_camera.plate.comp import gather_crops, region_offsets, scatter_crops

        n = max(int(original_image.shape[0]), int(crop.shape[0]))
        orig = original_image
        if orig.shape[0] != n:
            orig = orig[torch.clamp(torch.arange(n, device=orig.device), max=orig.shape[0] - 1)]
        offs = region_offsets(crop_region, n)
        ch, cw = int(crop.shape[1]), int(crop.shape[2])
        if crop.shape[0] != n:
            crop = crop[torch.clamp(torch.arange(n, device=crop.device), max=crop.shape[0] - 1)]
        if mask is None:
            return scatter_crops(orig, crop, offs)
        h, w = int(orig.shape[1]), int(orig.shape[2])
        m = mask if mask.dim() == 3 else mask.unsqueeze(0)
        if tuple(m.shape[1:]) != (h, w):
            m = F.interpolate(m.unsqueeze(1).float(), size=(h, w), mode="nearest").squeeze(1)
        mc = gather_crops(m.float(), offs, cw, ch).unsqueeze(1)
        if feather_px and int(feather_px) > 0:
            k = int(feather_px) * 2 + 1
            mc = F.avg_pool2d(F.pad(mc, (k // 2,) * 4, mode="replicate"), k, stride=1)
        mc = mc.squeeze(1).unsqueeze(-1).clamp(0, 1)
        base = gather_crops(orig, offs, cw, ch)
        return scatter_crops(orig, base * (1.0 - mc) + crop.to(orig.dtype) * mc, offs)


class AtlasSDXLInpaint:
    """Native ComfyUI SDXL inpaint adapter.

    This deliberately expands to ComfyUI's stock checkpoint/conditioning/
    latent inpaint nodes instead of importing a model implementation. It can
    therefore use SDXL checkpoints already installed in ``models/checkpoints``
    and stays compatible with ComfyUI's memory/offload policies. Feed it a
    cropped image and mask (usually from AtlasInpaintCrop), then stitch its
    IMAGE output with AtlasInpaintStitch.
    """
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "expand_sdxl"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "mask": ("MASK",),
            "checkpoint": ("STRING", {"default": "SDXL/sd_xl_base_1.0.safetensors",
                "tooltip": "Checkpoint filename in models/checkpoints. Use an SDXL-compatible "
                           "inpaint/base checkpoint."}),
            "positive_prompt": ("STRING", {"default": "high detail, coherent architecture",
                "multiline": True}),
            "negative_prompt": ("STRING", {"default": "blurry, warped, duplicate, text",
                "multiline": True}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "steps": ("INT", {"default": 30, "min": 1, "max": 100}),
            "cfg": ("FLOAT", {"default": 5.5, "min": 0.0, "max": 30.0, "step": 0.1}),
            "denoise": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01}),
            "grow_mask_by": ("INT", {"default": 8, "min": 0, "max": 64}),
            # APPENDED 2026-07-18 (positional rule): perf clamp. Oversized
            # crops force the sampler + VAE through OOM-retry ladders and
            # tiled encoding (measured live: 782s for 4 crops on a 3690px
            # plate). 0 = off (back-compat).
            "max_side": ("INT", {"default": 0, "min": 0, "max": 4096,
                "tooltip": "Downscale the crop to this long edge before SDXL (1024 = "
                           "SDXL native) and lanczos-upscale the result back. Kills the "
                           "OOM/tiled-VAE slow path on big crops; inpainted content is "
                           "generative, so the quality cost is minor. 0 = off."}),
        }, "optional": {
            # APPENDED 2026-07-19 (positional rule). SDXL's architectural
            # prior strongly prefers eye-level front elevations when a large
            # mask removes most of an oblique facade. Keep this optional so
            # old API/UI workflows that do not serialize it use the Python
            # default and remain executable.
            "preserve_perspective": ("BOOLEAN", {"default": True,
                "tooltip": "Append camera-geometry guidance that tells SDXL to continue "
                           "the source viewpoint, facade angle, foreshortening, and "
                           "converging lines; negatively conditions straight-on and "
                           "orthographic facades. Disable for intentionally novel views."}),
        }}

    def expand_sdxl(self, image, mask, checkpoint, positive_prompt,
                    negative_prompt, seed=0, steps=30, cfg=5.5,
                    denoise=0.85, grow_mask_by=8, max_side=0,
                    preserve_perspective=True):
        registry = _comfy_registry()
        required = ("CheckpointLoaderSimple", "CLIPTextEncode",
                    "InpaintModelConditioning", "KSampler", "VAEDecode")
        missing = [name for name in required if name not in registry]
        if missing:
            raise RuntimeError("Native SDXL inpaint requires ComfyUI nodes missing from "
                               "the registry: " + ", ".join(missing))

        # Perf clamp: python-side downscale (real tensors are available at
        # expansion time), upscale back to the EXACT original size via an
        # in-graph ImageScale so AtlasInpaintStitch pastes 1:1.
        orig_h, orig_w = int(image.shape[1]), int(image.shape[2])
        scaled = False
        if max_side and max(orig_h, orig_w) > int(max_side):
            import torch.nn.functional as F
            factor = float(max_side) / float(max(orig_h, orig_w))
            nh = max(8, int(round(orig_h * factor / 8.0)) * 8)
            nw = max(8, int(round(orig_w * factor / 8.0)) * 8)
            image = F.interpolate(image.movedim(-1, 1), size=(nh, nw),
                                  mode="bilinear", antialias=True).movedim(1, -1)
            m = mask if mask.dim() == 3 else mask.unsqueeze(0)
            mask = F.interpolate(m.unsqueeze(1).float(), size=(nh, nw),
                                 mode="bilinear").squeeze(1)
            scaled = True

        g = _graph_builder()
        ckpt = g.node("CheckpointLoaderSimple", ckpt_name=str(checkpoint))
        positive_text = str(positive_prompt).strip()
        negative_text = str(negative_prompt).strip()
        if preserve_perspective:
            positive_text += (
                ", same subject seen from the exact source camera viewpoint, preserve "
                "the source camera perspective and facade angle, preserve strong "
                "foreshortening, continue vertical and horizontal lines with the same "
                "vanishing directions as the surrounding unmasked image")
            negative_text += (
                ", front elevation, straight-on facade, eye-level view, orthographic "
                "view, centered symmetrical building, flat perspective")
        positive = g.node("CLIPTextEncode", text=positive_text, clip=ckpt.out(1))
        negative = g.node("CLIPTextEncode", text=negative_text, clip=ckpt.out(1))
        conditioning = g.node("InpaintModelConditioning",
                               positive=positive.out(0), negative=negative.out(0),
                               pixels=image, vae=ckpt.out(2), mask=mask,
                               noise_mask=True)
        sampled = g.node("KSampler", model=ckpt.out(0), seed=int(seed),
                         steps=int(steps), cfg=float(cfg), sampler_name="dpmpp_2m",
                         scheduler="karras", positive=conditioning.out(0),
                         negative=conditioning.out(1), latent_image=conditioning.out(2),
                         denoise=float(denoise))
        decoded = g.node("VAEDecode", samples=sampled.out(0), vae=ckpt.out(2))
        out_ref = decoded.out(0)
        size_note = ""
        if scaled:
            up = g.node("ImageScale", image=decoded.out(0), upscale_method="lanczos",
                        width=orig_w, height=orig_h, crop="disabled")
            out_ref = up.out(0)
            size_note = (f", sampled at {int(image.shape[2])}x{int(image.shape[1])} "
                         f"(max_side {int(max_side)}) → {orig_w}x{orig_h}")
        report = (f"SDXL inpaint via InpaintModelConditioning — checkpoint={checkpoint}, "
                  f"steps={int(steps)}, cfg={float(cfg):g}, denoise={float(denoise):g}, "
                  f"perspective={'preserve' if preserve_perspective else 'prompt-only'}"
                  + size_note)
        return {"result": (out_ref, report), "expand": g.finalize()}


class AtlasInstanceMask:
    """Select one SAM3 ``Separate`` instance and optionally scope it."""
    RETURN_TYPES = ("MASK", "STRING")
    RETURN_NAMES = ("mask", "report")
    FUNCTION = "select"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mask": ("MASK",),
            "instance_index": ("INT", {"default": 0, "min": 0, "max": 127}),
        }, "optional": {
            "restrict_mask": ("MASK",),
            "min_coverage": ("FLOAT", {"default": 0.001, "min": 0.0, "max": 1.0, "step": 0.0001}),
        }}

    def select(self, mask, instance_index=0, restrict_mask=None, min_coverage=0.001):
        torch = _require_torch()
        import torch.nn.functional as F
        m = mask if mask.dim() == 3 else mask.unsqueeze(0)
        idx = int(instance_index)
        if idx < 0 or idx >= int(m.shape[0]):
            out = torch.zeros((1, m.shape[1], m.shape[2]), dtype=m.dtype, device=m.device)
            return out, f"instance {idx}: empty (SAM3 returned {int(m.shape[0])} instance(s))"
        out = m[idx:idx + 1].float().clamp(0, 1)
        if restrict_mask is not None:
            r = restrict_mask if restrict_mask.dim() == 3 else restrict_mask.unsqueeze(0)
            if tuple(r.shape[-2:]) != tuple(out.shape[-2:]):
                r = F.interpolate(r.unsqueeze(1).float(), size=out.shape[-2:], mode="nearest").squeeze(1)
            out = out * r[:1].to(out.device)
        coverage = float((out > 0.5).float().mean())
        if coverage < float(min_coverage):
            out.zero_()
            return out, f"instance {idx}: rejected ({coverage:.3%} coverage)"
        return out, f"instance {idx}: {coverage:.3%} coverage"


class AtlasCardMask:
    """One roundtripped card's full-frame alpha as a MASK, plus its depth band.

    Bridges ``AtlasRealPlateToScene`` to the per-object layer nodes: the card's
    ``mask_b64`` (already in primary-frame pixels) becomes the ``object_mask``
    /``layer_matte`` for ``AtlasCleanPlateLayer``, and the card's MEASURED
    ``camera_distance_m`` becomes the layer's ``[near_m, far_m]`` band. Pure
    decode + arithmetic — no plate read, no depth read, nothing recouples to a
    frozen episode side-car.
    """

    RETURN_TYPES = ("MASK", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("mask", "near_m", "far_m", "report")
    FUNCTION = "extract"
    CATEGORY = "Atlas/11 · Evidence Plate"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "solve": ("ATLAS_SOLVE",),
            # STRING, not combo: card names are per-episode dynamic, and the
            # backend rejects STRING->combo links anyway (patch_view_override
            # pattern). An unknown name errors loudly listing the cards.
            "card": ("STRING", {"default": "", "multiline": False,
                "tooltip": "Card to extract: its ProjectionSource name "
                           "(e.g. CARD_CAR) or its concept (e.g. car)."}),
        }, "optional": {
            "band_margin_m": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0,
                "step": 0.1,
                "tooltip": "Half-width of the depth band around the card's "
                           "measured camera distance."}),
            "invert": ("BOOLEAN", {"default": False,
                "tooltip": "Emit 1-alpha (the exclusion form) directly."}),
        }}

    def extract(self, solve, card, band_margin_m=3.0, invert=False):
        from atlas_camera.core.matte_codec import decode_matte_png

        torch = _require_torch()
        wanted = (card or "").strip()
        if not wanted:
            raise ValueError("card must name a roundtripped card source")
        cards = [
            src for src in (getattr(solve, "projection_sources", None) or [])
            if (getattr(src, "metadata", None) or {}).get("evidence_type") == "observed_card"
        ]
        match = next(
            (src for src in cards
             if src.name == wanted or (src.metadata or {}).get("concept") == wanted),
            None)
        if match is None:
            names = ", ".join(
                f"{src.name} ({(src.metadata or {}).get('concept', '?')})"
                for src in cards) or "none"
            raise ValueError(
                f"card {wanted!r} is not a roundtripped card source on this "
                f"solve. Available cards: {names}")
        if not getattr(match, "mask_b64", ""):
            raise ValueError(f"card {match.name} carries no mask_b64 alpha")
        alpha = decode_matte_png(match.mask_b64)  # (H, W) float32 in [0, 1]
        if invert:
            alpha = 1.0 - alpha
        mask = torch.from_numpy(alpha).float().clamp(0, 1).unsqueeze(0)
        distance = float((match.metadata or {}).get("camera_distance_m", 0.0))
        margin = max(0.0, float(band_margin_m))
        near_m = max(0.0, distance - margin)
        far_m = distance + margin
        coverage_px = int((alpha > 0.5).sum())
        report = json.dumps({
            "card": match.name,
            "concept": (match.metadata or {}).get("concept"),
            "camera_distance_m": round(distance, 4),
            "near_m": round(near_m, 4),
            "far_m": round(far_m, 4),
            "inverted": bool(invert),
            "coverage_px": coverage_px,
            "mask_shape": [int(alpha.shape[0]), int(alpha.shape[1])],
        }, sort_keys=True)
        return mask, near_m, far_m, report


class AtlasSegmentedSDXLInpaint:
    """SAM3-separated building masks -> per-instance SDXL crop/stitch stack."""
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "expand_stack"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "restrict_mask": ("MASK",),
            "prompt": ("STRING", {"default": "building facade, photorealistic continuation", "multiline": True}),
            "checkpoint": ("STRING", {"default": "SDXL/sd_xl_base_1.0.safetensors"}),
            "max_instances": ("INT", {"default": 4, "min": 1, "max": 8}),
            "steps": ("INT", {"default": 30, "min": 1, "max": 100}),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 30.0, "step": 0.1}),
            "denoise": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.01}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }, "optional": {
            # APPENDED 2026-07-18: perf default ON — building crops on a big
            # plate blow past SDXL's native scale and hit the OOM/tiled-VAE
            # slow path (782s measured for 4 crops). See AtlasSDXLInpaint.
            "crop_max_side": ("INT", {"default": 1024, "min": 0, "max": 4096,
                "tooltip": "Per-crop long-edge clamp fed to the inner SDXL inpaint "
                           "(1024 = SDXL native; result upscaled back). 0 = off."}),
        }}

    def expand_stack(self, image, restrict_mask, prompt, checkpoint, max_instances=4,
                     steps=30, cfg=4.0, denoise=0.65, seed=0, crop_max_side=1024):
        registry = _comfy_registry()
        # Native SAM3 (transformers, no triton) is PREFERRED — the same
        # cascade AtlasInput's segment() uses. The third-party SAM3Segment
        # stays as the fallback for installs that predate [sam3], but it
        # cannot load on Mac/CPU/AMD at all, which is why this node was
        # arm64-blocked before AtlasSAM3Mask grew output_mode="separate".
        use_native = _native_sam3_available()
        for name in (("AtlasSAM3Mask",) if use_native else ("SAM3Segment",)) + (
                "INPAINT_ExpandMask", "AtlasInpaintCrop",
                "AtlasSDXLInpaint", "AtlasInpaintStitch"):
            if name not in registry:
                raise RuntimeError(f"Segmented SDXL inpaint requires node '{name}'")
        g = _graph_builder()
        instances, path_fired = build_segmentation_cascade(
            g, image, prompt or "building", policy="separate",
            max_instances=int(max_instances), confidence_threshold=0.5
        )
        plate = image
        for i in range(int(max_instances)):
            selected = g.node("AtlasInstanceMask", mask=instances, restrict_mask=restrict_mask,
                              instance_index=i, min_coverage=0.001)
            grown = g.node("INPAINT_ExpandMask", mask=selected.out(0), grow=32,
                           blur=16, blur_type="gaussian")
            crop = g.node("AtlasInpaintCrop", image=plate, mask=grown.out(0), context_pad_px=128)
            fill = g.node("AtlasSDXLInpaint", image=crop.out(0), mask=crop.out(1),
                          checkpoint=checkpoint, positive_prompt=prompt,
                          negative_prompt="fantasy, sci-fi, warped, duplicate, text, seams",
                          seed=int(seed) + i, steps=int(steps), cfg=float(cfg),
                          denoise=float(denoise), grow_mask_by=8,
                          max_side=int(crop_max_side))
            plate = g.node("AtlasInpaintStitch", original_image=plate,
                           inpainted_crop=fill.out(0), crop_region=crop.out(2),
                           mask=grown.out(0), feather_px=24).out(0)
        report = (f"SAM3 Separate building stack via {path_fired} — "
                  f"{int(max_instances)} instance slot(s), SDXL denoise {float(denoise):g}")

        return {"result": (plate, report), "expand": g.finalize()}


class AtlasCleanPlateLayer:
    """Inpainted clean plate + depth band -> append a ProjectionSource.

    Behaves like `AtlasAddPatchView` minus the orbit: the camera is the
    PRIMARY camera UNCHANGED (same intrinsics/extrinsics — no
    `camera_math.orbit_camera` call anywhere here), since a clean-plate layer
    is a same-camera plate, not a novel angle. This is the whole
    simplification vs. patch views — no angle calibration needed.

    Builds this band's own relief mesh from `depth`, clipped to
    `[near, far]` metres (`relief_mesh.build_relief_mesh`'s `band_min_m`/
    `band_max_m`) so out-of-band pixels become holes — each layer's mesh only
    ever contains its own band, so overlapping layers never fight over the
    same texels; from Camera View they reassemble exactly, and on orbit/dolly
    they separate in parallax. `near_m`/`far_m`/`near_pct`/`far_pct` MUST
    match the `AtlasDepthLayerMask` call that produced `plate_image`'s
    inpaint mask — both nodes share `_resolve_depth_band` so passing the same
    values keeps them in lockstep.

    Chain one per layer (front-to-back or back-to-front; `priority` decides
    overlap, higher wins). The frontmost layer typically needs no inpainting
    at all (wire in the original photo) since nothing occludes it.

    Caveat (be honest about the ceiling): inpaint quality is only as good as
    the external inpaint model. LaMa/MAT (`Acly/comfyui-inpaint-nodes`)
    continue texture (walls, ground, foliage, sky) excellently but smear on
    complex disocclusions (e.g. a face fully hidden behind a person) — route
    those layers through a LanPaint/SDXL generative pass instead. Band
    boundaries are also only as good as monocular depth; expose `near_m`/
    `far_m` for manual metric control on troublesome scenes.

    ``hole_mask`` surfaces this layer's own mesh's discarded hole/tear data
    (`ReliefMesh.hole_mask`) - a post-hoc QA signal for whether `plate_image`
    actually covers everywhere this layer will show black under Project.
    Computed from the same `build_relief_mesh` call this node already makes,
    so it's free - but it necessarily runs AFTER inpainting already produced
    `plate_image`, so it can't drive the inpaint step itself. For that, see
    `AtlasDepthLayerMask`'s own optional `compute_hole_mask`.
    """
    # `report` APPENDED 2026-08-17 (the CleanPlateLayer freeze was lifted
    # 2026-08-10 for exactly this: appending preserves the positional
    # contract). The no-focal guard returned two all-ZERO masks and nothing
    # else, and an all-zero hole_mask asserts FULL COVERAGE — the answer a
    # perfect layer gives. Existing slots keep their index.
    RETURN_TYPES = ("ATLAS_SOLVE", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("solve", "hole_mask", "extend_mask", "report")
    FUNCTION = "add_layer"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "solve": ("ATLAS_SOLVE",),
                "depth": ("ATLAS_DEPTH_MAP",),
                "plate_image": ("IMAGE",),
            },
            "optional": {
                "near_m": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10000.0, "step": 0.1,
                    "tooltip": "MUST match the AtlasDepthLayerMask band that produced plate_image."}),
                "far_m": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10000.0, "step": 0.1,
                    "tooltip": "MUST match the AtlasDepthLayerMask band that produced plate_image."}),
                "near_pct": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "display": "slider",
                    "tooltip": "Must resolve to the same band as the AtlasDepthLayerMask that "
                               "produced plate_image (both call the shared _resolve_depth_band "
                               "helper, so identical near_m/far_m/near_pct/far_pct here and there "
                               "always agree). LOWER near_pct = tighter occlusion, not looser — "
                               "see AtlasDepthLayerMask's near_pct tooltip for the worked example."}),
                "far_pct": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "display": "slider",
                    "tooltip": "Must resolve to the same band as the AtlasDepthLayerMask that "
                               "produced plate_image. 0 means no upper bound (+inf)."}),
                "name": ("STRING", {"default": "layer"}),
                "priority": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 1.0,
                    "tooltip": "Blend priority among layers (higher wins). FARTHEST bands take the "
                               "HIGHER priority (far 15 / bg 10 / mid 5 / fg 0): at a watertight "
                               "seam the surfaces are depth-adjacent and this near-tie bias picks "
                               "the winner, so nearest-highest renders a band's edge smear IN "
                               "FRONT of the layer behind it (striped seams). Min is 0; a sky "
                               "dome goes negative via AtlasSkyDomeLayer. "
                               "Ordering is by depth + priority, never "
                               "facing angle (clean-plate sources paint head-on AND grazing, "
                               "unlike multi-angle patches)."}),
                "plate_ref": ("ATLAS_PLATE_REF", {
                    "tooltip": "Optional registered final clean-plate reference. Browser still uses image_b64 preview; exporters use this for EXR/float-safe handoff."}),
                "relief_grid": ("INT", {"default": 384, "min": 16, "max": 4096,
                    "tooltip": "Band-clipped meshes tear at band boundaries ON TOP OF normal "
                               "silhouette tearing, so per-layer meshes want more density than "
                               "the generic 128 default - 384/1.5 is the empirically-calibrated "
                               "band-layer setting (hangar + monument valley)."}),
                "depth_edge_rel": ("FLOAT", {"default": 1.5, "min": 0.05, "max": 5.0, "step": 0.05,
                    "tooltip": "Looser than the generic 0.5: safe WITHIN a band because the band "
                               "clip already bounds the mesh's depth range."}),
                "exclude_mask": ("MASK", {
                    "tooltip": "Optional external exclusion (e.g. a real sky segmentation from "
                               "SAM/RMBG). When connected it REPLACES the internal sky heuristic "
                               "(which otherwise eats tall geometry above the horizon) - should match "
                               "whatever was passed to the AtlasDepthLayerMask call that produced "
                               "plate_image, for hole_mask/band resolution to stay in lockstep."}),
                "fill_occluded": ("BOOLEAN", {"default": False,
                    "tooltip": "Diffusion-fill this band's mesh across the foreground occluder's "
                               "footprint (the band clip otherwise leaves a hole exactly there) so "
                               "the INPAINTED plate content lands on real geometry instead of a "
                               "hole - the disocclusion 'shadow ray' mesh. Synthesized depth is a "
                               "smooth interpolation of the surrounding background, reported in "
                               "metadata as n_filled_cells. Excluded (sky) regions are never "
                               "filled."}),
                "embed_matte": ("BOOLEAN", {"default": False,
                    "tooltip": "Embed a full-resolution per-pixel edge matte on this layer "
                               "(ProjectionSource.mask_b64) - the projection shader then cuts the "
                               "TRUE band silhouette per-pixel instead of the mesh's blocky "
                               "grid-resolution tear edge, and the Nuke layers export writes it "
                               "into the plate's alpha. Auto-computed from this band (in-band "
                               "pixels, plus the filled occluder footprint when fill_occluded is "
                               "on, minus exclude_mask); wire layer_matte to override with a "
                               "hand/SAM matte."}),
                "layer_matte": ("MASK", {
                    "tooltip": "Optional explicit edge matte (overrides the auto-computed band "
                               "matte when embed_matte is on) - e.g. a SAM segmentation of this "
                               "layer's subject for a crisper edge than depth banding gives."}),
                "edge_extend_px": ("INT", {"default": 0, "min": 0, "max": 512, "step": 4,
                    "tooltip": "Deterministic edge-extend for THIS layer, same trick as the sky "
                               "dome's: smear the plate's colors past the matte edge by this many "
                               "pixels (quarter-res neighbor propagation — NOT an inpaint), dilate "
                               "the embedded matte to expose the extension on disocclusion, and "
                               "grow the mesh's boundary skirt to receive it. The invented region "
                               "is reported on the extend_mask output AND exported to Nuke/Maya as "
                               "{layer}_extend_matte.png so it can be processed downstream "
                               "(regrain, blur, replace). Smeared pixels are plausible only for "
                               "narrow slivers — large reveals still want a real inpainted plate. "
                               "Turns on embed_matte implicitly (an extension needs a matte edge)."}),
                "skirt_bevel": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 4.0, "step": 0.25,
                    "tooltip": "Bevel the mesh's boundary skirt AWAY from the camera, as a slope "
                               "in local cell units: 1.0 recedes one cell per extension ring (a "
                               "45° skirt), 0 = today's flat skirt. Physically motivated — an "
                               "occluded surface continues away from the camera behind its "
                               "silhouette, so a receding bevel is the least-wrong geometry at a "
                               "tear edge. Try 1.0–2.0 with edge_extend_px: the smeared colors "
                               "land on the receding skirt and the extend matte marks them for "
                               "regrain."}),
                "frame_outpaint_px": ("INT", {"default": 0, "min": 0, "max": 1024, "step": 8,
                    "tooltip": "Outpaint THIS layer past the FRAME edges by this many pixels — "
                               "the same per-source widened-camera trick the sky dome uses: the "
                               "plate canvas is padded edge-replicated, this source gets its OWN "
                               "camera with shifted cx/cy and grown W/H (the primary solve and "
                               "every other layer are untouched), and the band mesh extends past "
                               "the original frustum to carry it. Closes the frame-edge reveal "
                               "that 🧭 Safe Zone measurements show is the binding constraint on "
                               "wide scenes (ground layers used to end exactly at the photo "
                               "boundary). The ring is INVENTED pixels: it lands in extend_mask / "
                               "{layer}_extend_matte.png for downstream regrain, and turns on "
                               "embed_matte implicitly. 0 = off."}),
                "exclude_choke_cells": ("INT", {"default": 2, "min": 0, "max": 16,
                    "tooltip": "Choke-and-reskirt against the exclude_mask edge: segmentation "
                               "and depth edges never align exactly, leaving a ribbon of cells "
                               "the mask calls rock but whose depth IS sky — they back-project "
                               "high above the real silhouette as a jagged floating band. This "
                               "erodes the layer N grid cells away from the exclusion, then the "
                               "boundary skirt regrows the ring with clean neighbor depth: same "
                               "coverage, geometry hugging the true surface. Raise for sloppier "
                               "segmentation masks; 0 disables."}),
                "band_side": (["manual", "foreground", "background"], {"default": "manual",
                    "tooltip": "With band_split connected: foreground = [0, split), background "
                               "= [split, +inf) — the node's own near/far widgets are ignored. "
                               "manual = use this node's own near/far settings."}),
                "band_split": ("ATLAS_BAND_SPLIT", {
                    "tooltip": "Wire ONE AtlasDepthBandSplit into every band node (with "
                               "band_side set) so the fg/bg boundary lives in exactly one "
                               "widget and the layers can never drift apart."}),
                # APPENDED last (widgets_values is positional — never insert).
                "band_geometry": (list(_BAND_GEOMETRY_CHOICES), {"default": "relief",
                    "tooltip": "How this band's projection surface is built. relief (default) = "
                               "the depth-following mesh, for anything with real 3D shape inside "
                               "the band. card = ONE flat fronto-parallel plane at the band's "
                               "median depth (classic DMP card) — for distant/flat-facing layers "
                               "with negligible internal parallax (far mountains at the horizon, "
                               "a hangar's back wall, a skyline backdrop); never tears, zero "
                               "depth noise. ground = the exact analytic Y=0 ground plane — for "
                               "flat horizontal surfaces the camera stands over (desert floor, "
                               "water, road); zero depth-noise bumps. Both flat modes keep band "
                               "membership from the REAL depth (which pixels belong) and only "
                               "flatten WHERE they sit; matte/edge-extend/outpaint all still "
                               "apply."}),
                "geometry_override": ("STRING", {"default": "",
                    "tooltip": "Optional geometry-type override STRING — wins over band_geometry "
                               "when non-empty ('relief'/'card'/'ground'). Exists because ComfyUI "
                               "rejects STRING→combo links: wire AtlasAssessImage's geom_far/bg/"
                               "mid/fg output here so the VLM's per-layer geometry recommendation "
                               "flows in (same pattern as patch_view_override). Unknown values "
                               "error loudly."}),
                "band_ref_mask": ("MASK", {
                    "tooltip": "Exclusion used ONLY for resolving near/far percentages to "
                               "metres. When exclude_mask carries per-layer scoping (🎯 scope "
                               "rows), each layer's depth population differs and the shared "
                               "band edges DRIFT apart (metric gaps between adjacent bands — "
                               "debug-report finding). Wire the plain SKY mask here on every "
                               "band node so all layers resolve identical edges. Unwired = "
                               "legacy behavior (band edges from exclude_mask's population)."}),
                # APPENDED last (widgets_values is positional — never insert).
                "band_override": ("STRING", {"default": "",
                    "tooltip": "Optional band override STRING ('near_pct=<f> far_pct=<f>') — "
                               "wins over this node's near/far widgets when non-empty. Wire "
                               "AtlasAssessImage's band_far/bg/mid/fg output here so the VLM's "
                               "subject-aware band boundaries flow in (jointly derived, so "
                               "adjacent bands always share edges exactly). MUST be the same "
                               "string the paired AtlasDepthLayerMask received. Loses to a "
                               "connected band_split. Errors loudly on garbage."}),
                # Tearing knobs, mirroring AtlasDeriveReliefMesh (freeze exception:
                # these are core mesh-tearing params, siblings of depth_edge_rel /
                # relief_grid, not a new capability — band mode was the only relief
                # path that couldn't reach them).
                "max_edge_factor": ("FLOAT", {"default": 12.0, "min": 2.0, "max": 200.0, "step": 1.0,
                    "tooltip": "World-space edge tear threshold (SEPARATE from depth_edge_rel). "
                               "Dominant tear cause on deep / narrow-FOV / interior bands: raise "
                               "to 40-80 to stop comb-tearing continuous grazing surfaces. >80 "
                               "rubber-sheets real silhouettes."}),
                "normal_edge_deg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 180.0, "step": 1.0,
                    "tooltip": "0 = off. Tears where surface NORMALS bend past this angle — real "
                               "creases / occlusion silhouettes — while leaving smoothly-receding "
                               "walls intact. Pair with a higher max_edge_factor: raise mef to kill "
                               "spurious combs, then ~40-70 here to keep genuine edges torn."}),
                "quad_coherence": ("BOOLEAN", {"default": True,
                    "tooltip": "Reject both triangles when either half of a grid quad fails; avoids "
                               "surviving diagonal UV wedges at band boundaries."}),
                # The capability freeze on this node kept the 2026-08-10 silhouette
                # work off every band layer — the layers whose staircases artists
                # actually see. Lifted deliberately: the freeze protects the
                # POSITIONAL widget contract, and appending preserves that
                # exactly, so what it was really costing was the feature.
                "sub_quad_boundary": ("BOOLEAN", {"default": False,
                    "tooltip": "Cut a torn cell AT the depth cliff instead of deleting the whole "
                               "cell. A band silhouette can otherwise only turn in whole-cell steps "
                               "AND loses a cell of real surface on both sides of every cliff - "
                               "measured 5.67px mean boundary error at grid 128 on a 1024px plate "
                               "(step 8px), WORSE than the 4px quantization bound. Reads the cliff "
                               "from the full-resolution depth and rebuilds both sides up to it, "
                               "never joining them: 5.67 -> 1.43px, camera coverage 97.8 -> 100%, "
                               "~5% more vertices. Same thresholds, same cells torn."}),
                "silhouette_matte": ("BOOLEAN", {"default": False,
                    "tooltip": "Cut this band's exclusion silhouette per-pixel rather than at grid "
                               "resolution: grows a boundary skirt and ships a full-resolution "
                               "matte the projection shader trims it back with (strip uncovered "
                               "0.083 -> 0.000, zero pixels spilled past the boundary, edge within "
                               "0.25px of truth vs 4px lattice). Skirt and matte are ONE switch - "
                               "an unmatted skirt shows replicated pixels. Handles the "
                               "sky/exclusion edge; depth cliffs need sub_quad_boundary."}),
                "soft_visibility": ("BOOLEAN", {"default": False,
                    "tooltip": "SOFT LAYERING (SLIDE, ICCV 2021) - the viewport answer to sawtooth silhouettes. Instead of TEARING at a depth cliff and leaving a hole to feather, keep the surface continuous (it rubber-bands across the cliff) and fade those fragments with a per-pixel visibility A = exp(-beta*|grad disparity|^2) computed at PLATE resolution. No tear means no boundary to quantize, so there is no staircase at ANY grid - and the lattice stays intact, so planar hole patch and the CUDA repair keep working (unlike sub_quad_boundary, which this supersedes and disables). Measured on a diagonal cliff: fade to 0.039 over a 4px feather while smooth receding ground stays at 0.987. Needs something BEHIND to reveal (BG clean-plate / sky dome / clean_plate input) or the fade shows the backdrop. Export still tears - a DCC has no shader to fade with."}),
                "transition_ribbon": ("BOOLEAN", {"default": False,
                    "tooltip": "KEEP this band's tear and hang a bounded skirt off it, instead of "
                               "soft_visibility's untorn rubber band whose fins run as far as the "
                               "depth jump dictates. Separate topology grown from the open rim, "
                               "stepping outward in IMAGE space so its apparent width is a fixed "
                               "pixel count at any depth (a view-ray extrusion cannot do this - "
                               "every point on a ray projects to the same pixel). UVs freeze at the "
                               "silhouette texel, so it is an edge-extend CLAMP, which is what the "
                               "seam doctrine asks of a layer that has bands behind it. Shares no "
                               "vertex with the band surface. Mutually exclusive with "
                               "soft_visibility."}),
                "ribbon_px": ("FLOAT", {"default": 64.0, "min": 0.0, "max": 400.0, "step": 1.0,
                    "tooltip": "Transition-ribbon width in SCREEN pixels of the plate, measured in "
                               "the recovered camera; achieved width is reported back as "
                               "stats.transition_ribbon.measured_px_p50/p95. Distinct from "
                               "edge_extend_px, which smears TEXTURE outward on this band; this "
                               "adds GEOMETRY carrying the frozen rim texel."}),
                "ribbon_bend": ("FLOAT", {"default": -0.3, "min": -0.5, "max": 0.5, "step": 0.05,
                    "tooltip": "Shape of the depth falloff toward the band behind. NEGATIVE curls "
                               "away fast then levels off (the tight lip); 0 is linear; POSITIVE "
                               "dwells at this band's depth then dives (a flange). Limited to "
                               "+/-0.5, the range in which the ramp stays monotonic."}),
                "ribbon_adaptive": ("BOOLEAN", {"default": False,
                    "tooltip": "Scale ribbon_px by the size of the discontinuity relative to "
                               "depth_edge_rel, clamped 0.5x-2x. DEFAULTS OFF: measured on a real "
                               "exterior it was the only setting that broke width consistency "
                               "(p95 85px for a requested 64) and clamped the most folds."}),
                "ribbon_depth_slope": ("FLOAT", {"default": 2.0, "min": 0.25, "max": 8.0,
                    "step": 0.25,
                    "tooltip": "How far the skirt may recede toward the band behind, as a multiple "
                               "of its own world width. Governs what an ORBIT sees; ribbon_px "
                               "alone bounds only the recovered camera. Low (0.5-1) hugs this "
                               "band's silhouette, high (4-8) reaches further back at the cost of "
                               "long slabs off-axis."}),
                "ribbon_smudge_px": ("FLOAT", {"default": 12.0, "min": 0.0, "max": 200.0,
                    "step": 1.0,
                    "tooltip": "Blur the skirt along this band's silhouette, in plate texels, "
                               "ramped in from the rim. At 0 each column is one frozen texel and "
                               "the skirt reads as flat radial streaks. Applies in the viewport "
                               "and is baked into the exported GLB as vertex colour."}),
                # APPENDED 2026-08-16: geometry from the CLEAN PLATE's own depth,
                # scale-registered to the primary — the occluded terrain behind a
                # foreground object, from a same-camera clean plate, with no
                # second solve (link inputs — no widgets_values slot).
                "plate_depth": ("ATLAS_DEPTH_MAP", {
                    "tooltip": "AtlasDepthMap run on plate_image (MoGe, same solve wired). When "
                               "connected, THIS layer's mesh is built from the clean plate's depth "
                               "instead of `depth`: the terrain behind the foreground object comes "
                               "from the plate that actually sees it. Its scale is registered to "
                               "`depth` by median ratio over the mutually visible pixels (outside "
                               "object_mask); the report carries scale + rel_mad. Same camera, so "
                               "no second solve and nothing to line up."}),
                "object_mask": ("MASK", {
                    "tooltip": "The foreground object (white) in the SOURCE frame — excluded from "
                               "the scale registration (its depth differs between the plates by "
                               "definition). Recommended when the object is large."}),
            },
        }

    def add_layer(self, solve, depth, plate_image, near_m=0.0, far_m=0.0, near_pct=0.0, far_pct=0.5,
                  name="layer", priority=0.0, plate_ref=None, relief_grid=384, depth_edge_rel=1.5,
                  exclude_mask=None, fill_occluded=False, embed_matte=False, layer_matte=None,
                  edge_extend_px=0, skirt_bevel=0.0, frame_outpaint_px=0,
                  exclude_choke_cells=2, band_side="manual", band_split=None,
                  band_geometry="relief", geometry_override="", band_ref_mask=None,
                  band_override="", max_edge_factor=12.0, normal_edge_deg=0.0,
                  quad_coherence=True, sub_quad_boundary=False,
                  silhouette_matte=False, soft_visibility=False,
                  transition_ribbon=False, ribbon_px=64.0, ribbon_bend=-0.3,
                  ribbon_adaptive=False, ribbon_depth_slope=2.0,
                  ribbon_smudge_px=12.0, plate_depth=None, object_mask=None):
        from atlas_camera.core.band_geometry import (
            boundary_overhang_cells,
            flat_band_depth_field,
        )
        from atlas_camera.core.proxy_geometry import relief_mesh_primitive
        from atlas_camera.core.relief_mesh import build_relief_mesh
        from atlas_camera.core.schema import (
            AtlasIntrinsics,
            AtlasPlateRef,
            LatentCamera,
            ProjectionSource,
        )

        torch = _require_torch()
        np = _require_numpy()

        # --- geometry from the CLEAN PLATE's depth, registered to the primary ---
        # `depth` (the source photo's) still anchors the world scale; the plate
        # depth is brought onto it by ONE median ratio over pixels both plates
        # see the same (everything but the object), then used as this layer's
        # depth. Registration reuses core.hidden_geometry.register_layers_to_depth.
        plate_registration = None
        if plate_depth is not None:
            from atlas_camera.core.hidden_geometry import register_layers_to_depth
            from atlas_camera.core.depth_geometry import (
                _depth_map_for_solve as _dm, _solve_camera_params,
            )
            params0 = _solve_camera_params(solve, depth)
            if params0 is not None:
                w0, h0 = int(params0[0]), int(params0[1])
                prim = np.asarray(_dm(depth, w0, h0), dtype=np.float64)
                plat = np.asarray(_dm(plate_depth, w0, h0), dtype=np.float64)
                obj = _resolve_exclude_mask(object_mask, h0, w0)
                vis = np.isfinite(prim) & np.isfinite(plat) & (prim > 1e-4) & (plat > 1e-4)
                if obj is not None:
                    vis &= ~obj
                s_reg, rel_mad, _valid = register_layers_to_depth(
                    np.where(vis, plat, np.nan)[..., None], np.where(vis, prim, np.nan))
                if not np.isfinite(rel_mad):
                    s_reg = 1.0
                plate_reg = (plat * float(s_reg)).astype(np.float32)
                depth = _RegisteredPlateDepth(plate_reg, plate_depth, depth)
                plate_registration = {
                    "plate_depth_scale": round(float(s_reg), 5),
                    "plate_depth_rel_mad": (round(float(rel_mad), 4)
                                            if np.isfinite(rel_mad) else -1.0),
                    "plate_depth_registered_px": int(vis.sum()),
                    "plate_depth_object_masked": obj is not None,
                    "plate_depth_model": str(getattr(plate_depth, "model_id", "")),
                }

        setup = _metric_depth_and_validity(solve, depth, exclude_mask=exclude_mask)
        if setup is None:
            # ONES on hole_mask: nothing was built, so nothing is covered.
            # Zeros would claim a flawless layer (see the RETURN_NAMES note).
            h, w = int(depth.image_height), int(depth.image_width)
            uncovered = torch.ones(1, h, w, dtype=torch.float32)
            blank = torch.zeros(1, h, w, dtype=torch.float32)
            return (solve, uncovered, blank, "SKIPPED — " + _NO_FOCAL_LAYER_REPORT)
        # An extension needs a matte edge to extend past.
        if edge_extend_px and int(edge_extend_px) > 0:
            embed_matte = True
        fx, fy, cx, cy = setup.fx, setup.fy, setup.cx, setup.cy
        extr, depth_map = setup.extr, setup.depth_map
        scale, horizon_y = setup.scale, setup.horizon_y
        override = _parse_band_override(band_override)
        if override is not None:
            near_m = far_m = 0.0
            near_pct, far_pct = override
        near, far = _apply_band_split(band_split, band_side, setup.metric,
                                      _band_resolution_validity(setup, band_ref_mask),
                                      near_m, far_m, near_pct, far_pct)

        # Frame outpaint (the sky dome's proven widened-camera trick, applied
        # per band layer): pad EVERYTHING edge-replicated into one padded
        # pixel space — depth (so the mesh extends past the original frustum),
        # the band arrays, the plate, and this source's OWN intrinsics
        # (cx/cy + P, W/H + 2P; pose and every other layer untouched). Closes
        # the frame-edge reveal 🧭 Safe Zone measures as the binding
        # constraint on wide scenes. The ring is invented → matted + declared.
        pad = max(0, int(frame_outpaint_px))
        if pad:
            embed_matte = True
        fill = (setup.valid & (setup.metric < near)) if fill_occluded else None
        depth_m, metric_m, valid_m = depth_map, setup.metric, setup.valid
        exclude_m, fill_m = setup.exclude_mask, fill
        if exclude_m is not None:
            # Border-flood the segmentation (see _flood_mask_to_frame_borders)
            # and re-derive validity from the healed mask: the faded border
            # rows carry sky depth that otherwise builds a floating ring at
            # the top of frame (found live — 86% of the bg layer's
            # above-skyline vertices projected into the top outpaint ring).
            exclude_m = _flood_mask_to_frame_borders(exclude_m)
            valid_m = valid_m & ~exclude_m
        cx_m, cy_m, horizon_m = cx, cy, horizon_y
        Hp, Wp = setup.height, setup.width
        if pad:
            depth_m = np.pad(depth_map, pad, mode="edge")
            metric_m = np.pad(setup.metric, pad, mode="edge")
            valid_m = np.pad(setup.valid, pad, mode="edge")
            if exclude_m is not None:
                exclude_m = np.pad(exclude_m, pad, mode="edge")
            if fill_m is not None:
                fill_m = np.pad(fill_m, pad, mode="edge")
            cx_m, cy_m = cx + pad, cy + pad
            if horizon_m is not None:
                horizon_m = float(horizon_m) + pad
            Hp, Wp = Hp + 2 * pad, Wp + 2 * pad

        # Per-layer geometry type: the flat modes substitute the depth FIELD
        # fed to build_relief_mesh — band membership still comes from the
        # REAL depth (which pixels belong to this layer); geometry only
        # changes WHERE those pixels sit. Out-of-region pixels become NaN,
        # which is invalid-but-regrowable exactly like band clipping (matte
        # skirts still grow); real exclusions stay the hard skirt forbid.
        geometry = _resolve_band_geometry(band_geometry, geometry_override)
        band_min_for_mesh = near
        band_max_for_mesh = None if far == float("inf") else far
        fill_for_mesh = fill_m
        heuristic = exclude_m is None
        if geometry != "relief":
            depth_m = flat_band_depth_field(
                geometry, depth=depth_m, metric=metric_m, valid=valid_m,
                near=near, far=far, scale=scale, extr=extr,
                fx=fx, fy=fy, cx=cx_m, cy=cy_m, height=Hp, width=Wp,
                fill_mask=fill_m, exclude_mask=exclude_m)
            band_min_for_mesh = None   # region already encodes membership;
            band_max_for_mesh = None   # analytic ground may exceed the band
            fill_for_mesh = None
            heuristic = False          # constant/far flat depth IS "sky" to
            #                            the heuristic — must never run here

        choke = int(exclude_choke_cells) if exclude_m is not None else 0
        overhang_cells = boundary_overhang_cells(
            embed_matte=embed_matte, edge_extend_px=edge_extend_px,
            relief_grid=relief_grid, height=Hp, width=Wp, choke_cells=choke)
        mesh = build_relief_mesh(
            depth_m, view_matrix=extr.camera_view_matrix, fx=fx, fy=fy, cx=cx_m, cy=cy_m,
            grid_long_edge=int(relief_grid), depth_edge_rel=float(depth_edge_rel),
            scale=scale, horizon_y=horizon_m,
            band_min_m=band_min_for_mesh, band_max_m=band_max_for_mesh,
            exclude_mask=exclude_m, fill_mask=fill_for_mesh,
            apply_sky_heuristic=heuristic,
            # Flat modes feed an ANALYTIC field: the far-percentile clamp
            # would float legit on-plane ground off the plane, and smoothing
            # only corrupts a field with no noise to remove.
            far_clip_percentile=(0.0 if geometry != "relief" else 97.0),
            smooth_iterations=(0 if geometry != "relief" else 2),
            max_edge_factor=float(max_edge_factor),
            normal_edge_deg=(float(normal_edge_deg) if float(normal_edge_deg) > 0 else None),
            quad_coherence=bool(quad_coherence),
            overhang_bevel_rel=float(skirt_bevel),
            exclude_choke_cells=choke,
            sub_quad_boundary=bool(sub_quad_boundary),
            silhouette_matte=bool(silhouette_matte),
            soft_visibility=bool(soft_visibility),
            # A matte needs surface to cut back from. This node already computes
            # `overhang_cells` from embed_matte (the `2 if embed_matte else 0`
            # coupling); silhouette_matte is the same bargain, so it takes the
            # same floor rather than shipping an unmatted skirt.
            edge_overhang_cells=(max(overhang_cells, 2) if silhouette_matte
                                 else overhang_cells),
            transition_ribbon=bool(transition_ribbon),
            ribbon_px=float(ribbon_px), ribbon_bend=float(ribbon_bend),
            ribbon_adaptive=bool(ribbon_adaptive),
            ribbon_depth_slope=float(ribbon_depth_slope),
            ribbon_smudge_px=float(ribbon_smudge_px))
        ribbon_info = (mesh.stats or {}).get("transition_ribbon")
        if ribbon_info and "skipped" in ribbon_info:
            print(f"[Atlas] AtlasCleanPlateLayer '{name}': transition_ribbon skipped "
                  f"— {ribbon_info['reason']}")
        relief_prim = relief_mesh_primitive(mesh, name=f"{name}_relief_mesh")
        if getattr(mesh, "silhouette_alpha", None) is not None:
            encoded = _mask_to_b64_png(mesh.silhouette_alpha)
            relief_prim.metadata["silhouette_matte_b64"] = encoded
            relief_prim.metadata["silhouette_matte_mode"] = (
                "soft" if soft_visibility else "cut")
            if not encoded:
                print(f"[Atlas] AtlasCleanPlateLayer '{name}': silhouette matte failed "
                      f"to encode — this band's skirt will render UNMATTED.")
        patch_geom = [relief_prim]

        # This source's OWN camera: same pose, widened intrinsics when
        # outpainted (per-ProjectionSource cameras make this free — exactly
        # the sky dome's pattern).
        src_camera = solve.camera
        if pad:
            src_camera = LatentCamera(
                intrinsics=AtlasIntrinsics(
                    image_width=Wp, image_height=Hp,
                    focal_length_mm=solve.camera.intrinsics.focal_length_mm,
                    sensor_width_mm=solve.camera.intrinsics.sensor_width_mm,
                    fx_px=fx, fy_px=fy, cx_px=cx_m, cy_px=cy_m),
                extrinsics=extr)

        # Per-layer edge extend (same deterministic trick as the sky dome's):
        # computed on the auto/explicit matte below, so the plate encode is
        # deferred until the matte exists.
        extended_plate = None
        extend_region = None

        image_b64 = ""
        try:
            if pad:
                plate_np0 = np.asarray(
                    _image_tensor_to_pil(plate_image).convert("RGB"), dtype=np.float32)
                if plate_np0.shape[:2] != (setup.height, setup.width):
                    PILImage = _require_pil()
                    plate_np0 = np.asarray(
                        PILImage.fromarray(plate_np0.astype("uint8")).resize(
                            (setup.width, setup.height)), dtype=np.float32)
                from atlas_camera.core.mask_ops import smear_outpaint_ring
                # Edge replication alone reads as stripes across a wide ring
                # (measured 5.7% column ripple at 1024 px); smear along the
                # frame edge, widening with distance. Real pixels untouched.
                plate_padded = smear_outpaint_ring(
                    np.pad(plate_np0, ((pad, pad), (pad, pad), (0, 0)), mode="edge"), pad)
                PILImage = _require_pil()
                pil = PILImage.fromarray(plate_padded.clip(0, 255).astype("uint8"), mode="RGB")
            else:
                plate_padded = None
                pil = _image_tensor_to_pil(plate_image)
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=88)
            image_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            plate_padded = None

        # Predicted-normal relight map (MoGe *-normal): align the model-frame
        # per-pixel normals to the recovered WORLD frame and embed them so the
        # viewport lights read the true surface orientation at image resolution.
        # Skipped when the source is frame-outpainted (pad > 0) — the normal map
        # would then be out of uv-registration with the widened plate; the
        # geometry normal + luminance bump still apply there.
        normal_map_b64 = None
        raw_normal = getattr(depth, "normal", None)
        if raw_normal is not None and pad == 0:
            try:
                from atlas_camera.core.normals import (
                    align_predicted_normals_to_world,
                    encode_normal_map_b64,
                )
                rn = np.asarray(raw_normal, dtype=np.float64)
                if rn.ndim == 3 and rn.shape[:2] == setup.depth_map.shape:
                    world_n, n_valid = align_predicted_normals_to_world(
                        rn, setup.depth_map, view_matrix=extr.camera_view_matrix,
                        fx=fx, fy=fy, cx=cx, cy=cy)
                    normal_map_b64 = encode_normal_map_b64(world_n, n_valid)
            except Exception:
                normal_map_b64 = None

        source = ProjectionSource(
            camera=src_camera,  # primary POSE unchanged; intrinsics widened when outpainted
            name=name,
            image_b64=image_b64,
            plate_ref=plate_ref if isinstance(plate_ref, AtlasPlateRef) else AtlasPlateRef.from_dict(plate_ref),
            proxy_geometry=patch_geom,
            priority=float(priority),
            normal_map_b64=normal_map_b64,
            metadata={
                "projection_mode": "clean_plate",
                "source": "inpaint_layer",
                **(plate_registration or {}),
                "geometry_depth": "plate_depth" if plate_registration else "primary_depth",
                "band_geometry": geometry,
                "near_m": None if near <= 0 else float(near),
                "far_m": None if far == float("inf") else float(far),
                "ground_scale": scale,
                "n_vertices": mesh.stats.get("n_vertices"),
                "n_faces": mesh.stats.get("n_faces"),
                "n_filled_cells": mesh.stats.get("n_filled_cells", 0),
                "skirt_bevel": float(skirt_bevel),
                "quad_coherence": bool(quad_coherence),
            },
        )

        # Optional per-pixel edge matte: geometry tears at grid-quad
        # resolution; the matte cuts the true band silhouette in the shader.
        # Everything below works in the (possibly padded) plate pixel space.
        if embed_matte:
            if layer_matte is not None:
                matte = _resolve_exclude_mask(layer_matte, setup.height, setup.width)
                if pad:
                    matte = np.pad(matte, pad, mode="edge")
            else:
                matte = valid_m & (metric_m <= far)
                if not fill_occluded:
                    # Without disocclusion fill the occluder footprint has no
                    # geometry, so the matte matches the band exactly; with it,
                    # the filled footprint must stay INSIDE the matte (the
                    # inpainted plate content lives there).
                    matte = matte & (metric_m >= near)
            # Real (photographed) pixels: the interior only — the outpaint
            # ring is invented even where the matte covers it.
            if pad:
                original_matte = np.zeros_like(matte)
                original_matte[pad:-pad, pad:-pad] = matte[pad:-pad, pad:-pad]
                source.metadata["frame_outpaint_px"] = pad
            else:
                original_matte = matte
            if edge_extend_px and int(edge_extend_px) > 0:
                if plate_padded is not None:
                    plate_np = plate_padded
                else:
                    plate_np = np.asarray(_image_tensor_to_pil(plate_image).convert("RGB"),
                                          dtype=np.float32)
                    if plate_np.shape[:2] != matte.shape:
                        PILImage = _require_pil()
                        plate_np = np.asarray(
                            PILImage.fromarray(plate_np.astype("uint8")).resize(
                                (matte.shape[1], matte.shape[0])), dtype=np.float32)
                extended_plate, matte = _extend_edge_colors(
                    plate_np, matte, int(edge_extend_px))
                source.metadata["edge_extend_px"] = int(edge_extend_px)
                # Re-encode the plate WITH the extension baked in.
                try:
                    PILImage = _require_pil()
                    pil = PILImage.fromarray(
                        extended_plate.clip(0, 255).astype("uint8"), mode="RGB")
                    buf = io.BytesIO()
                    pil.save(buf, format="JPEG", quality=88)
                    source.image_b64 = ("data:image/jpeg;base64,"
                                        + base64.b64encode(buf.getvalue()).decode("ascii"))
                except Exception:
                    pass
            # The excluded region (sky) is a hard boundary for the matte too:
            # dilation/smear exposure must not paint this layer over the sky
            # layer's territory (same rule as the mesh skirt).
            if exclude_m is not None:
                matte = matte & ~exclude_m
            # Invented pixels = smears + the outpaint ring (whatever the final
            # matte exposes beyond real photographed content).
            extend_region = matte & ~original_matte
            if extend_region.any():
                source.extend_mask_b64 = _mask_to_b64_png(extend_region) or None
            else:
                extend_region = None
            source.mask_b64 = _mask_to_b64_png(matte) or None

        # 🩻 Hidden-geometry provenance pass-through: when the wired depth was
        # patched by AtlasPredictHiddenGeometry, its metadata carries the
        # substitution mask + backend — ride them into this ProjectionSource so
        # the viewport's debug overlay can tint the invented surface region.
        # Resized/padded to this source's (possibly frame-outpainted) plate/uv
        # space, matching the embedded matte's conventions.
        dmeta = getattr(depth, "metadata", None) or {}
        if dmeta.get("hidden_mask_b64"):
            hm = _b64_png_to_mask(dmeta["hidden_mask_b64"])
            if hm is not None:
                from atlas_camera.core.solver import _resize_depth
                if hm.shape != (setup.height, setup.width):
                    hm = _resize_depth(
                        hm.astype(np.float32), setup.width, setup.height) > 0.5
                if pad:
                    hm = np.pad(hm, pad, mode="edge")
                enc = _mask_to_b64_png(hm)
                if enc:
                    source.metadata["hidden_mask_b64"] = enc
                    source.metadata["hidden_backend"] = (
                        dmeta.get("hidden_backend") or "lari")

        out = copy.deepcopy(solve)
        out.projection_sources.append(source)
        # hole_mask output stays in the ORIGINAL plate frame (crop the pad) so
        # downstream previews line up with the source photo; extend_mask stays
        # in the padded PLATE frame (it describes the exported plate's pixels)
        # — both matching the sky dome's conventions.
        hole = mesh.hole_mask[pad:-pad, pad:-pad] if pad else mesh.hole_mask
        hole_t = torch.from_numpy(hole.astype(np.float32)).unsqueeze(0)
        if extend_region is not None:
            ext_t = torch.from_numpy(extend_region.astype(np.float32)).unsqueeze(0)
        else:
            ext_t = torch.zeros(1, Hp, Wp, dtype=torch.float32)
        return (out, hole_t, ext_t,
                _layer_report("AtlasCleanPlateLayer", out, hole_t, ext_t))


class AtlasCleanPlateStack:
    """🧽 Up to FOUR artist-painted cleanplates + alphas → layered scene.

    The multi-slot cleanplate injection port: the artist separates the plate
    in Photoshop (e.g. sky / mountains / buildings / dirt road), saves each
    stratum as a full-frame plate plus an alpha matte, and wires each pair
    into a slot. Slot 1 is the FARTHEST stratum, slot 4 the nearest —
    priorities are assigned farthest-highest (15/10/5/0, the seam doctrine),
    and every used slot except the NEAREST gets `edge_extend_px` smear while
    the nearest keeps a clean cut (the DMP seam rule, baked in).

    Pure composition over :class:`AtlasCleanPlateLayer` (its capability
    freeze is respected — this node adds no math): per slot the matte is
    grown by `grow_px`, its inverse becomes the geometry `exclude_mask`
    (mask-membership, the X-ray layer pattern) and the raw matte becomes the
    paint `layer_matte`. Slots missing a plate OR a matte — or with an empty
    matte — are skipped and named in the report, never an error. With no
    complete slot the input solve passes through untouched.

    Tip: save each separation as a PNG with alpha and wire ONE LoadImage per
    slot — IMAGE → plate_N and MASK → matte_N. ComfyUI's LoadImage MASK
    output marks TRANSPARENT pixels, so flip `mattes_are_transparency` ON
    for that wiring (or pre-invert with InvertMask).
    """
    RETURN_TYPES = ("ATLAS_SOLVE", "STRING")
    RETURN_NAMES = ("solve", "report")
    FUNCTION = "stack"
    CATEGORY = "Atlas/advanced"

    _PRIORITIES = (15.0, 10.0, 5.0, 0.0)   # slot 1..4, farthest-highest

    @classmethod
    def INPUT_TYPES(cls):
        opt = {}
        defaults_name = ("far_sky", "background", "midground", "foreground")
        defaults_geo = ("card", "relief", "relief", "relief")
        for i in range(1, 5):
            opt[f"plate_{i}"] = ("IMAGE",)
            opt[f"matte_{i}"] = ("MASK",)
        for i in range(1, 5):
            opt[f"name_{i}"] = ("STRING", {"default": defaults_name[i - 1]})
            opt[f"geometry_{i}"] = (["relief", "card", "ground"],
                                    {"default": defaults_geo[i - 1]})
        opt["grow_px"] = ("INT", {"default": 12, "min": 0, "max": 256,
                                  "tooltip": "matte safety grow before the geometry cut"})
        opt["edge_extend_px"] = ("INT", {"default": 24, "min": 0, "max": 256,
                                         "tooltip": "smear on the BEHIND slots; the nearest used slot always stays a clean cut"})
        opt["relief_grid"] = ("INT", {"default": 384, "min": 16, "max": 4096})
        opt["depth_edge_rel"] = ("FLOAT", {"default": 1.5, "min": 0.05, "max": 8.0, "step": 0.05})
        opt["mattes_are_transparency"] = ("BOOLEAN", {"default": False,
                                          "tooltip": "ON when mattes come straight from LoadImage's MASK output (which marks TRANSPARENT pixels) — inverts them"})
        return {"required": {"solve": ("ATLAS_SOLVE",), "depth": ("ATLAS_DEPTH_MAP",)},
                "optional": opt}
    def stack(self, solve, depth,
              plate_1=None, matte_1=None, plate_2=None, matte_2=None,
              plate_3=None, matte_3=None, plate_4=None, matte_4=None,
              name_1="far_sky", geometry_1="card",
              name_2="background", geometry_2="relief",
              name_3="midground", geometry_3="relief",
              name_4="foreground", geometry_4="relief",
              grow_px=12, edge_extend_px=24, relief_grid=384,
              depth_edge_rel=1.5, mattes_are_transparency=False):
        _require_torch()
        import torch.nn.functional as F

        slots = {
            "plate_1": plate_1, "matte_1": matte_1,
            "plate_2": plate_2, "matte_2": matte_2,
            "plate_3": plate_3, "matte_3": matte_3,
            "plate_4": plate_4, "matte_4": matte_4,
            "name_1": name_1, "geometry_1": geometry_1,
            "name_2": name_2, "geometry_2": geometry_2,
            "name_3": name_3, "geometry_3": geometry_3,
            "name_4": name_4, "geometry_4": geometry_4,
        }

        def grown(matte):
            if grow_px <= 0:
                return matte
            k = 2 * int(grow_px) + 1
            return F.max_pool2d(matte.unsqueeze(1), kernel_size=k, stride=1,
                                padding=int(grow_px)).squeeze(1)

        used = []
        report = []
        for i in range(1, 5):
            plate = slots.get(f"plate_{i}")
            matte = slots.get(f"matte_{i}")
            if plate is None and matte is None:
                continue
            if plate is None or matte is None:
                report.append(f"slot {i}: SKIPPED — needs BOTH plate_{i} and matte_{i}")
                continue
            if mattes_are_transparency:
                matte = 1.0 - matte
            if float(matte.max()) <= 0.0:
                report.append(f"slot {i}: SKIPPED — matte is empty")
                continue
            used.append((i, plate, matte))

        if not used:
            report.append("no complete plate+matte slots — solve passes through untouched")
            return (copy.deepcopy(solve), "\n".join(report))

        nearest_i = used[-1][0]
        cur = solve
        layer_node = AtlasCleanPlateLayer()
        for i, plate, matte in used:
            g = grown(matte)
            exclude = 1.0 - g
            smear = 0 if i == nearest_i else int(edge_extend_px)
            name = slots.get(f"name_{i}") or f"cleanplate_{i}"
            geometry = slots.get(f"geometry_{i}") or "relief"
            cur = layer_node.add_layer(
                cur, depth, plate,
                near_pct=0.0, far_pct=1.0,
                name=name, priority=self._PRIORITIES[i - 1],
                relief_grid=int(relief_grid), depth_edge_rel=float(depth_edge_rel),
                exclude_mask=exclude, fill_occluded=False,
                embed_matte=True, layer_matte=matte,
                edge_extend_px=smear, band_geometry=geometry,
            )[0]
            report.append(f"slot {i}: '{name}' added — geometry={geometry} "
                          f"priority={self._PRIORITIES[i - 1]:g} edge_extend={smear}"
                          + ("  (nearest: clean cut)" if i == nearest_i else ""))
        return (cur, "\n".join(report))


class AtlasPlateLayer:
    """🎞 ANY plate on ANY geometry, as a projection layer — the Nuke move.

    `AtlasCleanPlateLayer` builds its own depth-band mesh; this node takes the
    geometry you already have — Blender-imported occluded surfaces (water,
    hillside), viewport-drawn planes, a merged solve_b, anything PROXY_ROLE —
    selected by `geometry_filter` from THIS solve or from `geometry_from`, and
    appends a `ProjectionSource` that projects `plate_image` onto it from the
    PRIMARY camera (`projection_mode=clean_plate`: no facing discard, no
    primary-depth cull — it is meant to show exactly where the foreground
    occludes). Chain one per plate: unlimited plates, each on the geometry you
    say, priority decides overlaps. `AtlasMergeGeometry` stays geometry-only.

    `move_from_primary` (default on) removes the selected primitives from the
    primary scene so the source photo no longer paints them — otherwise the
    same surface would be painted twice and the primary (implicitly highest
    priority) would win. Never raises on an empty selection: it reports and
    passes the solve through (a silent branch skip is what the gate doctrine
    forbids).
    """
    RETURN_TYPES = ("ATLAS_SOLVE", "STRING")
    RETURN_NAMES = ("solve", "report")
    FUNCTION = "add_layer"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "solve": ("ATLAS_SOLVE",),
                "plate_image": ("IMAGE", {"tooltip": "The plate to project — a clean plate, an "
                                                     "inpaint, a matte painting — in the PRIMARY "
                                                     "camera's frame."}),
            },
            "optional": {
                "geometry_from": ("ATLAS_SOLVE", {
                    "tooltip": "Take the geometry from THIS solve instead of `solve` (e.g. the "
                               "AtlasBlenderMassing / AtlasAgentHandoff / AtlasMergeGeometry "
                               "output). Empty = `solve` itself."}),
                "geometry_filter": ("STRING", {
                    "default": "blender_import, blender_massing, viewport_polygon",
                    "tooltip": "Comma list of primitive SOURCES (blender_import, blender_massing, "
                               "viewport_polygon, depth_relief_mesh, block_massing, ...) and/or "
                               "NAME prefixes (agent_, massing_, drawn_plane_) to put on this "
                               "layer. '*' = every PROXY_ROLE primitive."}),
                "name": ("STRING", {"default": "clean_plate_layer"}),
                "priority": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 1.0,
                    "tooltip": "Higher wins where layers overlap; the primary is implicitly highest."}),
                "move_from_primary": ("BOOLEAN", {"default": True,
                    "tooltip": "Remove the selected primitives from the primary scene so only "
                               "this plate paints them. Off = leave copies in both (the primary "
                               "photo wins where it can see)."}),
                "mask": ("MASK", {"tooltip": "Optional per-pixel matte in the plate's frame "
                                              "(white = paint)."}),
                "plate_ref": ("ATLAS_PLATE_REF", {"tooltip": "Optional plate reference for the "
                                                             "exporters (colour management)."}),
            },
        }

    def add_layer(self, solve, plate_image, geometry_from=None,
                  geometry_filter="blender_import, blender_massing, viewport_polygon",
                  name="clean_plate_layer", priority=5.0, move_from_primary=True,
                  mask=None, plate_ref=None):
        from atlas_camera.core.proxy_geometry import PROXY_ROLE
        from atlas_camera.core.schema import AtlasPlateRef, LatentCamera, ProjectionSource

        out = copy.deepcopy(solve)
        src_solve = geometry_from if geometry_from is not None else out
        tokens = [t.strip() for t in str(geometry_filter or "").split(",") if t.strip()]
        take_all = "*" in tokens

        def _match(prim):
            meta = getattr(prim, "metadata", None) or {}
            if meta.get("role") != PROXY_ROLE:
                return False
            if take_all:
                return True
            src = str(meta.get("source") or "")
            nm = str(getattr(prim, "name", "") or "")
            return any(t == src or nm.startswith(t) for t in tokens)

        pool = list(getattr(getattr(src_solve, "projection_scene", None), "proxy_geometry", None) or [])
        picked = [p for p in pool if _match(p)]
        if not picked:
            return (out, f"AtlasPlateLayer '{name}': no PROXY_ROLE primitive matches "
                         f"geometry_filter={geometry_filter!r} in "
                         f"{'geometry_from' if geometry_from is not None else 'solve'} "
                         f"({len(pool)} candidates) — solve passed through")
        geom = [copy.deepcopy(p) for p in picked]
        for p in geom:
            p.metadata = dict(p.metadata or {})
            p.metadata["plate_layer"] = str(name)
        removed = 0
        if move_from_primary:
            scene = out.projection_scene
            before = len(scene.proxy_geometry)
            # match by (name, source) so a geometry_from copy still removes the
            # primary's own copy of the same primitive
            keys = {(getattr(p, "name", ""), (p.metadata or {}).get("source")) for p in picked}
            scene.proxy_geometry = [p for p in scene.proxy_geometry
                                    if (getattr(p, "name", ""), (p.metadata or {}).get("source")) not in keys]
            removed = before - len(scene.proxy_geometry)

        image_b64 = ""
        try:
            pil = _image_tensor_to_pil(plate_image).convert("RGB")
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=90)
            image_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:  # noqa: BLE001
            image_b64 = ""
        mask_b64 = None
        if mask is not None:
            try:
                h = int(getattr(plate_image, "shape", [0, 0, 0])[1])
                w = int(plate_image.shape[2])
                m = _resolve_exclude_mask(mask, h, w)
                mask_b64 = _mask_to_b64_png(m) or None
            except Exception:  # noqa: BLE001
                mask_b64 = None

        cam = out.camera
        source = ProjectionSource(
            camera=LatentCamera(intrinsics=copy.deepcopy(cam.intrinsics),
                                extrinsics=copy.deepcopy(cam.extrinsics), name=str(name)),
            name=str(name),
            image_b64=image_b64,
            mask_b64=mask_b64,
            plate_ref=(plate_ref if isinstance(plate_ref, AtlasPlateRef)
                       else (AtlasPlateRef.from_dict(plate_ref) if plate_ref else None)),
            proxy_geometry=geom,
            priority=float(priority),
            metadata={
                "projection_mode": "clean_plate",
                "source": "plate_layer",
                "evidence_type": "clean_plate",
                "geometry_filter": str(geometry_filter),
                "geometry_from": "geometry_from" if geometry_from is not None else "solve",
                "n_primitives": len(geom),
                "moved_from_primary": int(removed),
                "n_vertices": int(sum(int((p.metadata or {}).get("n_vertices") or 0) for p in geom)),
            },
        )
        out.projection_sources.append(source)
        return (out, f"AtlasPlateLayer '{name}': {len(geom)} primitive(s) on this plate "
                     f"({', '.join(sorted({str((p.metadata or {}).get('source')) for p in geom}))}); "
                     f"{removed} removed from the primary scene; priority {float(priority):g}")


class AtlasSkyDomeLayer:
    """Same-camera sky clean-plate, projected onto a simple constant-depth
    card instead of a depth-following relief mesh — the standard DMP move
    (Nuke and similar): separate sky from real geometry so it clean-plates
    and projects without fighting noisy monocular sky depth, or tearing at a
    boundary that's really just "where the segmentation mask ends," not a
    genuine depth discontinuity.

    Unlike `AtlasCleanPlateLayer` (which clips a REAL relief mesh to a
    metric depth band), this node ignores actual depth VALUES entirely for
    the card's own shape — `sky_mask` (from a real segmenter, e.g.
    ComfyUI-RMBG's SAM3 Segmentation prompted with "sky") is the sole
    authority on which pixels belong to it. `depth`/`solve` are still
    required, purely for camera intrinsics/extrinsics via the same shared
    `_metric_depth_and_validity` setup `AtlasDepthLayerMask`/
    `AtlasCleanPlateLayer` use — the real depth array itself is never read.

    Geometrically this is a flat card at a constant forward-Z depth —
    `radius_m` alone (legacy), or `distance_m` when set, with `radius_m`
    then acting as the card's minimum half-extent (SIZE, grown via honest
    outpaint) — the same convention `build_relief_mesh` uses everywhere
    else (and the same convention every extractor's own `projection_backdrop`
    plane already uses) — not a literal sphere/hemisphere. For any normal
    camera FOV this is visually equivalent to a dome; a true sphere would
    need different (unreused) triangulation math for real benefit only at
    extreme wide-angle/360 coverage. See `relief_mesh.build_sky_dome_mesh`.

    `plate_image` should be a CLEAN sky plate: invert `sky_mask` (ComfyUI's
    `InvertMask`, or SAM3's own `invert_output`) to get the mask of
    everything occluding the sky, feed that through `INPAINT_ExpandMask` ->
    `INPAINT_InpaintWithModel` on the original photo, and wire the result
    here — the same external-inpaint chain the other inpaint-layers nodes
    use (see INSTALL.md's "Optional Inpaint Integration").

    Camera is the PRIMARY camera UNCHANGED, same as `AtlasCleanPlateLayer` —
    no orbit, since this is a same-camera plate. Chain alongside
    `AtlasCleanPlateLayer`/`AtlasDeriveReliefMesh` layers; default `priority`
    is low (-10) since `sky_mask` makes this layer spatially exclusive from
    ground/foreground layers in practice — priority only matters if masks
    overlap. `hole_mask` mirrors the other inpaint-layers nodes: white where
    `sky_mask`'s own boundary didn't survive onto the grid (QA signal, not
    something to feed back into inpainting).
    """
    # `report` APPENDED 2026-08-17 (the CleanPlateLayer freeze was lifted
    # 2026-08-10 for exactly this: appending preserves the positional
    # contract). The no-focal guard returned two all-ZERO masks and nothing
    # else, and an all-zero hole_mask asserts FULL COVERAGE — the answer a
    # perfect layer gives. Existing slots keep their index.
    RETURN_TYPES = ("ATLAS_SOLVE", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("solve", "hole_mask", "extend_mask", "report")
    FUNCTION = "add_layer"
    CATEGORY = "Atlas/advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "solve": ("ATLAS_SOLVE",),
                "depth": ("ATLAS_DEPTH_MAP",),
                "sky_mask": ("MASK", {
                    "tooltip": "Real segmentation marking sky pixels (e.g. ComfyUI-RMBG's SAM3 "
                               "Segmentation prompted with 'sky'). Sole authority on this layer's "
                               "shape — real depth values are never read for the card's geometry."}),
                "plate_image": ("IMAGE", {
                    "tooltip": "A CLEAN sky plate — invert sky_mask, run it through an external "
                               "inpaint chain (INPAINT_ExpandMask -> INPAINT_InpaintWithModel) on "
                               "the original photo, wire the result here."}),
            },
            "optional": {
                "radius_m": ("FLOAT", {"default": 300.0, "min": 1.0, "max": 100000.0, "step": 1.0,
                    "tooltip": "With distance_m at 0 (default): the card's DISTANCE in metres "
                               "(forward-Z, legacy behavior) — should comfortably exceed the "
                               "scene's own derived backdrop distance so it never intersects real "
                               "geometry. With distance_m set: the card's minimum half-extent — "
                               "its SIZE, radius in the dome sense — the card is enlarged (never "
                               "shrunk below frustum coverage) via extra outpaint so it reaches "
                               "this world size at that distance. Distance doesn't affect "
                               "appearance from the solve camera (texel assignment is by ray); it "
                               "controls parallax — how far you can dolly/orbit before the card "
                               "reveals itself."}),
                "relief_grid": ("INT", {"default": 96, "min": 16, "max": 4096,
                    "tooltip": "Card mesh density (long-edge grid columns). A flat, constant-depth "
                               "card needs far less density than real geometry — default is lower "
                               "than AtlasDeriveReliefMesh's."}),
                "name": ("STRING", {"default": "sky"}),
                "priority": ("FLOAT", {"default": -10.0, "min": -100.0, "max": 100.0, "step": 1.0,
                    "tooltip": "Blend priority among layers (higher wins). Low by default since "
                               "sky_mask makes this layer spatially exclusive from ground/"
                               "foreground layers in practice."}),
                "plate_ref": ("ATLAS_PLATE_REF", {
                    "tooltip": "Optional registered final clean-plate reference. Browser still uses image_b64 preview; exporters use this for EXR/float-safe handoff."}),
                "edge_extend_px": ("INT", {"default": 48, "min": 0, "max": 512, "step": 4,
                    "tooltip": "Deterministic edge-extend (the classic Nuke premult->dilate trick, "
                               "NOT an inpaint): smears the sky's edge colors this many pixels past "
                               "the silhouette into the plate, dilates the matte to match, and "
                               "overhangs the dome mesh accordingly - so orbiting reveals plausible "
                               "gradient sky behind foreground silhouettes instead of black slivers. "
                               "Enough for narrow disocclusions of smooth sky; large structured "
                               "reveals (clouds behind a building) still want a real LaMa/inpaint "
                               "chain on plate_image. 0 = off."}),
                "frame_outpaint_px": ("INT", {"default": 64, "min": 0, "max": 1024, "step": 8,
                    "tooltip": "Outpaint the sky past the FRAME edges by this many pixels (edge-"
                               "replicated then smeared, same deterministic trick as "
                               "edge_extend_px) so a small orbit/pan doesn't slam into the plate "
                               "boundary. The sky source gets its own enlarged canvas + widened "
                               "intrinsics (cx/cy shifted, W/H grown), and the dome mesh extends "
                               "past the original frustum to carry it. Purely this layer's "
                               "camera - the primary solve and every other layer are untouched. "
                               "0 = off."}),
                # APPENDED last (widgets_values is positional — never insert).
                "distance_m": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 1.0,
                    "tooltip": "Card distance from the camera in metres. 0 (default) = legacy "
                               "behavior: radius_m IS the distance and size follows from the "
                               "frustum. When set, this places the card and radius_m becomes its "
                               "minimum half-extent (SIZE): if the frustum footprint at this "
                               "distance is smaller than radius_m, the card grows via extra "
                               "outpaint (edge-replicated pixels, declared in extend_mask; total "
                               "padding memory-capped at half the plate's long edge per side). "
                               "Distance = parallax; size = orbit/pan slack."}),
            },
        }

    def add_layer(self, solve, depth, sky_mask, plate_image, radius_m=300.0, relief_grid=96,
                  name="sky", priority=-10.0, plate_ref=None, edge_extend_px=48,
                  frame_outpaint_px=64, distance_m=0.0):
        from atlas_camera.core.proxy_geometry import relief_mesh_primitive
        from atlas_camera.core.relief_mesh import build_sky_dome_mesh
        from atlas_camera.core.schema import AtlasIntrinsics, AtlasPlateRef, LatentCamera, ProjectionSource

        torch = _require_torch()
        np = _require_numpy()

        setup = _metric_depth_and_validity(solve, depth)
        if setup is None:
            h, w = int(depth.image_height), int(depth.image_width)
            uncovered = torch.ones(1, h, w, dtype=torch.float32)
            blank = torch.zeros(1, h, w, dtype=torch.float32)
            return (solve, uncovered, blank, "SKIPPED — " + _NO_FOCAL_LAYER_REPORT)

        mask_arr = _resolve_exclude_mask(sky_mask, setup.height, setup.width)
        if mask_arr is not None:
            # Heal the segmenter's border fade (see _flood_mask_to_frame_borders):
            # without it the card's outpaint ring inherits a mostly-false top
            # row and doesn't cover above the skyline.
            mask_arr = _flood_mask_to_frame_borders(mask_arr)
        if mask_arr is None or not mask_arr.any():
            # A genuine no-op, unlike the guard above: nothing was occluded, so
            # nothing is uncovered and ZEROS are the honest answer. It still has
            # to SAY so — a sky card that quietly does not exist is discovered
            # three nodes downstream.
            blank = torch.zeros(1, setup.height, setup.width, dtype=torch.float32)
            return (solve, blank, blank,
                    "SKIPPED — no sky mask wired, or the mask is empty. No sky "
                    "card was added and the solve passed through unchanged. "
                    "Wire AtlasSAM3Mask / AtlasHorizonMask into sky_mask.")

        # Everything below works at PLATE resolution in ONE padded pixel space:
        # frame outpaint (pad the canvas, shift cx/cy - the sky source gets
        # its own wider-FOV camera so a small orbit never hits the plate
        # boundary), then the silhouette edge-extend, then the dome mesh -
        # all sharing the same coordinates, so plate/matte/mesh stay aligned.
        plate_np = (plate_image[0].cpu().numpy() * 255.0)
        Hp, Wp = plate_np.shape[:2]
        if (Hp, Wp) != mask_arr.shape:
            from atlas_camera.core.solver import _resize_depth
            m = _resize_depth(mask_arr.astype(np.float64), Wp, Hp) > 0.5
        else:
            m = mask_arr
        sx, sy = Wp / float(setup.width), Hp / float(setup.height)
        fx_p, fy_p = setup.fx * sx, setup.fy * sy
        cx_p, cy_p = setup.cx * sx, setup.cy * sy

        # Distance vs size (user feature request 2026-07-11): with distance_m
        # set, the card sits THERE and radius_m becomes its minimum
        # half-extent (SIZE). Extra size is honest outpaint — the frustum
        # footprint at that distance is padded out with edge-replicated
        # pixels (declared invented via extend_mask below) until the card's
        # world half-extent reaches radius_m. Never shrinks below frustum
        # coverage (that would punch holes around the sky's frame edges).
        # distance_m=0 keeps the legacy single-knob behavior bit-identical.
        card_distance = float(distance_m) if float(distance_m) > 0.0 else float(radius_m)
        pad = max(0, int(frame_outpaint_px))
        size_pad = 0
        if float(distance_m) > 0.0:
            need_x = float(radius_m) * fx_p / card_distance - (Wp / 2.0 + pad)
            need_y = float(radius_m) * fy_p / card_distance - (Hp / 2.0 + pad)
            size_pad = int(np.ceil(max(0.0, need_x, need_y)))
            if size_pad:
                # Memory guard: total extra padding capped at half the plate
                # long edge per side (canvas at most ~2x linear).
                size_pad = min(size_pad, max(Hp, Wp) // 2)
                pad += size_pad
        if pad:
            from atlas_camera.core.mask_ops import smear_outpaint_ring
            plate_np = smear_outpaint_ring(
                np.pad(plate_np, ((pad, pad), (pad, pad), (0, 0)), mode="edge"), pad)
            m = np.pad(m, pad, mode="edge")
            cx_p += pad
            cy_p += pad

        matte_arr = m
        plate_arr = plate_np if pad else None  # padded canvas always re-encodes
        step = max(1, int(round(max(m.shape) / max(int(relief_grid), 2))))
        overhang_cells = 2
        # Invented pixels: the frame-outpaint ring (edge-replicated pad) is
        # synthetic wherever the matte exposes it, and the silhouette extend
        # below adds more. Both land in extend_mask for downstream regrain.
        original_matte = np.zeros_like(m)
        if pad:
            original_matte[pad:-pad, pad:-pad] = m[pad:-pad, pad:-pad]
        else:
            original_matte[:] = m
        if edge_extend_px and int(edge_extend_px) > 0:
            plate_arr, matte_arr = _extend_edge_colors(plate_np, m, int(edge_extend_px))
            overhang_cells = 2 + int(np.ceil(int(edge_extend_px) / step))
        extend_region = matte_arr & ~original_matte

        mesh = build_sky_dome_mesh(
            m, view_matrix=setup.extr.camera_view_matrix,
            fx=fx_p, fy=fy_p, cx=cx_p, cy=cy_p,
            radius_m=card_distance, grid_long_edge=int(relief_grid),
            edge_overhang_cells=overhang_cells)
        patch_geom = [relief_mesh_primitive(mesh, name=f"{name}_dome_mesh")]

        # This source's OWN camera: same pose as the primary (no orbit), but
        # with the padded/rescaled intrinsics so the outpainted canvas is
        # real texture space for the projection shader and the Nuke export
        # (each ProjectionSource carries its own camera by design).
        src_camera = solve.camera
        if pad or (Hp, Wp) != (setup.height, setup.width):
            src_camera = LatentCamera(
                intrinsics=AtlasIntrinsics(
                    image_width=Wp + 2 * pad, image_height=Hp + 2 * pad,
                    sensor_width_mm=solve.camera.intrinsics.sensor_width_mm,
                    fx_px=fx_p, fy_px=fy_p, cx_px=cx_p, cy_px=cy_p),
                extrinsics=setup.extr)

        image_b64 = ""
        try:
            if plate_arr is not None:
                PILImage = _require_pil()
                pil = PILImage.fromarray(plate_arr.clip(0, 255).astype("uint8"), mode="RGB")
            else:
                pil = _image_tensor_to_pil(plate_image)
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=88)
            image_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            pass

        source = ProjectionSource(
            camera=src_camera,  # primary POSE unchanged; intrinsics widened when outpainted
            name=name,
            image_b64=image_b64,
            plate_ref=plate_ref if isinstance(plate_ref, AtlasPlateRef) else AtlasPlateRef.from_dict(plate_ref),
            proxy_geometry=patch_geom,
            priority=float(priority),
            # The SAM/segmentation mask IS the perfect full-resolution edge
            # matte for this layer — embed it so the projection shader cuts
            # the true sky silhouette per-pixel instead of the card mesh's
            # grid-resolution staircase edge. With edge_extend_px the matte
            # is the DILATED mask, exposing the smeared extension on
            # disocclusion.
            mask_b64=_mask_to_b64_png(matte_arr) or None,
            extend_mask_b64=_mask_to_b64_png(extend_region) or None,
            metadata={
                "projection_mode": "clean_plate",
                "source": "sky_dome",
                "radius_m": float(radius_m),
                "distance_m": card_distance,     # where the card actually sits
                "size_pad_px": size_pad,         # extra outpaint added for SIZE
                "edge_extend_px": int(edge_extend_px),
                "frame_outpaint_px": pad,
                "n_vertices": mesh.stats.get("n_vertices"),
                "n_faces": mesh.stats.get("n_faces"),
            },
        )

        out = copy.deepcopy(solve)
        out.projection_sources.append(source)
        # hole_mask output stays in the ORIGINAL plate frame (crop the pad) so
        # downstream previews/composites line up with the source photo.
        hole = mesh.hole_mask[pad:pad + Hp, pad:pad + Wp] if pad else mesh.hole_mask
        hole_t = torch.from_numpy(hole.astype(np.float32)).unsqueeze(0)
        # extend_mask output stays in the padded PLATE frame (it describes the
        # exported plate's pixels, unlike hole_mask which previews against the
        # source photo).
        ext_t = torch.from_numpy(extend_region.astype(np.float32)).unsqueeze(0)
        return (out, hole_t, ext_t,
                _layer_report("AtlasSkyDomeLayer", out, hole_t, ext_t))
