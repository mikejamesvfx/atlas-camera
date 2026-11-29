"""Conform nodes: an AI movie pinned back onto the real plate it was made from.

Five nodes, menu folder "Atlas/13 · Conform" (2026-11-30):

* AtlasConformMatch -- finds the plate frame the AI movie starts on and fits each AI frame's warp onto its
  plate twin, on static ground only (SIFT + MAGSAC homography).
* AtlasConformWarp -- applies those warps at full size: the AI movie in the real camera, with the plate twins
  beside it, frame for frame.
* AtlasDWPoseLoader -- DWPose whole-body (133 points) from comfyui_controlnet_aux's own models.
* AtlasSubjectConform -- the AI-changed person (body and face) pinned back onto the actor; where they were is
  filled from the plate. A gate keeps the ground-only frame when the warp would be worse.
* AtlasSTMapWrite -- the person warp as 32-bit ST map EXRs (R = s, G = t up, A = where the person lands) for
  Nuke / Natron STMap.

Maths in ``atlas_camera/plate/conform.py`` and ``plate/subject.py``. Posing AI frames that leave the plate's moment
against a solved plate's 3D world (a camera mode) needs a matchmove solve and is not part of these nodes.
"""

from __future__ import annotations

import json
from pathlib import Path


# ------------------------------------------------------------------------------------------------ tensors
def _bgr(t, i):
    """Frame i of an IMAGE batch (RGB 0-1) as BGR uint8."""
    import numpy as np
    a = t[i].detach().cpu().float().numpy()
    a = np.clip(a[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a[..., ::-1])


def _rgbf(t, i):
    """Frame i as RGB float32 numpy 0-1."""
    return t[i].detach().cpu().float().numpy()[..., :3]


def _to_image(frames):
    import numpy as np
    import torch
    return torch.from_numpy(np.ascontiguousarray(np.stack(frames, 0).astype(np.float32)))


def _bgr_to_rgbf(a):
    import numpy as np
    return np.ascontiguousarray(a[..., ::-1]).astype(np.float32) / 255.0


def _parse_box(text):
    text = (text or "").strip()
    if not text:
        return None
    try:
        v = [float(x) for x in text.replace(";", ",").replace(" ", ",").split(",") if x != ""]
    except ValueError:
        v = []
    if len(v) != 4 or v[2] <= v[0] or v[3] <= v[1]:
        raise ValueError(f"box is x0, y0, x1, y1 in the plate's pixels (x1 > x0, y1 > y0), got {text!r}")
    return v


# ------------------------------------------------------------------------------------------------ nodes
class AtlasConformMatch:
    """🎯 Fit each AI frame's warp onto its real plate twin (static ground only).

    The AI movie must be made from this plate (an edit of it, or an image-to-video from one of its frames).
    ``anchor`` -1 finds the plate frame AI frame 0 was made from; AI frame i's twin is plate frame anchor + i.
    A frame's warp is good with at least 40 agreeing matches at no more than 1.5 px (proxy pixels).
    Wire ``added_mask`` (what the AI added, e.g. SAM3 on the AI movie) when the change is large.
    """

    RETURN_TYPES = ("CONFORM_WARPS", "STRING")
    RETURN_NAMES = ("warps", "report")
    FUNCTION = "run"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ai_images": ("IMAGE", {"tooltip": "The AI movie's frames."}),
                "plate_images": ("IMAGE", {"tooltip": "The real plate it was made from (enough frames to cover it)."}),
            },
            "optional": {
                "anchor": ("INT", {"default": -1, "min": -1, "max": 100000,
                    "tooltip": "Plate frame (0-based, in plate_images) of AI frame 0. -1: search."}),
                "proxy_width": ("INT", {"default": 1280, "min": 320, "max": 4096, "step": 32,
                    "tooltip": "Both are matched this wide; the warp is scaled to full size after."}),
                "added_mask": ("MASK", {"tooltip": "What the AI added, per AI frame: its matches are left out."}),
            },
        }

    def run(self, ai_images, plate_images, anchor=-1, proxy_width=1280, added_mask=None):
        from atlas_camera.plate import conform as cf
        n_ai, n_pl = int(ai_images.shape[0]), int(plate_images.shape[0])
        ai = [_bgr(ai_images, i) for i in range(n_ai)]
        plate = [_bgr(plate_images, i) for i in range(n_pl)]
        masks = None
        if added_mask is not None:
            m = added_mask if added_mask.dim() == 3 else added_mask.unsqueeze(0)
            masks = [m[min(i, m.shape[0] - 1)].detach().cpu().float().numpy() for i in range(n_ai)]
        w = cf.match_movie(ai, plate, anchor=int(anchor), proxy_width=int(proxy_width), masks=masks)
        w["ai_size"] = [int(ai_images.shape[2]), int(ai_images.shape[1])]
        w["plate_size"] = [int(plate_images.shape[2]), int(plate_images.shape[1])]
        report = {k: v for k, v in w.items() if k != "frames"}
        report["frames"] = [{"ai_frame": r["ai_frame"], "twin_frame": r["twin_frame"], "good": r["good"],
                             "inliers": (r["warp"] or {}).get("inliers"),
                             "median_px": round((r["warp"] or {}).get("median_px", -1.0), 3)} for r in w["frames"]]
        return (w, "AtlasConformMatch: " + w["summary"] + "\n" + json.dumps(report))


class AtlasConformWarp:
    """🎯 The AI movie warped into the real camera at the plate's full size, frame for frame.

    ``image`` lines up with the plate (and the real solve's camera). ``plate`` is the twin of each output frame,
    for the subject node and for comp. A frame with no good warp of its own takes the nearest good one and is
    flagged in the report. ``fill`` decides what shows where the AI frame does not reach.
    """

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "valid", "plate", "report")
    FUNCTION = "run"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ai_images": ("IMAGE",),
                "plate_images": ("IMAGE",),
                "warps": ("CONFORM_WARPS",),
            },
            "optional": {
                "fill": (["black", "plate"], {"default": "black",
                    "tooltip": "Outside the warped AI frame: black, or the plate twin."}),
            },
        }

    def run(self, ai_images, plate_images, warps, fill="black"):
        import cv2
        import numpy as np
        import torch
        from atlas_camera.plate import conform as cf
        n_ai, n_pl = int(ai_images.shape[0]), int(plate_images.shape[0])
        W, H = int(plate_images.shape[2]), int(plate_images.shape[1])
        aw, ah = int(ai_images.shape[2]), int(ai_images.shape[1])
        out, valid, twins, how = [], [], [], []
        ones = np.ones((ah, aw), np.float32)
        for i in range(n_ai):
            Hp, kind = cf.frame_warp(warps, i)
            j = cf.twin_index(warps, i, n_pl)
            plate = _rgbf(plate_images, j)
            if Hp is None:
                raise ValueError("no AI frame has a good warp onto the plate: nothing to conform (see the match report)")
            G = cf.full_res_warp(Hp, ai_proxy=tuple(warps["ai_proxy"]), ai_full=(aw, ah),
                                 real_proxy=tuple(warps["real_proxy"]), real_full=(W, H))
            img = cf.warp_image(_rgbf(ai_images, i), G, (W, H))
            v = cf.warp_image(ones, G, (W, H), interpolation=cv2.INTER_LINEAR)
            if fill == "plate":
                img = img * v[..., None] + plate * (1.0 - v[..., None])
            out.append(np.clip(img, 0.0, 1.0)); valid.append(v); twins.append(plate)
            how.append({"ai_frame": i, "plate_frame": j, "warp": kind})
        held = [h["ai_frame"] for h in how if h["warp"] != "own"]
        txt = (f"AtlasConformWarp: {n_ai} frames at {W}x{H}, {n_ai - len(held)} with their own warp"
               + (f", {len(held)} held from a neighbour ({held[:12]}{'...' if len(held) > 12 else ''})" if held else ""))
        return (_to_image(out), torch.from_numpy(np.stack(valid, 0)), _to_image(twins),
                txt + "\n" + json.dumps({"frames": how}))


_DWPOSE_CACHE: dict = {}


class AtlasDWPoseLoader:
    """🧍 DWPose whole-body (133 points: body, face, hands) for AtlasSubjectConform.

    Uses comfyui_controlnet_aux's code and its own two models (``yolox_l.onnx`` and
    ``dw-ll_ucoco_384_bs5.torchscript.pt``): run its DWPose Estimator once to download them. The points are the
    COCO whole-body order the conform was tested with (not the OpenPose POSE_KEYPOINT layout).
    """

    RETURN_TYPES = ("ATLAS_DWPOSE", "STRING")
    RETURN_NAMES = ("dwpose", "info")
    FUNCTION = "load"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "aux_path": ("STRING", {"default": "",
                    "tooltip": "The comfyui_controlnet_aux folder; empty: found beside this pack."}),
            },
        }

    def load(self, device="auto", aux_path=""):
        from atlas_camera.plate import subject as sj
        aux = Path(aux_path) if str(aux_path or "").strip() else sj.find_aux()
        if aux is None:
            raise ValueError("comfyui_controlnet_aux not found beside this pack: install it, or give aux_path")
        key = (str(aux), device)
        if key not in _DWPOSE_CACHE:
            _DWPOSE_CACHE[key] = sj.dwpose(aux, None if device == "auto" else device)
        return ({"detect": _DWPOSE_CACHE[key][0], "find_people": _DWPOSE_CACHE[key][1], "aux": str(aux)},
                f"AtlasDWPoseLoader: DWPose from {aux}")


def _compose_float(ai, D, M, real):
    """subject.compose for float pictures (0-1): no 8-bit rounding of the conformed frame."""
    import cv2
    import numpy as np
    from atlas_camera.plate.subject import apply_map
    H, W = ai.shape[:2]
    if M.shape[:2] != (H, W):
        M = cv2.resize(M, (W, H), interpolation=cv2.INTER_LINEAR)
    warped = apply_map(ai, D)
    mw = apply_map(np.ascontiguousarray(M[..., 1]), D).astype(np.float32)[..., None] / 255.0
    mo = M[..., 0].astype(np.float32)[..., None] / 255.0
    base = mo * real + (1 - mo) * ai
    return np.clip(mw * warped + (1 - mw) * base, 0.0, 1.0), mw[..., 0]


def _label(img, text, color):
    import cv2
    cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 1, cv2.LINE_AA)


def _check_frames(res, frames, outs_bgr):
    """plate | ground only | ground + person, cropped around the person, 540 high, labelled (BGR uint8)."""
    import cv2
    import numpy as np
    rows = {r["ai_frame"]: r for r in res["rows"]}
    boxes = [r.get("box") for r in res["rows"] if r.get("box")] or ([res["box"]] if res.get("box") else [])
    tiles_all = []
    for fr, after in zip(frames, outs_bgr):
        real, ai = fr["real"], fr["ai"]
        H_, W_ = real.shape[:2]
        if boxes:
            x0 = max(0, int(min(b[0] for b in boxes))); y0 = max(0, int(min(b[1] for b in boxes)))
            x1 = min(W_, int(max(b[2] for b in boxes)) + 1); y1 = min(H_, int(max(b[3] for b in boxes)) + 1)
        else:
            x0, y0, x1, y1 = 0, 0, W_, H_
        th = 540
        tiles = [p[y0:y1, x0:x1] for p in (real, ai, after)]
        tiles = [cv2.resize(t, (max(2, int(round(t.shape[1] * th / t.shape[0]))) // 2 * 2, th)) for t in tiles]
        frame = np.hstack(tiles)
        r = rows.get(fr["ai_frame"], {})
        b, a = r.get("before") or {}, r.get("after") or {}
        fmt = lambda e: " ".join(f"{g} {e[g]:.1f}" for g in ("face", "body") if e.get(g) is not None)
        _label(frame, f"{fr['ai_frame']:03d} {r.get('verdict', '')}  before {fmt(b)}  after {fmt(a)}",
               (90, 230, 90) if r.get("verdict") == "warped" else (40, 180, 230))
        tiles_all.append(frame)
    return tiles_all


class AtlasSubjectConform:
    """🧍 Pin the AI-changed person (body and face) back onto the actor, after AtlasConformWarp.

    DWPose finds the same 133 points on the actor (plate) and the AI person (ground-warped AI frame); each frame's
    person is moved onto the actor (similarity, then a thin-plate spline), only the AI person's own pixels move, and
    where they were is filled from the plate, so the background never bends. Every result is detected again: a
    frame the warp would make worse keeps the ground-only picture ("kept").

    The person is the one the AI changed most (looked for over the shot), unless ``box`` names one. One person
    per node: chain a second node with its own box for another. Live 11-29: faces 9.2 -> 0.9 px, bodies 13.2 ->
    3.5 px.
    """

    RETURN_TYPES = ("IMAGE", "MASK", "ATLAS_STMAP", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "person", "stmap", "check", "report")
    FUNCTION = "run"
    CATEGORY = "Atlas"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ground_images": ("IMAGE", {"tooltip": "AtlasConformWarp's image (the AI movie in the real camera)."}),
                "plate_images": ("IMAGE", {"tooltip": "AtlasConformWarp's plate (the twin of each frame)."}),
                "dwpose": ("ATLAS_DWPOSE",),
            },
            "optional": {
                "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off: everything passes through untouched."}),
                "box": ("STRING", {"default": "",
                    "tooltip": "x0, y0, x1, y1 of the person in the plate's pixels on the first frame; empty: the "
                               "person the AI changed most."}),
                "work_width": ("INT", {"default": 1920, "min": 512, "max": 4096, "step": 32,
                    "tooltip": "Points are found and the warp made this wide (faces need the pixels); applied at "
                               "full size after."}),
            },
        }

    def run(self, ground_images, plate_images, dwpose, enabled=True, box="", work_width=1920):
        import cv2
        import numpy as np
        import torch
        from atlas_camera.plate import subject as sj
        T = int(min(ground_images.shape[0], plate_images.shape[0]))
        H, W = int(ground_images.shape[1]), int(ground_images.shape[2])
        ww = int(min(int(work_width), W)) // 2 * 2
        wh = max(2, int(round(H * ww / W)) // 2 * 2)
        empty = {"size": [ww, wh], "rows": [], "maps": {}, "mattes": {}}
        zero_mask = torch.zeros((T, H, W), dtype=torch.float32)
        if not enabled:
            return (ground_images, zero_mask, empty, ground_images[:1], "AtlasSubjectConform: off (passed through)")
        if plate_images.shape[1:3] != ground_images.shape[1:3]:
            raise ValueError("ground_images and plate_images must be the same size (wire both from AtlasConformWarp)")
        b = _parse_box(box)
        if b is not None:
            b = [b[0] * ww / W, b[1] * wh / H, b[2] * ww / W, b[3] * wh / H]

        def work(t, i):
            return cv2.resize(_bgr(t, i), (ww, wh), interpolation=cv2.INTER_AREA) if (ww, wh) != (W, H) else _bgr(t, i)
        frames = [{"ai_frame": i, "real": work(plate_images, i), "ai": work(ground_images, i)} for i in range(T)]
        log = []
        try:
            res = sj.subject_stage(frames, dwpose["detect"], find_people=dwpose.get("find_people"), box=b,
                                   log=log.append)
        except ValueError as e:
            return (ground_images, zero_mask, empty, ground_images[:1],
                    f"AtlasSubjectConform: skipped ({e}); passed through")
        outs, person, outs_work = [], [], []
        for i in range(T):
            g = _rgbf(ground_images, i)
            D, M = res["maps"].get(i), res["mattes"].get(i)
            if D is None:
                outs.append(g); person.append(np.zeros((H, W), np.float32)); outs_work.append(frames[i]["ai"])
                continue
            img, mw = _compose_float(g, D, M, _rgbf(plate_images, i))
            outs.append(img); person.append(mw.astype(np.float32))
            outs_work.append(sj.compose(frames[i]["ai"], D, M, frames[i]["real"]))
        check = [_bgr_to_rgbf(c) for c in _check_frames(res, frames, outs_work)]
        st = {"size": [ww, wh], "rows": res["rows"], "maps": res["maps"], "mattes": res["mattes"],
              "box": res["box"], "summary": res["summary"]}
        report = {"box_work": [round(v, 1) for v in res["box"]], "work_size": [ww, wh], "summary": res["summary"],
                  "frames": [{k: r.get(k) for k in ("ai_frame", "verdict", "points", "before", "after")}
                             for r in res["rows"]]}
        return (_to_image(outs), torch.from_numpy(np.stack(person, 0)), st, _to_image(check),
                "AtlasSubjectConform: " + res["summary"]["text"] + "\n" + "\n".join(log) + "\n" + json.dumps(report))


class AtlasSTMapWrite:
    """📤 The person warp as ST map EXRs, one per frame: 32-bit float, R = s, G = t (t up), B = 0, A = where the
    moved person lands. Nuke / Natron STMap reads it over the ground-conformed plate; a frame with no warp gets the
    identity, so the sequence has no holes. Made at the subject node's work size (STMap scales it). Also writes
    subject.json (verdicts and px per frame).
    """

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    FUNCTION = "write"
    CATEGORY = "Atlas"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stmap": ("ATLAS_STMAP",),
            },
            "optional": {
                "folder": ("STRING", {"default": "atlas_conform/shot",
                    "tooltip": "Under ComfyUI's output folder, or an absolute path."}),
                "name": ("STRING", {"default": "subject_stmap"}),
                "frame_offset": ("INT", {"default": 1001, "min": 0, "max": 100000}),
            },
        }

    def write(self, stmap, folder="atlas_conform/shot", name="subject_stmap", frame_offset=1001):
        out = write_stmaps(stmap, _out_dir(folder), name=name, frame_offset=int(frame_offset))
        return {"ui": {"text": [out]}, "result": (out,)}


def _out_dir(folder) -> Path:
    p = Path(str(folder or "atlas_conform"))
    if p.is_absolute():
        return p
    try:
        import folder_paths  # ComfyUI
        return Path(folder_paths.get_output_directory()) / p
    except Exception:
        return Path.cwd() / "output" / p


def write_stmaps(stmap: dict, out_dir: Path, *, name: str = "subject_stmap", frame_offset: int = 1001) -> str:
    import numpy as np
    from atlas_camera.plate import exr_lite
    from atlas_camera.plate import subject as sj
    out_dir = Path(out_dir)
    seq = out_dir / name
    seq.mkdir(parents=True, exist_ok=True)
    W_, H_ = (int(v) for v in stmap["size"])
    zero = np.zeros((H_, W_, 2), np.float32)
    rows = stmap.get("rows") or []
    if not rows:
        raise ValueError("no subject frames to write (the subject node was off or skipped)")
    for r in rows:
        f = int(r["ai_frame"])
        D = stmap["maps"].get(f, zero)
        st = sj.stmap(D)
        M = (stmap.get("mattes") or {}).get(f)
        A = (sj.apply_map(np.ascontiguousarray(M[..., 1]), D).astype(np.float32) / 255.0 if M is not None
             else np.zeros((H_, W_), np.float32))
        exr_lite.write_exr(str(seq / f"{name}.{frame_offset + f:04d}.exr"),
                           {"R": st[..., 0], "G": st[..., 1], "B": np.zeros((H_, W_), np.float32), "A": A},
                           pixel_type="float", attrs={"atlas_subject": ("string", r["verdict"])})
    keep = {k: stmap.get(k) for k in ("rows", "box", "summary")}
    (out_dir / f"{name}.json").write_text(json.dumps({**keep, "size": [W_, H_], "first_frame": frame_offset},
                                                     default=float), encoding="utf-8")
    return str(seq / f"{name}.%04d.exr")
