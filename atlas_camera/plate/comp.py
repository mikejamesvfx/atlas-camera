"""Comp maths for LTX round trips: fit / unfit, mattes, plate return (torch).

The Comp Kit's numeric core. Vanilla LTX nodes do the generating; these
functions do the work a compositor expects around them:

* ``fit_plan`` / ``fit_prepare`` / ``unfit_*`` -- any still or clip into the
  shape LTX-2.5 wants (inside 1920x1088, padded to a multiple of 32, never
  stretched, 8n+1 frames) and back out at the source size. Ported from
  atlas-vfx ``layers/node_alpha_prep.py`` / ``node_alpha_return.py`` (MIT).
* ``grow`` / ``feather`` / ``guided_refine`` / ``temporal_smooth`` /
  ``changed_region`` -- coarse mask to production alpha. The exact disk
  dilation by horizontal spans follows cinestyle ``mask_grow.py`` (MIT,
  chflame163); changed-region growth follows Mickmumpitz
  ``comp/plate_comp.py`` (MIT); the guided filter is He et al.
* ``pushpull_fill`` -- smooth hole fill, coarse to fine (atlas-vfx
  ``platelock/core/fill.py``, MIT), torch instead of cv2.
* ``grade_match`` / ``regrain`` -- make a render sit in the plate. Ported from
  Mickmumpitz ``comp/grade_match.py`` and ``comp/regrain.py`` (MIT, 2025
  MickMumpitz), cv2 replaced with torch; regrain keeps the spatial
  measurement only.

Conventions: images are ComfyUI tensors (N, H, W, C) float 0-1 (display
referred), masks (N, H, W). Torch is imported lazily so ``atlas_camera.plate``
still imports on a torch-free install (the CI import check).
"""

from __future__ import annotations

import math


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - ComfyUI always has torch
        raise ImportError("plate comp needs torch (ComfyUI provides it)") from exc
    return torch


def _F():
    import torch.nn.functional as F
    return F


# --------------------------------------------------------------------------
# LTX fit / unfit
# --------------------------------------------------------------------------

LTX_MAX_FRAMES = 145   # Alpha-Gen model card: longer runs leak RGB into the matte
FIT_PAD_VALUE = 0.5    # mid grey, as ImagePadForOutpaint (atlas-vfx tested graph)


#: Engine presets for fit_plan: box (landscape; swapped for portrait plates), pad multiple, frame step, max frames.
#: LTX-2.5: 1920x1088, /32, 8n+1, 145 (IC-LoRA cards). Wan 2.x 14B: trained at 81 frames, /16, 4n+1.
FIT_PRESETS = {
    "ltx": {"box": (1920, 1088), "align": 32, "step": 8, "max_frames": LTX_MAX_FRAMES},
    "wan 480p": {"box": (832, 480), "align": 16, "step": 4, "max_frames": 81},
    "wan 720p": {"box": (1280, 720), "align": 16, "step": 4, "max_frames": 81},
}


def fit_plan(n: int, width: int, height: int, *, max_w: int = 1920, max_h: int = 1088,
             still_frames: int = 9, max_frames: int = LTX_MAX_FRAMES, align: int = 32, frame_step: int = 8,
             preset: str | None = None) -> dict:
    """How a clip of ``n`` frames at ``width`` x ``height`` goes into a video model.

    Scaled down (never up) to fit max_w x max_h, padded right/bottom to a
    multiple of ``align``, held to (frame_step)n+1 frames (8n+1 LTX, 4n+1 Wan).
    A still is held for ``still_frames`` so the model sees a short static clip.
    ``preset`` (a FIT_PRESETS key) overrides box / align / step / max frames;
    its box follows the plate's orientation.
    """
    if preset and preset in FIT_PRESETS:
        pr = FIT_PRESETS[preset]
        bw, bh = pr["box"]
        max_w, max_h = (bw, bh) if width >= height else (bh, bw)
        align, frame_step, max_frames = pr["align"], pr["step"], pr["max_frames"]
    if n < 1:
        raise ValueError("no frames")
    if n > max_frames:
        raise ValueError(f"{n} frames: at most {max_frames} per run here; "
                         "split the shot into chunks (PART / OVERLAP)")
    held = still_frames if n == 1 else n
    st = max(1, int(frame_step))
    held = -(-(held - 1) // st) * st + 1
    if held > max_frames:
        raise ValueError(f"{n} frames hold to {held}, over {max_frames}")
    s = min(1.0, max_w / width, max_h / height)
    w, h = max(2, round(width * s / 2) * 2), max(2, round(height * s / 2) * 2)
    a = max(1, int(align))
    return {"frames": int(n), "held": int(held), "still": n == 1, "size": [int(width), int(height)],
            "preset": preset or "custom",
            "work": [int(w), int(h)], "padded": [int(math.ceil(w / a) * a), int(math.ceil(h / a) * a)]}


def _resize(x, w: int, h: int):
    """(N, H, W, C) -> (N, h, w, C); area when shrinking, bicubic when growing."""
    F = _F()
    if x.shape[1] == h and x.shape[2] == w:
        return x
    shrink = w < x.shape[2]
    y = F.interpolate(x.permute(0, 3, 1, 2).float(), size=(h, w),
                      mode="area" if shrink else "bicubic",
                      **({} if shrink else {"align_corners": False}))
    return y.permute(0, 2, 3, 1)


def fit_prepare(images, plan: dict, pad_value: float = FIT_PAD_VALUE):
    """images (N, H, W, C) -> (held, Hp, Wp, 3), scaled and padded per ``plan``."""
    torch = _torch()
    n, held = plan["frames"], plan["held"]
    w, h = plan["work"]
    W, H = plan["padded"]
    src = _resize(images[..., :3].float(), w, h).clamp(0, 1)
    out = torch.full((held, H, W, 3), float(pad_value), dtype=torch.float32, device=src.device)
    idx = torch.clamp(torch.arange(held, device=src.device), max=n - 1)
    out[:, :h, :w] = src[idx]
    return out


def _unpad(decoded, plan: dict):
    held = plan["held"]
    if decoded.shape[0] < held:
        raise ValueError(f"LTX gave {decoded.shape[0]} frames, the fit held {held}")
    Wp, Hp = plan["padded"]
    d = _resize(decoded[:held, ..., :3].float(), Wp, Hp)
    w, h = plan["work"]
    return d[:, :h, :w]


def unfit_images(decoded, plan: dict):
    """Decoded LTX frames -> (N, H, W, 3) at the source size (held frames trimmed)."""
    d = _unpad(decoded, plan)[: plan["frames"]]
    W, H = plan["size"]
    return _resize(d, W, H).clamp(0, 1)


UNFIT_CHANNELS = ("green", "red", "blue", "mean")


def unfit_matte(decoded, plan: dict, channel: str = "green", still_average: bool = True):
    """Decoded Alpha-Gen output -> (N, H, W) matte at the source size.

    A still's held frames are averaged BEFORE clamping (clamping first biases
    the average toward the extremes).
    """
    if channel not in UNFIT_CHANNELS:
        raise ValueError(f"channel {channel!r}: one of {UNFIT_CHANNELS}")
    d = _unpad(decoded, plan)
    m = d.mean(-1) if channel == "mean" else d[..., {"red": 0, "green": 1, "blue": 2}[channel]]
    m = m.mean(0, keepdim=True) if (plan["still"] and still_average) else m[: plan["frames"]]
    m = m.clamp(0, 1)
    W, H = plan["size"]
    return _resize(m.unsqueeze(-1), W, H)[..., 0].clamp(0, 1)


# --------------------------------------------------------------------------
# Filters
# --------------------------------------------------------------------------

def _nchw(x):
    """(N, H, W) or (N, H, W, C) -> (N, C, H, W) float."""
    return (x.unsqueeze(1) if x.dim() == 3 else x.permute(0, 3, 1, 2)).float()


def _back(y, like):
    return y[:, 0] if like.dim() == 3 else y.permute(0, 2, 3, 1)


def gaussian_blur(x, sigma: float):
    """Separable Gaussian, reflect borders. x (N, C, H, W)."""
    torch = _torch()
    F = _F()
    if sigma <= 0.05:
        return x
    r = max(1, int(math.ceil(sigma * 3)))
    r = min(r, max(1, min(x.shape[-1], x.shape[-2]) - 1))
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    k = torch.exp(-(t * t) / (2 * sigma * sigma))
    k = (k / k.sum()).to(x.dtype)
    c = x.shape[1]
    y = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def box_mean(x, r: int):
    """Box mean of radius r with replicate borders. x (N, C, H, W)."""
    F = _F()
    if r <= 0:
        return x
    k = 2 * r + 1
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), k, stride=1)


def _dilate_disk(m, r: int):
    """Grey-level dilation of (N, 1, H, W) by an exact disk of radius r.

    The disk is a stack of horizontal spans: for each row offset dy the span
    half-width is floor(sqrt(r^2 - dy^2)). Each span is a 1-D max pool, the
    row offset a shift, so the result is exact for soft masks too.
    """
    torch = _torch()
    F = _F()
    if r <= 0:
        return m
    out = torch.zeros_like(m)
    H = m.shape[-2]
    pooled = {}
    for dy in range(-r, r + 1):
        if abs(dy) >= H:
            continue
        hw = int(math.floor(math.sqrt(r * r - dy * dy)))
        if hw not in pooled:
            pooled[hw] = m if hw == 0 else F.max_pool2d(m, (1, 2 * hw + 1), stride=1, padding=(0, hw))
        p = pooled[hw]
        if dy > 0:      # source row y+dy lands on y: shift up
            out[..., : H - dy, :] = torch.maximum(out[..., : H - dy, :], p[..., dy:, :])
        elif dy < 0:
            out[..., -dy:, :] = torch.maximum(out[..., -dy:, :], p[..., : H + dy, :])
        else:
            out = torch.maximum(out, p)
    return out


def grow(mask, px: int):
    """Grow (px > 0) or shrink (px < 0) a (N, H, W) mask by an exact disk."""
    r = int(px)
    if r == 0:
        return mask
    m = _nchw(mask)
    y = _dilate_disk(m, r) if r > 0 else 1.0 - _dilate_disk(1.0 - m, -r)
    return y[:, 0]


def keep_main_blob(mask, near_px: int = 60):
    """Per frame, keep the largest blob of a (N, H, W) mask and any blob whose bounding box comes within
    ``near_px`` of the largest one's box (a hand or a foot cut off by an occluder); drop the rest. A tracker's
    per-person mask (SAM3) sometimes picks up a stray blob of someone else far away, which makes a tracked crop
    jump across the frame. Soft values inside kept blobs are untouched. Needs OpenCV (lazy import)."""
    import cv2
    import numpy as np
    torch = _torch()
    out = mask.clone()
    hard = (mask > 0.5).cpu().numpy().astype(np.uint8)
    d = int(near_px)
    for i in range(hard.shape[0]):
        n, lab, st, _ = cv2.connectedComponentsWithStats(hard[i], connectivity=8)
        if n <= 2:
            continue
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        bx, by, bw, bh = (int(v) for v in st[big, :4])
        keep = np.zeros(n, bool)
        keep[0] = True   # background label: soft values outside every blob stay as they were
        for k in range(1, n):
            x, y, w, h = (int(v) for v in st[k, :4])
            keep[k] = k == big or (x < bx + bw + d and x + w > bx - d and y < by + bh + d and y + h > by - d)
        drop = torch.from_numpy(~keep[lab]).to(mask.device)
        out[i][drop] = 0.0
    return out


def hold_ends(mask, edge_frames: int = 5, grow_per_frame: int = 16, max_frames: int = 8):
    """Fill empty frames before the first / after the last masked frame. Each takes the union of the nearest
    ``edge_frames`` masked frames, grown ``grow_per_frame`` px more for every frame further out (the person keeps
    moving, and the last tracked frames are often cut short by an occluder). Empty frames in the middle (an
    occlusion) stay empty, and so do frames more than ``max_frames`` away from the track (a whole-clip run where
    the person is absent for most of it: they are gone, not hidden). For a per-person run over a window a little longer than the track (Wan needs 4n+1
    frames): an unmasked copy of the person in those frames makes the model keep their old look for the whole take
    (shot 04 person 5, 11-29)."""
    torch = _torch()
    on = (mask.flatten(1) > 0.5).any(1).nonzero().flatten()
    if on.numel() == 0:
        return mask
    out = mask.clone()
    n = mask.shape[0]
    a, b = int(on[0]), int(on[-1])
    k = max(1, int(edge_frames))
    head = on[:k]
    tail = on[-k:]
    cap = max(0, int(max_frames))
    if a > 0:
        u = mask[head].amax(0, keepdim=True)
        for f in range(max(0, a - cap), a):
            out[f] = grow(u, int(grow_per_frame) * (a - f))[0]
    if b < n - 1:
        u = mask[tail].amax(0, keepdim=True)
        for f in range(b + 1, min(n, b + 1 + cap)):
            out[f] = grow(u, int(grow_per_frame) * (f - b))[0]
    return out


def feather(mask, px: float):
    """Soften a (N, H, W) mask edge; ``px`` is about two Gaussian sigmas."""
    if px <= 0:
        return mask
    return gaussian_blur(_nchw(mask), float(px) / 2.0)[:, 0].clamp(0, 1)


def guided_refine(mask, guide, radius: int = 8, eps: float = 1e-3):
    """Snap a soft mask's edges to the plate (He et al. guided filter, grey guide).

    mask (N, H, W), guide (N, H, W, 3). Output stays a 0-1 matte.
    """
    g = _nchw(guide[..., :3]).mean(1, keepdim=True)
    if g.shape[0] != mask.shape[0]:
        g = g[:1].expand(mask.shape[0], -1, -1, -1) if g.shape[0] == 1 else g[: mask.shape[0]]
    p = _nchw(mask)
    r = int(radius)
    mI, mp = box_mean(g, r), box_mean(p, r)
    cov = box_mean(g * p, r) - mI * mp
    var = box_mean(g * g, r) - mI * mI
    a = cov / (var + float(eps))
    b = mp - a * mI
    q = box_mean(a, r) * g + box_mean(b, r)
    return q[:, 0].clamp(0, 1)


def temporal_smooth(x, frames: int):
    """Centred moving average over ``frames`` (odd) along the batch axis."""
    torch = _torch()
    k = int(frames) // 2
    n = x.shape[0]
    if k <= 0 or n < 2:
        return x
    c = torch.cumsum(torch.cat([torch.zeros_like(x[:1]), x.float()], 0), 0)
    lo = torch.clamp(torch.arange(n, device=x.device) - k, min=0)
    hi = torch.clamp(torch.arange(n, device=x.device) + k + 1, max=n)
    cnt = (hi - lo).float().view(-1, *([1] * (x.dim() - 1)))
    return ((c[hi] - c[lo]) / cnt).to(x.dtype)


def changed_region(mask, plate, render, *, threshold: float = 0.06, analysis_width: int = 512,
                   max_iters: int = 400):
    """Grow a mask over every blob where ``render`` differs from ``plate`` and
    which touches the mask (Mickmumpitz Plate Comp's touch-only idea), by
    morphological reconstruction on a proxy. Returns mask OR grown blobs."""
    torch = _torch()
    F = _F()
    n, H, W = mask.shape
    s = min(1.0, analysis_width / W)
    pw, ph = max(8, round(W * s)), max(8, round(H * s))
    pl = plate[torch.clamp(torch.arange(n, device=plate.device), max=plate.shape[0] - 1)]
    rp = F.interpolate(_nchw(render[..., :3]), size=(ph, pw), mode="area")
    pp = F.interpolate(_nchw(pl[..., :3]).to(rp.device), size=(ph, pw), mode="area")
    diff = (gaussian_blur(rp, 2.0) - gaussian_blur(pp, 2.0)).abs().amax(1, keepdim=True) > float(threshold)
    diff = diff.float()
    mp = F.interpolate(_nchw(mask).to(rp.device), size=(ph, pw), mode="area")
    seed = (F.max_pool2d(mp, 5, stride=1, padding=2) > 0.5).float() * diff
    for _ in range(int(max_iters)):
        nxt = F.max_pool2d(seed, 3, stride=1, padding=1) * diff
        if torch.equal(nxt, seed):
            break
        seed = nxt
    up = F.interpolate(seed, size=(H, W), mode="bilinear", align_corners=False)[:, 0]
    return torch.maximum(mask.float(), (up > 0.5).float().to(mask.device))


def pushpull_fill(images, holes, levels: int = 10):
    """Fill ``holes`` (N, H, W; >0.5 = missing) of images (N, H, W, C) smoothly
    from the surrounding pixels, coarse to fine. Pixels outside holes unchanged."""
    torch = _torch()
    F = _F()
    im = _nchw(images)
    hole = (_nchw(holes) > 0.5).float()
    w = 1.0 - hole
    if float(hole.max()) == 0.0:
        return images
    pyr = [(im * w, w)]
    for _ in range(int(levels)):
        pim, pwt = pyr[-1]
        if min(pwt.shape[-2:]) < 2:
            break
        h2, w2 = (pwt.shape[-2] + 1) // 2, (pwt.shape[-1] + 1) // 2
        pyr.append((F.interpolate(pim, size=(h2, w2), mode="area"),
                    F.interpolate(pwt, size=(h2, w2), mode="area")))
    cim, cw = pyr[-1]
    cur = cim / cw.clamp_min(1e-6)
    for pim, pwt in reversed(pyr[:-1]):
        up = F.interpolate(cur, size=pwt.shape[-2:], mode="bilinear", align_corners=False)
        a = pwt.clamp(0, 1)
        cur = pim / pwt.clamp_min(1e-6) * a + up * (1 - a)
    out = torch.where(hole > 0.5, cur, im)
    return _back(out, images)


def over(fg, alpha, bg):
    """Straight ``fg`` over ``bg`` through ``alpha`` (N, H, W)."""
    a = alpha.unsqueeze(-1).to(fg.dtype)
    return fg * a + bg * (1.0 - a)


# --------------------------------------------------------------------------
# Grade match (Mickmumpitz comp/grade_match.py, MIT)
# --------------------------------------------------------------------------

_GRADE_PROXY = 640
_GRID_N = 65


def _fit_line(a, b, offset_only):
    import numpy as np
    ma, mb = a.mean(0), b.mean(0)
    p = np.empty((3, 2))
    if offset_only:
        p[:, 0] = 1.0
    else:
        da = a - ma
        var = (da * da).mean(0)
        cov = (da * (b - mb)).mean(0)
        g = np.where(var > 1e-8, cov / np.maximum(var, 1e-12), 1.0)
        p[:, 0] = np.clip(g, 0.5, 2.0)
    p[:, 1] = mb - p[:, 0] * ma
    return p


def _robust_fit(a, b, offset_only):
    import numpy as np
    keep = np.ones(len(a), bool)
    p = _fit_line(a, b, offset_only)
    for _ in range(3):
        res = np.abs(a * p[:, 0] + p[:, 1] - b).max(1)
        thr = max(0.02, 2.5 * float(np.median(res[keep])) * 1.4826)
        nk = res < thr
        if nk.sum() < 500:
            break
        keep = nk
        p = _fit_line(a[keep], b[keep], offset_only)
    res = np.abs(a * p[:, 0] + p[:, 1] - b).max(1)
    return p, float((res < 0.05).mean()), a[keep], b[keep]


def _frame_lut(p, A, B, curve, protect, bands=24):
    import numpy as np
    grid = np.linspace(0.0, 1.0, _GRID_N)
    lut = np.empty((3, _GRID_N))
    for c in range(3):
        g_, o_ = p[c]
        a, b = A[:, c], B[:, c]
        f = g_ * grid + o_
        if curve and len(a) > 2000:
            qs = np.unique(np.percentile(a, np.linspace(0.5, 99.5, bands + 1)))
            xs, ys = [], []
            for lo, hi in zip(qs[:-1], qs[1:]):
                m = (a >= lo) & (a < hi)
                if m.sum() >= 30:
                    xs.append(float(np.median(a[m])))
                    ys.append(float(np.median(b[m])))
            if len(xs) >= 4:
                xs, ys = np.array(xs), np.maximum.accumulate(np.array(ys))
                inside = np.interp(grid, xs, ys)
                f = np.where(grid < xs[0], ys[0] + g_ * (grid - xs[0]),
                             np.where(grid > xs[-1], ys[-1] + g_ * (grid - xs[-1]), inside))
        if protect > 0 and len(a) > 100:
            xl = float(np.clip(np.percentile(a, 2), 0.02, 0.3))
            xh = float(np.clip(np.percentile(a, 98), max(0.7, xl + 0.1), 0.98))
            fl, fh = np.interp(xl, grid, f), np.interp(xh, grid, f)
            lo = np.clip(fl, 0, 1) * grid / xl
            hi = np.clip(fh, 0, 1) + (grid - xh) * (1 - np.clip(fh, 0, 1)) / (1 - xh)
            f = np.where(grid < xl, f + (lo - f) * protect, np.where(grid > xh, f + (hi - f) * protect, f))
        lut[c] = np.clip(f, 0, 1)
    return lut


def _apply_lut(img, lut):
    """img (H, W, 3) torch, lut (3, G) numpy -> torch, linear interpolation."""
    torch = _torch()
    G = lut.shape[1]
    L = torch.as_tensor(lut, dtype=torch.float32, device=img.device)
    x = img.float().clamp(0, 1) * (G - 1)
    i0 = x.floor().long().clamp(0, G - 2)
    t = x - i0.float()
    out = torch.empty_like(x)
    for c in range(3):
        lc = L[c]
        out[..., c] = lc[i0[..., c]] * (1 - t[..., c]) + lc[i0[..., c] + 1] * t[..., c]
    return out


def grade_match(render, plate, changed_mask=None, *, fit: str = "curve", mask_grow: int = 24,
                temporal: int = 9, strength: float = 1.0, min_match: float = 0.7, protect: float = 1.0):
    """Grade ``render`` back to ``plate`` colours, measured where nothing changed.

    Returns (graded (N, H, W, 3), info dict). If fewer than half the frames
    match the plate after the fit (the set itself changed: relight, new
    environment) the render passes through unchanged and info says so.
    """
    import numpy as np
    torch = _torch()
    F = _F()
    n, H, W = render.shape[:3]
    if tuple(plate.shape[1:3]) != (H, W):
        raise ValueError(f"plate {tuple(plate.shape[1:3])} vs render {(H, W)}: same size needed")
    s = min(1.0, _GRADE_PROXY / max(H, W))
    pw, ph = max(1, round(W * s)), max(1, round(H * s))
    rp = F.interpolate(_nchw(render[..., :3]), size=(ph, pw), mode="area").permute(0, 2, 3, 1).cpu().numpy()
    pidx = torch.clamp(torch.arange(n), max=plate.shape[0] - 1)
    pp = F.interpolate(_nchw(plate[pidx.to(plate.device), ..., :3]), size=(ph, pw),
                       mode="area").permute(0, 2, 3, 1).cpu().numpy()
    valid = None
    if changed_mask is not None:
        cm = changed_mask
        if cm.shape[0] != n:
            cm = cm[torch.clamp(torch.arange(n), max=cm.shape[0] - 1).to(cm.device)]
        cmp = F.interpolate(_nchw(cm), size=(ph, pw), mode="area")
        g = int(round(mask_grow * s))
        if g > 0:
            cmp = _dilate_disk((cmp > 0.5).float(), g)
        valid = (cmp[:, 0] <= 0.5).cpu().numpy()
    offset_only = fit == "offset only"
    curve = fit == "curve"
    params = np.zeros((n, 3, 2))
    luts = np.zeros((n, 3, _GRID_N))
    match = np.zeros(n)
    for i in range(n):
        a, b = rp[i].reshape(-1, 3).astype(np.float64), pp[i].reshape(-1, 3).astype(np.float64)
        if valid is not None and valid[i].sum() > 500:
            v = valid[i].reshape(-1)
            a, b = a[v], b[v]
        params[i], match[i], A, B = _robust_fit(a, b, offset_only)
        luts[i] = _frame_lut(params[i], A, B, curve, protect)
    good = match >= min_match
    info = {"match_min": float(match.min()), "match_mean": float(match.mean()), "applied": True}
    if good.mean() < 0.5:
        info["applied"] = False
        return render[..., :3].clone(), info
    luts[~good] = np.median(luts[good], axis=0)
    if temporal > 1 and n > 1:
        r_ = temporal // 2
        luts = np.stack([luts[max(0, i - r_): i + r_ + 1].mean(0) for i in range(n)])
    grid = np.linspace(0.0, 1.0, _GRID_N)
    luts = grid + (luts - grid) * float(strength)
    out = torch.stack([_apply_lut(render[i, ..., :3], luts[i]) for i in range(n)])
    info["gain_mean"] = params[:, :, 0].mean(0).round(3).tolist()
    info["offset_mean"] = params[:, :, 1].mean(0).round(4).tolist()
    return out, info


# --------------------------------------------------------------------------
# Regrain (Mickmumpitz comp/regrain.py, MIT) -- spatial measurement only
# --------------------------------------------------------------------------

_BANDS = 4
_LUMA = (0.299, 0.587, 0.114)


def _grain(shape, sigma, gen, mono_share, device):
    torch = _torch()
    n, h, w = shape
    g = torch.randn((n, 3, h, w), generator=gen, device="cpu") * math.sqrt(1 - mono_share)
    g = g + math.sqrt(mono_share) * torch.randn((n, 1, h, w), generator=gen, device="cpu")
    if sigma > 0.35:
        g = gaussian_blur(g, sigma)
        r = max(1, int(math.ceil(sigma * 3)))
        t = torch.arange(-r, r + 1, dtype=torch.float64)
        k = torch.exp(-(t * t) / (2 * sigma * sigma))
        k = k / k.sum()
        g = g / float(math.sqrt(float((k ** 2).sum()) ** 2))
    return g.to(device)


def _residual(x):
    return x - gaussian_blur(x, 1.0)


def _noise_floor(x, flat_thr=0.03, block=16, pct=20):
    """(1, 3, H, W) -> (BANDS, 3) high-pass std per brightness band (noise floor)
    and the lag-1 correlation of the high-pass on flat pixels (or nan)."""
    import numpy as np
    torch = _torch()
    F = _F()
    lum = (x[:, 0:1] * _LUMA[0] + x[:, 1:2] * _LUMA[1] + x[:, 2:3] * _LUMA[2])
    b = gaussian_blur(lum, 2.0)
    gx = b[..., :, 2:] - b[..., :, :-2]
    gy = b[..., 2:, :] - b[..., :-2, :]
    grad = torch.zeros_like(b)
    grad[..., 1:-1, 1:-1] = torch.sqrt((gx[..., 1:-1, :] * 0.5) ** 2 + (gy[..., :, 1:-1] * 0.5) ** 2) * 4
    flat = (grad < flat_thr).float()
    res = _residual(x)
    bm = F.avg_pool2d(flat, block)
    sq = F.avg_pool2d(res * res * flat, block)
    lm = F.avg_pool2d(lum * flat, block)
    ok = (bm > 0.6)[0, 0]
    std = np.zeros((_BANDS, 3), np.float32)
    have = np.zeros(_BANDS, bool)
    if int(ok.sum()) >= 10:
        var = (sq / bm.clamp_min(1e-6))[0].permute(1, 2, 0)[ok].cpu().numpy()
        L = (lm / bm.clamp_min(1e-6))[0, 0][ok].cpu().numpy()
        band = np.minimum((L * _BANDS).astype(np.int32), _BANDS - 1)
        for k in range(_BANDS):
            sel = band == k
            if sel.sum() >= 10:
                std[k] = np.sqrt(np.maximum(np.percentile(np.maximum(var[sel], 0), pct, axis=0), 0))
                have[k] = True
    idx = np.where(have)[0]
    if len(idx):
        for k in range(_BANDS):
            if not have[k]:
                std[k] = std[idx[np.argmin(np.abs(idx - k))]]
    rr = res[0].mean(0)
    fm = (flat[0, 0, :, :-1] > 0) & (flat[0, 0, :, 1:] > 0)
    rho = float("nan")
    if int(fm.sum()) > 1000:
        xa = rr[:, :-1][fm].cpu().numpy()
        ya = rr[:, 1:][fm].cpu().numpy()
        if xa.std() > 1e-6 and ya.std() > 1e-6:
            rho = float(np.corrcoef(xa, ya)[0, 1])
    return std, rho


_CAL = None


def _calibration():
    """Synthetic grain of known size through the same high-pass: sigma grid,
    lag-1 correlation and high-pass std per unit grain. Fixed seed, cached."""
    global _CAL
    if _CAL is None:
        import numpy as np
        torch = _torch()
        gen = torch.Generator().manual_seed(1234)
        sig = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0, 2.5, 3.0])
        rho, k = np.zeros(len(sig)), np.zeros(len(sig))
        for j, s_ in enumerate(sig):
            g = _grain((1, 256, 256), float(s_), gen, 0.6, "cpu")
            r = _residual(g)[..., 16:-16, 16:-16]
            k[j] = float(r.std())
            m = r[0].mean(0)
            rho[j] = float(np.corrcoef(m[:, :-1].reshape(-1).numpy(), m[:, 1:].reshape(-1).numpy())[0, 1])
        _CAL = (sig, rho, k)
    return _CAL


def regrain(render, plate, *, strength: float = 1.0, grain_size: float = 0.0, mono_share: float = 0.6,
            temporal: int = 9, seed: int = 0, flat_threshold: float = 0.03):
    """Add the grain the render is missing: sqrt(plate^2 - render^2) per band.

    Returns (regrained (N, H, W, 3), info). Same seed -> same grain per frame.
    """
    import numpy as np
    torch = _torch()
    n, H, W = render.shape[:3]
    if tuple(plate.shape[1:3]) != (H, W):
        raise ValueError(f"plate {tuple(plate.shape[1:3])} vs render {(H, W)}: same size needed")
    P = np.zeros((n, _BANDS, 3), np.float32)
    R = np.zeros_like(P)
    RHO = np.full(n, np.nan)
    for i in range(n):
        pi = _nchw(plate[min(i, plate.shape[0] - 1): min(i, plate.shape[0] - 1) + 1, ..., :3])
        P[i], RHO[i] = _noise_floor(pi, flat_threshold)
        R[i], _ = _noise_floor(_nchw(render[i: i + 1, ..., :3]), flat_threshold)
    if temporal > 1 and n > 1:
        k = temporal // 2
        P = np.stack([P[max(0, i - k): i + k + 1].mean(0) for i in range(n)])
        R = np.stack([R[max(0, i - k): i + k + 1].mean(0) for i in range(n)])
    sig_grid, rho_grid, k_grid = _calibration()
    if grain_size > 0:
        sig = float(grain_size)
    else:
        good = RHO[np.isfinite(RHO)]
        order = np.argsort(rho_grid)
        sig = (float(np.clip(np.interp(float(np.median(good)), rho_grid[order], sig_grid[order]), 0.3, 2.0))
               if len(good) else 0.4)
    gain = min(5.0, 1.0 / max(float(np.interp(sig, sig_grid, k_grid)), 1e-6))
    add = np.nan_to_num(np.sqrt(np.clip(P ** 2 - R ** 2, 0, None)) * float(strength) * gain)
    centers = (np.arange(_BANDS) + 0.5) / _BANDS
    out = torch.empty((n, H, W, 3), dtype=torch.float32, device=render.device)
    for i in range(n):
        img = render[i, ..., :3].float()
        lum = img[..., 0] * _LUMA[0] + img[..., 1] * _LUMA[1] + img[..., 2] * _LUMA[2]
        amp = torch.stack([torch.as_tensor(np.interp(lum.cpu().numpy(), centers, add[i][:, c]),
                                           dtype=torch.float32) for c in range(3)], -1).to(img.device)
        gen = torch.Generator().manual_seed(int(seed) * 100003 + i)
        g = _grain((1, H, W), sig, gen, float(mono_share), img.device)[0].permute(1, 2, 0)
        out[i] = (img + g * amp).clamp(0, 1)
    info = {"grain_sigma_px": round(sig, 3), "gain": round(gain, 3),
            "plate_noise_255": round(float(P.mean() * 255), 3),
            "render_noise_255": round(float(R.mean() * 255), 3),
            "added_255": round(float(add.mean() * 255), 3)}
    return out, info


# --------------------------------------------------------------------------
# Tracking crop windows (after cinestyle Spatial Stabilize, MIT, chflame163)
# --------------------------------------------------------------------------

def _fill_series(values):
    """Linear-interpolate None gaps; ends hold the nearest known value."""
    known = [i for i, v in enumerate(values) if v is not None]
    if not known:
        raise ValueError("mask is empty on every frame")
    out = list(values)
    for i in range(len(out)):
        if out[i] is not None:
            continue
        lo = max((k for k in known if k < i), default=None)
        hi = min((k for k in known if k > i), default=None)
        if lo is None:
            out[i] = values[hi]
        elif hi is None:
            out[i] = values[lo]
        else:
            t = (i - lo) / (hi - lo)
            out[i] = values[lo] + (values[hi] - values[lo]) * t
    return [float(v) for v in out]


def _smooth_series(values, window: int):
    """Centred moving average whose first and last values stay exact (the
    correction is spread linearly), as cinestyle's stabilizer does."""
    n = len(values)
    window = max(1, int(window))
    if window <= 1 or n < 3:
        return list(values)
    pre = [0.0]
    for v in values:
        pre.append(pre[-1] + v)
    lr, rr = (window - 1) // 2, window // 2
    res = []
    for i in range(n):
        a, b = max(0, i - lr), min(n, i + rr + 1)
        res.append((pre[b] - pre[a]) / (b - a))
    c0, c1 = values[0] - res[0], values[-1] - res[-1]
    return [v + c0 * (1 - i / (n - 1)) + c1 * (i / (n - 1)) for i, v in enumerate(res)]


def track_windows(mask, *, pad: int = 64, align: int = 32, smooth: int = 9, threshold: float = 0.5):
    """A fixed-size crop window that follows the mask through the clip.

    Translation only (whole pixels): the crop is an exact pixel copy, so the
    paste-back is lossless outside what the model changed. Size = the largest
    per-frame box + ``pad`` per side, rounded up to ``align`` (down if that
    exceeds the frame). The window centre follows the box centre, smoothed
    over ``smooth`` frames, clamped inside the frame. Empty frames take the
    neighbouring centres.

    Returns (crop_w, crop_h, [(x0, y0), ...]) for mask (N, H, W).
    """
    torch = _torch()
    m = mask if mask.dim() == 3 else mask.unsqueeze(0)
    n, H, W = m.shape
    cx, cy, bw, bh = [], [], [], []
    for i in range(n):
        hot = m[i] > threshold
        if not bool(hot.any()):
            cx.append(None)
            cy.append(None)
            continue
        ys = torch.nonzero(hot.any(1)).flatten()
        xs = torch.nonzero(hot.any(0)).flatten()
        x0, x1, y0, y1 = int(xs[0]), int(xs[-1]) + 1, int(ys[0]), int(ys[-1]) + 1
        cx.append((x0 + x1) / 2.0)
        cy.append((y0 + y1) / 2.0)
        bw.append(x1 - x0)
        bh.append(y1 - y0)
    cx = _smooth_series(_fill_series(cx), smooth)
    cy = _smooth_series(_fill_series(cy), smooth)
    a = max(1, int(align))

    def size(span, limit):
        s = int(math.ceil((span + 2 * int(pad)) / a) * a)
        if s > limit:
            s = (limit // a) * a or (limit // 8) * 8 or limit
        return s

    cw, ch = size(max(bw), W), size(max(bh), H)
    offs = []
    for x, y in zip(cx, cy):
        x0 = int(round(x - cw / 2.0))
        y0 = int(round(y - ch / 2.0))
        offs.append((min(max(0, x0), W - cw), min(max(0, y0), H - ch)))
    return cw, ch, offs


def region_offsets(region: dict, n: int):
    """Per-frame (x0, y0) of an ATLAS_CROP_REGION: its ``frames`` list when
    tracked, else the fixed box for every frame."""
    fr = region.get("frames")
    if fr:
        return [(int(fr[min(i, len(fr) - 1)][0]), int(fr[min(i, len(fr) - 1)][1])) for i in range(n)]
    return [(int(region["x0"]), int(region["y0"]))] * n


def gather_crops(x, offs, cw: int, ch: int):
    """Per-frame crops of x (N, H, W[, C]) at offsets -> (N, ch, cw[, C])."""
    torch = _torch()
    n = len(offs)
    src = x[torch.clamp(torch.arange(n, device=x.device), max=x.shape[0] - 1)] if x.shape[0] != n else x
    return torch.stack([src[i, y0:y0 + ch, x0:x0 + cw] for i, (x0, y0) in enumerate(offs)])


def scatter_crops(canvas, crops, offs):
    """Paste per-frame crops into a copy of canvas (N, H, W[, C])."""
    out = canvas.clone()
    ch, cw = crops.shape[1], crops.shape[2]
    for i, (x0, y0) in enumerate(offs):
        out[i, y0:y0 + ch, x0:x0 + cw] = crops[min(i, crops.shape[0] - 1)].to(out.dtype)
    return out


def stabilize_geometry(mask, *, margin_pct: float = 30.0, align: int = 16, smooth: int = 8,
                       blur_sigma: float = 6.0, threshold: float = 0.5):
    """Position AND scale stabilisation of a masked subject (after cinestyle CS Spatial Stabilize, MIT,
    chflame163): the subject keeps one size in every crop frame, so a model working on the crop sees a far,
    small person at the same pixel size as when they are near.

    Per frame the mask box (after a Gaussian pre-blur that ignores stray pixels) gives a centre and an area.
    Anchor = the frame with the largest box that does not touch the frame edge; scale_i = sqrt(anchor area /
    area_i) (frames that touch the edge or are empty take interpolated scales). Centres and scales are smoothed
    over ``smooth`` frames with the first and last values kept exact. The crop is sized from the UNSMOOTHED
    stabilised boxes + one ``align`` and ``margin_pct`` % per side, rounded up to ``align``.

    Returns a JSON-safe dict: crop_w, crop_h, centers [[x, y]] (source pixel centres), scales [s], anchor.
    Crop pixel c maps to source (c - crop_centre) / s + centre (pixel centres, align_corners=False)."""
    torch = _torch()
    m = mask if mask.dim() == 3 else mask.unsqueeze(0)
    n, H, W = m.shape
    mb = gaussian_blur(_nchw(m.float()), float(blur_sigma))[:, 0] if float(blur_sigma) > 0 else m.float()
    obs = []
    for i in range(n):
        hot = mb[i] > threshold
        if not bool(hot.any()):
            hot = m[i] > threshold      # a subject smaller than the blur: the blur drops strays, not the subject
        if not bool(hot.any()):
            obs.append(None)
            continue
        ys = torch.nonzero(hot.any(1)).flatten()
        xs = torch.nonzero(hot.any(0)).flatten()
        x0, x1, y0, y1 = int(xs[0]), int(xs[-1]), int(ys[0]), int(ys[-1])
        edge = x0 == 0 or y0 == 0 or x1 == W - 1 or y1 == H - 1
        obs.append({"cx": (x0 + x1) / 2.0, "cy": (y0 + y1) / 2.0, "w": x1 - x0 + 1, "h": y1 - y0 + 1,
                    "area": float((x1 - x0 + 1) * (y1 - y0 + 1)), "edge": edge})
    seen = [o for o in obs if o is not None]
    if not seen:
        raise ValueError("stabilize: every mask frame is empty")
    valid = [(i, o) for i, o in enumerate(obs) if o is not None and not o["edge"]] or             [(i, o) for i, o in enumerate(obs) if o is not None]
    anchor, ao = max(valid, key=lambda p: p[1]["area"])
    cx = _fill_series([o["cx"] if o else None for o in obs])
    cy = _fill_series([o["cy"] if o else None for o in obs])
    raw = _fill_series([math.sqrt(ao["area"] / o["area"]) if o and not o["edge"] else None for o in obs])
    a = max(1, int(align))
    mw = max(o["w"] * raw[i] for i, o in enumerate(obs) if o)
    mh = max(o["h"] * raw[i] for i, o in enumerate(obs) if o)
    k = max(0.0, float(margin_pct)) / 100.0
    cw = int(math.ceil((mw + 2 * a + 2 * mw * k) / a) * a)
    ch = int(math.ceil((mh + 2 * a + 2 * mh * k) / a) * a)
    cx, cy = _smooth_series(cx, smooth), _smooth_series(cy, smooth)
    sc = _smooth_series(raw, smooth)
    # Smoothing lags a fast subject, and the lag is magnified by the scale (a far runner at 5x): clamp each frame so
    # its real box stays inside the crop (3 px inset: bilinear edge pixels + the blurred box). cinestyle does not do this; without it the subject's edge
    # leaves the crop on the frames where they accelerate.
    for i, o in enumerate(obs):
        if o is None:
            continue
        sc[i] = min(sc[i], (cw - 6) / (o["w"] + 2), (ch - 6) / (o["h"] + 2))
        sx = max(0.0, ((cw - 6) / 2.0 - (o["w"] + 2) * sc[i] / 2.0) / sc[i])
        sy = max(0.0, ((ch - 6) / 2.0 - (o["h"] + 2) * sc[i] / 2.0) / sc[i])
        cx[i] = min(max(cx[i], o["cx"] - sx), o["cx"] + sx)
        cy[i] = min(max(cy[i], o["cy"] - sy), o["cy"] + sy)
    return {"crop_w": cw, "crop_h": ch, "centers": [[float(x), float(y)] for x, y in zip(cx, cy)],
            "scales": [float(v) for v in sc], "anchor": int(anchor), "width": int(W), "height": int(H)}


def _stab_grid(geo, i, out_h, out_w, src_h, src_w, inverse, device):
    """grid_sample grid for frame i: forward (crop pixels -> source) or inverse (source pixels -> crop)."""
    torch = _torch()
    s = float(geo["scales"][i])
    x, y = geo["centers"][i]
    ccx, ccy = (geo["crop_w"] - 1) * 0.5, (geo["crop_h"] - 1) * 0.5
    ty, tx = torch.meshgrid(torch.arange(out_h, device=device, dtype=torch.float32),
                            torch.arange(out_w, device=device, dtype=torch.float32), indexing="ij")
    if inverse:
        px, py = (tx - x) * s + ccx, (ty - y) * s + ccy
    else:
        px, py = (tx - ccx) / s + x, (ty - ccy) / s + y
    gx = (px + 0.5) / src_w * 2 - 1
    gy = (py + 0.5) / src_h * 2 - 1
    return torch.stack([gx, gy], -1).unsqueeze(0)


def stabilize_gather(x, geo, *, padding: str = "border"):
    """Stabilised crops (N, crop_h, crop_w[, C]) of x (N, H, W[, C]) by ``stabilize_geometry``. Bilinear; outside
    the source: edge pixels repeated for images (the model sees no black bars), zeros for masks."""
    torch = _torch()
    F = _F()
    n = len(geo["scales"])
    src = x[torch.clamp(torch.arange(n, device=x.device), max=x.shape[0] - 1)] if x.shape[0] != n else x
    chan = src.dim() == 4
    t = src.float().permute(0, 3, 1, 2) if chan else src.float().unsqueeze(1)
    H, W = t.shape[-2:]
    pad = padding if chan else "zeros"
    out = torch.cat([F.grid_sample(t[i:i + 1], _stab_grid(geo, i, geo["crop_h"], geo["crop_w"], H, W, False, t.device),
                                   mode="bilinear", padding_mode=pad, align_corners=False) for i in range(n)])
    out = out.permute(0, 2, 3, 1) if chan else out[:, 0]
    return out.to(x.dtype)


def stabilize_scatter(crop, alpha, geo, H: int, W: int):
    """Inverse of ``stabilize_gather``: crops (N, ch, cw, C) + alpha (N, ch, cw) back to source frames.
    Returns (rgb (N, H, W, C) un-premultiplied where alpha > 0, alpha (N, H, W)); alpha is 0 outside the crop."""
    torch = _torch()
    F = _F()
    n = crop.shape[0]
    a = alpha.float().clamp(0, 1)
    pre = torch.cat([crop.float().permute(0, 3, 1, 2) * a.unsqueeze(1), a.unsqueeze(1)], 1)
    ch, cw = pre.shape[-2:]
    out = torch.cat([F.grid_sample(pre[i:i + 1], _stab_grid(geo, i, H, W, ch, cw, True, pre.device),
                                   mode="bilinear", padding_mode="zeros", align_corners=False) for i in range(n)])
    al = out[:, -1].clamp(0, 1)
    rgb = out[:, :-1] / al.unsqueeze(1).clamp(min=1e-6)
    return rgb.permute(0, 2, 3, 1).clamp(0, 1), al


# --------------------------------------------------------------------------
# Bounding boxes
# --------------------------------------------------------------------------

def mask_bbox(mask, threshold: float = 0.004, mode: str = "union"):
    """Bounding box (x0, y0, x1, y1), exclusive ends, of mask > threshold.

    mode "union" over all frames, "first" frame 0 only. None when empty.
    """
    torch = _torch()
    m = mask if mask.dim() == 3 else mask.unsqueeze(0)
    hot = (m[:1] if mode == "first" else m) > threshold
    hot = hot.any(0)
    if not bool(hot.any()):
        return None
    ys = torch.nonzero(hot.any(1)).flatten()
    xs = torch.nonzero(hot.any(0)).flatten()
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


# --------------------------------------------------------------------------
# Track summary (SAM3 video tracks -> who is where, for picking people)
# --------------------------------------------------------------------------

TRACKS_SCHEMA = "atlas.tracks/1"


def track_summary(masks, height: int, width: int, min_frames: int = 1) -> dict:
    """Per-track presence and boxes from boolean track masks.

    masks: array-like bool (N frames, K tracks, Hm, Wm) at the tracker's mask size.
    Boxes are scaled to the plate (height x width), [x0, y0, x1, y1) exclusive, per frame the track is
    present. Tracks present in fewer than ``min_frames`` frames are left out (ids keep their index).
    """
    import numpy as np
    m = np.asarray(masks, dtype=bool)
    if m.ndim != 4:
        raise ValueError(f"masks must be (N, K, H, W), got {m.shape}")
    n, k, hm, wm = m.shape
    sx, sy = width / float(wm), height / float(hm)
    tracks = []
    for t in range(k):
        boxes = {}
        for f in range(n):
            hot = m[f, t]
            if not hot.any():
                continue
            ys = np.flatnonzero(hot.any(1))
            xs = np.flatnonzero(hot.any(0))
            boxes[f] = [int(xs[0] * sx), int(ys[0] * sy),
                        min(width, int(np.ceil((xs[-1] + 1) * sx))), min(height, int(np.ceil((ys[-1] + 1) * sy)))]
        if len(boxes) < max(1, int(min_frames)):
            continue
        heights = [b[3] - b[1] for b in boxes.values()]
        fs = sorted(boxes)
        tracks.append({"id": t, "first": fs[0], "last": fs[-1], "frames": len(fs),
                       "max_height_px": int(max(heights)), "median_height_px": int(np.median(heights)),
                       "boxes": {str(f): boxes[f] for f in fs}})
    return {"schema": TRACKS_SCHEMA, "origin": "top-left, pixels, [x0, y0, x1, y1) exclusive ends, frame index from 0",
            "format": [int(width), int(height)], "n_frames": int(n), "tracks": tracks}
