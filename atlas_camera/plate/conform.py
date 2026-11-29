"""Conform an AI movie back onto the real plate it was made from: the ground warp.

An AI movie made from a real plate (a video-to-video edit, a crowd swap, an image-to-video from one of its frames)
lives in that plate's world, but its camera drifts a little from the real one. Each AI frame i is warped onto its
real twin (plate frame anchor + i) by a homography fitted on static ground only: what the AI added is not in the
plate, so its matches never agree and drop out (or are masked out). Live 11-29: a real control 0.19 px, an AI
edit of a beach plate 0.47 px.

Not here: a camera mode (posing AI frames that left the plate's moment against a real solve's 3D world) needs a
matchmove solve of the plate.

Pictures are BGR uint8 numpy arrays here; the ComfyUI nodes convert.
"""
from __future__ import annotations

import numpy as np

MIN_WARP_MATCHES = 12      # fewer kept matches than this: no warp, never a guess
WARP_RANSAC_PX = 1.5       # MAGSAC threshold
WARP_INLIERS = 40          # a warp is good with at least this many agreeing matches ...
WARP_PX = 1.5              # ... at no more than this median residual (pixels of the proxy)
MASK_GROW_PX = 8           # masks of what the AI added are grown by this before matches inside are dropped
MIN_ANCHOR_MATCHES = 60    # fewer verified matches on AI frame 0's best plate frame: the movie is not from this plate
ANCHOR_STEP = 2            # the anchor search reads every 2nd plate frame, then looks ANCHOR_RADIUS either side
ANCHOR_RADIUS = 2


# ------------------------------------------------------------------------------------------- matching
def gray(img: np.ndarray) -> np.ndarray:
    import cv2
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def proxy(img: np.ndarray, width: int) -> np.ndarray:
    import cv2
    h, w = img.shape[:2]
    if w == width:
        return img
    return cv2.resize(img, (int(width), max(2, int(round(h * width / w)))), interpolation=cv2.INTER_AREA)


def sift(g: np.ndarray, n: int = 4096):
    import cv2
    det = cv2.SIFT_create(nfeatures=n)
    kps, desc = det.detectAndCompute(g, None)
    xy = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
    return xy, (desc if desc is not None else np.zeros((0, 128), np.float32))


def match(desc_a, desc_b, ratio: float = 0.8) -> np.ndarray:
    """Mutual nearest neighbours passing Lowe's ratio: (M, 2) index pairs."""
    import cv2
    if len(desc_a) < 2 or len(desc_b) < 2:
        return np.zeros((0, 2), np.int64)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(desc_a, desc_b, k=2)
    ba = {m.queryIdx: m.trainIdx for m in bf.match(desc_b, desc_a)}
    out = [(m.queryIdx, m.trainIdx) for m, n2 in (p for p in ab if len(p) == 2)
           if m.distance < ratio * n2.distance and ba.get(m.trainIdx) == m.queryIdx]
    return np.array(out, np.int64).reshape(-1, 2)


def verified(xy_a, xy_b, pairs) -> np.ndarray:
    """Pairs that agree with one fundamental matrix (MAGSAC)."""
    import cv2
    if len(pairs) < 8:
        return pairs[:0]
    try:
        _F, mask = cv2.findFundamentalMat(xy_a[pairs[:, 0]], xy_b[pairs[:, 1]], cv2.USAC_MAGSAC, 2.0, 0.999)
    except cv2.error:
        return pairs[:0]
    return pairs[mask.ravel().astype(bool)] if mask is not None else pairs[:0]


# ------------------------------------------------------------------------------------------- the warp
def fit_frame_warp(ai_xy: np.ndarray, real_xy: np.ndarray, keep: np.ndarray | None = None) -> dict | None:
    """Homography taking AI pixels to real pixels, fitted on the kept matches (static ground). None when there are
    too few kept matches or no fit. Residuals are measured on the inliers."""
    import cv2
    a = np.asarray(ai_xy, np.float64).reshape(-1, 2)
    b = np.asarray(real_xy, np.float64).reshape(-1, 2)
    if keep is not None:
        k = np.asarray(keep, bool).reshape(-1)
        a, b = a[k], b[k]
    if len(a) < MIN_WARP_MATCHES:
        return None
    try:
        H, inl = cv2.findHomography(a, b, cv2.USAC_MAGSAC, WARP_RANSAC_PX, maxIters=5000, confidence=0.999)
    except cv2.error:
        return None
    if H is None or inl is None:
        return None
    inl = inl.ravel().astype(bool)
    if inl.sum() < MIN_WARP_MATCHES:
        return None
    p = cv2.perspectiveTransform(a[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(p - b[inl], axis=1)
    return {"H": (H / H[2, 2]).tolist(), "inliers": int(inl.sum()), "matches": int(len(a)),
            "median_px": float(np.median(err)), "p90_px": float(np.percentile(err, 90))}


def good_warp(w: dict | None) -> bool:
    return w is not None and w["inliers"] >= WARP_INLIERS and w["median_px"] <= WARP_PX


def static_keep(xy: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Which matches are not inside the mask of what the AI added (grown MASK_GROW_PX). mask: 0-1, same size as
    the picture the points are in."""
    import cv2
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    keep = np.ones(len(xy), bool)
    if mask is None:
        return keep
    m = (np.asarray(mask, np.float32) > 0.5).astype(np.uint8)
    k = 2 * MASK_GROW_PX + 1
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    h, w = m.shape
    xi = np.clip(np.round(xy[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(xy[:, 1]).astype(int), 0, h - 1)
    return keep & (m[yi, xi] == 0)


def full_res_warp(H, *, ai_proxy: tuple[int, int], ai_full: tuple[int, int], real_proxy: tuple[int, int],
                  real_full: tuple[int, int]) -> list:
    """A warp fitted between proxies (AI proxy px -> real proxy px) for full-size pictures: S_real H S_ai^-1, each
    side scaled by its own size (the AI movie and the plate need not share a size or an aspect)."""
    Sa = np.diag([ai_full[0] / ai_proxy[0], ai_full[1] / ai_proxy[1], 1.0])
    Sr = np.diag([real_full[0] / real_proxy[0], real_full[1] / real_proxy[1], 1.0])
    G = Sr @ np.asarray(H, np.float64) @ np.linalg.inv(Sa)
    return (G / G[2, 2]).tolist()


def warp_image(img: np.ndarray, H, size: tuple[int, int], interpolation=None) -> np.ndarray:
    """img warped by H into an image of size (width, height); outside the AI frame stays black."""
    import cv2
    return cv2.warpPerspective(img, np.asarray(H, np.float64), (int(size[0]), int(size[1])),
                               flags=cv2.INTER_LANCZOS4 if interpolation is None else interpolation,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ------------------------------------------------------------------------------------------- the anchor
def find_anchor(ai0: np.ndarray, plate: list, step: int = ANCHOR_STEP, radius: int = ANCHOR_RADIUS) -> dict:
    """The plate frame AI frame 0 was made from. Coarse: verified matches on every step-th plate frame. Fine: within
    radius of the best, scored by homography inliers (neighbouring frames of a moving camera match almost as well,
    but only the same moment fits one warp everywhere). ValueError when the movie is not from this plate."""
    a_xy, a_d = sift(gray(ai0))
    feats = {}

    def feat(f):
        if f not in feats:
            feats[f] = sift(gray(plate[f]))
        return feats[f]
    best_n, best_f = -1, 0
    for f in range(0, len(plate), max(1, int(step))):
        r_xy, r_d = feat(f)
        n = len(verified(a_xy, r_xy, match(a_d, r_d)))
        if n > best_n:
            best_n, best_f = n, f
    if best_n < MIN_ANCHOR_MATCHES:
        raise ValueError(f"no plate frame matches AI frame 0 (best {best_n} verified matches at plate frame "
                         f"{best_f}, {MIN_ANCHOR_MATCHES} needed): is this the plate the movie was made from?")
    fine_n, fine_f = -1, best_f
    for f in sorted(range(best_f - radius, best_f + radius + 1), key=lambda g: abs(g - best_f)):
        if not 0 <= f < len(plate):
            continue
        r_xy, r_d = feat(f)
        pairs = match(a_d, r_d)
        w = fit_frame_warp(a_xy[pairs[:, 0]], r_xy[pairs[:, 1]]) if len(pairs) else None
        n = w["inliers"] if w else 0
        if n > fine_n:
            fine_n, fine_f = n, f
    return {"plate_frame": int(fine_f), "verified_matches": int(best_n), "inliers": int(max(fine_n, 0))}


# ------------------------------------------------------------------------------------------- the movie
def match_movie(ai: list, plate: list, *, anchor: int = -1, proxy_width: int = 1280, masks: list | None = None,
                log=print) -> dict:
    """Fit every AI frame's warp onto its plate twin. ai / plate: BGR pictures (any size each; matched at
    proxy_width). anchor: the plate frame of AI frame 0, -1 to search. masks: per AI frame 0-1 masks of what the AI
    added (at the AI picture's size), or None. Returns the CONFORM_WARPS record."""
    if not ai or not plate:
        raise ValueError("needs AI frames and plate frames")
    ai_p = [proxy(a, proxy_width) for a in ai]
    pl_p = [proxy(p, proxy_width) for p in plate]
    if anchor is None or int(anchor) < 0:
        found = find_anchor(ai_p[0], pl_p)
        anchor = found["plate_frame"]
        log(f"conform: AI frame 0 is plate frame {anchor} ({found['verified_matches']} verified matches)")
    else:
        found = {"plate_frame": int(anchor), "given": True}
    anchor = int(anchor)
    rows = []
    for i, a in enumerate(ai_p):
        twin = anchor + i
        row = {"ai_frame": i, "twin_frame": twin if 0 <= twin < len(pl_p) else None, "warp": None}
        if row["twin_frame"] is not None:
            a_xy, a_d = sift(gray(a))
            r_xy, r_d = sift(gray(pl_p[twin]))
            pairs = match(a_d, r_d)
            if len(pairs):
                xa, xr = a_xy[pairs[:, 0]], r_xy[pairs[:, 1]]
                keep = None
                if masks is not None and i < len(masks) and masks[i] is not None:
                    keep = static_keep(xa, proxy(np.asarray(masks[i], np.float32), proxy_width))
                row["warp"] = fit_frame_warp(xa, xr, keep)
        row["good"] = good_warp(row["warp"])
        rows.append(row)
    n_good = sum(r["good"] for r in rows)
    px = [r["warp"]["median_px"] for r in rows if r["good"]]
    summary = (f"{n_good} of {len(rows)} AI frames warped onto the plate (from plate frame {anchor})"
               + (f", median {float(np.median(px)):.2f} px" if px else ""))
    log(f"conform: {summary}")
    return {"anchor": found, "ai_proxy": [int(ai_p[0].shape[1]), int(ai_p[0].shape[0])],
            "real_proxy": [int(pl_p[0].shape[1]), int(pl_p[0].shape[0])], "frames": rows, "summary": summary}


def frame_warp(warps: dict, i: int) -> tuple[list | None, str]:
    """(H at proxy size, how) for AI frame i: its own good warp ("own"), else the nearest earlier good one, else the
    nearest later one ("held"), None when the movie has no good warp at all."""
    rows = warps["frames"]
    if 0 <= i < len(rows) and rows[i]["good"]:
        return rows[i]["warp"]["H"], "own"
    good = [r["ai_frame"] for r in rows if r["good"]]
    if not good:
        return None, "none"
    k = max((g for g in good if g <= i), default=min(good))
    return rows[k]["warp"]["H"], "held"


def twin_index(warps: dict, i: int, n_plate: int) -> int:
    """The plate frame beside AI frame i (clamped into the plate)."""
    a = int(warps["anchor"]["plate_frame"])
    return int(min(max(a + i, 0), n_plate - 1))
