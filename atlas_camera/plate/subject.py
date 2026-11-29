"""The subject stage of the conform: an AI-changed person (body and face) warped back onto the real actor.

After the ground warp, every AI frame sits in the real plate's frame, beside its real twin. A pose detector (DWPose,
133 whole-body points: 23 body and feet, 68 face, 42 hands) finds the same points on the actor and on the AI person.
Each frame's AI person is moved, scaled and turned onto the actor (a similarity on body and face points), then
bent by a thin-plate spline that pins every point onto the actor's. The warp is held at zero outside the person,
so the ground conform is untouched. Points are smoothed over time before the fit.

Every warped result is detected again and scored against the actor, before and after. A frame whose warp would
make it worse keeps the ground-only picture ("kept"). Probe 29 Nov: faces 8-10 px -> about 1 px, bodies 7-15 px
-> about 4 px, scored on held-out points.

Maps are displacement fields D (H, W, 2): the result at pixel p samples the ground-warped AI picture at p + D(p).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

GROUPS = {"body": list(range(0, 23)), "face": list(range(23, 91)), "hands": list(range(91, 133))}
KP_MIN = 0.45            # a point counts when the detector's score is at least this on both pictures
SMOOTH_SIGMA = 1.5       # frames: the points are smoothed over time before the fit (no jitter from the detector)
MIN_POINTS = 6           # fewer agreeing points than this: no subject warp for the frame
REGION_PAD = 0.25        # the warp reaches this share of the person's height past their points, then fades to zero
TPS_SMOOTHING = 2.0      # thin-plate spline smoothing: the warp bends to the points without folding
BOX_PAD = 0.2            # a person box is grown by this share each side before the detector reads it


# ------------------------------------------------------------------------------------------------ points
def smooth_track(K: np.ndarray, S: np.ndarray, sigma: float = SMOOTH_SIGMA) -> tuple[np.ndarray, np.ndarray]:
    """Score-weighted gaussian over time for each point. K (T, 133, 2), S (T, 133). A frame where a point was not
    seen (score 0) takes it from its neighbours."""
    from scipy.ndimage import gaussian_filter1d
    K = np.asarray(K, np.float64); S = np.asarray(S, np.float64)
    if len(K) < 2:
        return K.copy(), S.copy()
    w = S[..., None]
    num = gaussian_filter1d(K * w, sigma, axis=0, mode="nearest")
    den = gaussian_filter1d(w, sigma, axis=0, mode="nearest")
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), K)
    return out, gaussian_filter1d(S, sigma, axis=0, mode="nearest")


def _agree(sr, sa, groups=("body", "face", "hands")) -> np.ndarray:
    return np.array([i for g in groups for i in GROUPS[g] if sr[i] > KP_MIN and sa[i] > KP_MIN], int)


def group_err(kr, sr, ko, so) -> dict:
    """Median distance (px) between the actor's points and the result's, per group; None with fewer than 3."""
    out = {}
    for g, idx in GROUPS.items():
        ok = [i for i in idx if sr[i] > KP_MIN and so[i] > KP_MIN]
        out[g] = float(np.median(np.linalg.norm(np.asarray(kr)[ok] - np.asarray(ko)[ok], axis=1))) if len(ok) >= 3 else None
    return out


def _score(e: dict) -> float | None:
    v = [e[g] for g in ("body", "face") if e.get(g) is not None]
    return float(np.mean(v)) if v else None


# ------------------------------------------------------------------------------------------------ the warp
def _similarity(ka, kr) -> np.ndarray:
    import cv2
    M, _ = cv2.estimateAffinePartial2D(np.asarray(ka, np.float32), np.asarray(kr, np.float32), method=cv2.RANSAC,
                                       ransacReprojThreshold=4.0)
    return np.asarray(M, np.float64) if M is not None else np.array([[1.0, 0, 0], [0, 1.0, 0]])


def _inv(M) -> np.ndarray:
    return np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]


def _affine(M, x, y):
    return M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]


def region_weight(points: np.ndarray, shape, pad: float = REGION_PAD) -> np.ndarray:
    """1 over the person (the hull of their points, grown by pad x their height), fading to 0 outside."""
    import cv2
    H, W = shape[:2]
    pts = np.asarray(points, np.float64)
    height = max(float(np.ptp(pts[:, 1])), float(np.ptp(pts[:, 0])), 8.0)
    grow = max(2, int(round(pad * height)))
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    k = 2 * (grow // 2) + 1
    w = cv2.GaussianBlur(m.astype(np.float32), (k, k), 0) * m      # fades inside the grown hull, zero outside it
    return np.clip(w, 0.0, 1.0)


def subject_map(kr, sr, ka, sa, shape, *, step: int = 8) -> np.ndarray | None:
    """The displacement field (H, W, 2) that pins the AI person's points (ka) onto the actor's (kr), or None with
    fewer than MIN_POINTS agreeing points. Similarity on body + face, then a thin-plate spline on every agreeing
    point, held at zero outside the person."""
    import cv2
    from scipy.interpolate import RBFInterpolator
    H, W = shape[:2]
    kr = np.asarray(kr, np.float64); ka = np.asarray(ka, np.float64)
    fit = _agree(sr, sa, ("body", "face"))
    ok = _agree(sr, sa)
    if len(ok) < MIN_POINTS or len(fit) < 3:
        return None
    M = _similarity(ka[fit], kr[fit])
    Si = _inv(M)
    ka1 = np.stack(_affine(M, ka[ok, 0], ka[ok, 1]), 1)
    weight = region_weight(np.vstack([kr[ok], ka1]), (H, W))
    # thin-plate spline on what the similarity left, pinned to zero away from the person and on the frame edge
    far = weight[::24, ::24] <= 0.0
    ys, xs = np.nonzero(far)
    anchors = np.stack([xs * 24, ys * 24], 1).astype(np.float64)
    edge = np.array([(x, 0) for x in range(0, W, 40)] + [(x, H - 1) for x in range(0, W, 40)]
                    + [(0, y) for y in range(0, H, 40)] + [(W - 1, y) for y in range(0, H, 40)], np.float64)
    P = np.vstack([kr[ok], anchors, edge])
    Dk = np.vstack([ka1 - kr[ok], np.zeros((len(anchors) + len(edge), 2))])
    P, keep = np.unique(np.round(P, 3), axis=0, return_index=True)
    rbf = RBFInterpolator(P, Dk[keep], kernel="thin_plate_spline", smoothing=TPS_SMOOTHING)
    gy, gx = np.mgrid[0:H + step:step, 0:W + step:step]
    d = rbf(np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)).reshape(gx.shape + (2,))
    # the coarse grid spans 0..(n-1)*step; resize it so its nodes land on those pixels
    gw, gh = (gx.shape[1] - 1) * step + 1, (gx.shape[0] - 1) * step + 1
    dx = cv2.resize(d[..., 0].astype(np.float32), (gw, gh), interpolation=cv2.INTER_LINEAR)[:H, :W]
    dy = cv2.resize(d[..., 1].astype(np.float32), (gw, gh), interpolation=cv2.INTER_LINEAR)[:H, :W]
    ys_, xs_ = np.mgrid[0:H, 0:W].astype(np.float32)
    sx, sy = _affine(Si, xs_ + dx, ys_ + dy)
    return np.dstack([(sx - xs_) * weight, (sy - ys_) * weight]).astype(np.float32)


def apply_map(img: np.ndarray, D: np.ndarray) -> np.ndarray:
    """img resampled through D. A map made at another size is scaled to img's (positions and lengths both)."""
    import cv2
    H, W = img.shape[:2]
    if D.shape[:2] != (H, W):
        fx, fy = W / D.shape[1], H / D.shape[0]
        D = np.dstack([cv2.resize(D[..., 0], (W, H)) * fx, cv2.resize(D[..., 1], (W, H)) * fy])
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    return cv2.remap(img, (xs + D[..., 0]).astype(np.float32), (ys + D[..., 1]).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


MATTE_DIFF = 18          # 8-bit: where the ground-warped AI picture differs from the real one by more than this, inside
                         # the person's reach, is the person (the AI's or the actor's); the rest is background


def person_matte(ai: np.ndarray, real: np.ndarray, kr, sr, ka, sa) -> np.ndarray:
    """(H, W, 2) uint8 mattes, 0-255: [..., 0] everything the AI changed around the person (the AI person and the
    actor's ghost; filled from the real plate), [..., 1] the AI person alone (the side of it nearer the AI's points;
    the only part warped). The background in the person's reach is in neither, so it never bends (live 11-29: the
    road and a lane line bent around the moved person)."""
    import cv2
    ok = _agree(sr, sa)
    if len(ok) < 3:
        return np.zeros(ai.shape[:2] + (2,), np.uint8)
    reach = region_weight(np.vstack([np.asarray(kr)[ok], np.asarray(ka)[ok]]), ai.shape) > 0
    a = cv2.GaussianBlur(ai, (5, 5), 0).astype(np.int16)
    r = cv2.GaussianBlur(real, (5, 5), 0).astype(np.int16)
    diff = (np.abs(a - r).max(axis=2) > MATTE_DIFF) & reach
    m = diff.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    near = []
    for K in (np.asarray(ka)[ok], np.asarray(kr)[ok]):
        hull = np.zeros(ai.shape[:2], np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.round(K).astype(np.int32)), 1)
        near.append(cv2.distanceTransform(1 - hull, cv2.DIST_L2, 3))
    mine = np.where(near[0] <= near[1], m, 0).astype(np.uint8)
    return np.dstack([cv2.GaussianBlur(m, (5, 5), 0), cv2.GaussianBlur(mine, (5, 5), 0)])


def compose(ai: np.ndarray, D: np.ndarray, M: np.ndarray, real: np.ndarray) -> np.ndarray:
    """The AI person moved by D onto the actor, over a base where the person used to be filled from the real plate
    and everything else left as the ground-warped AI picture. D and M may be of another size than ai (scaled)."""
    import cv2
    H, W = ai.shape[:2]
    if M.shape[:2] != (H, W):
        M = cv2.resize(M, (W, H), interpolation=cv2.INTER_LINEAR)
    if real.shape[:2] != (H, W):
        real = cv2.resize(real, (W, H), interpolation=cv2.INTER_LINEAR)
    warped = apply_map(ai, D)
    mw = apply_map(np.ascontiguousarray(M[..., 1]), D).astype(np.float32)[..., None] / 255.0
    mo = M[..., 0].astype(np.float32)[..., None] / 255.0
    base = mo * real.astype(np.float32) + (1 - mo) * ai.astype(np.float32)
    return np.clip(mw * warped.astype(np.float32) + (1 - mw) * base + 0.5, 0, 255).astype(np.uint8)


def stmap(D: np.ndarray) -> np.ndarray:
    """D as an ST map (H, W, 2): s, t of the pixel each output pixel samples, 0-1, t up (Nuke / Natron STMap)."""
    H, W = D.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.dstack([(xs + D[..., 0] + 0.5) / W, 1.0 - (ys + D[..., 1] + 0.5) / H]).astype(np.float32)


# ------------------------------------------------------------------------------------------------ who and where
MIN_CHANGE = 2.0         # 8-bit mean difference: a person box changed less than this was not changed by the AI


def _change(real: np.ndarray, ai: np.ndarray, b) -> float:
    x0, y0, x1, y1 = (int(round(v)) for v in b)
    x0, y0 = max(0, x0), max(0, y0)
    if x1 <= x0 or y1 <= y0:
        return -1.0
    return float(np.abs(real[y0:y1, x0:x1].astype(np.float32) - ai[y0:y1, x0:x1].astype(np.float32)).mean())


def pick_subject(real: np.ndarray, ai: np.ndarray, boxes: list) -> int | None:
    """The person box the AI changed most (mean difference between the real and ground-warped AI pictures)."""
    best, at = -1.0, None
    for n, b in enumerate(boxes):
        d = _change(real, ai, b)
        if d > best:
            best, at = d, n
    return at


def _pick_over_frames(frames: list[dict], find_people, samples: int = 12) -> tuple[int, list, float]:
    """(frame index, box, change) of the person the AI changed most over the shot (live 11-29: on frame 0 the AI had
    changed nobody yet, and the pick was arbitrary). Looks at up to `samples` frames spread over the shot."""
    step = max(1, len(frames) // samples)
    best = (0, None, -1.0)
    for t in range(0, len(frames), step):
        r, a = _pic(frames[t]["real"]), _pic(frames[t]["ai"])
        for b in list(find_people(r) or []):
            d = _change(r, a, b)
            if d > best[2]:
                best = (t, [float(v) for v in b], d)
    return best


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def _grow(box, shape, pad=BOX_PAD) -> list:
    H, W = shape[:2]
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    return [max(0.0, x0 - pad * w), max(0.0, y0 - pad * h), min(W - 1.0, x1 + pad * w), min(H - 1.0, y1 + pad * h)]


BOX_MIN_POINTS = 8        # the person box follows the actor's points only when at least this many were seen
BOX_MIN_SHARE = 0.4      # ... and never shrinks below this share of the last box's size in one frame


def _points_box(k, s, last) -> list | None:
    """The actor's points' box, or None when too few were seen or it would collapse (live 11-29: 3 stray points
    shrank the box to 5 px and lost the person)."""
    seen = s > KP_MIN
    if seen.sum() < BOX_MIN_POINTS:
        return None
    p = k[seen]
    b = [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]
    if (b[2] - b[0]) < BOX_MIN_SHARE * (last[2] - last[0]) or (b[3] - b[1]) < BOX_MIN_SHARE * (last[3] - last[1]):
        return None
    return b


# ------------------------------------------------------------------------------------------------ the stage
def subject_stage(frames: list[dict], detect, *, find_people=None, box=None, log=print) -> dict:
    """frames: [{"ai_frame", "real": BGR twin, "ai": BGR ground-warped AI, same size; arrays or files}] in order. detect(img, box) ->
    (points (133, 2), scores (133,)); find_people(img) -> [boxes] (used to pick the person when no box is given,
    and to follow them). Returns {"box": the first frame's box, "rows": per frame {ai_frame, verdict
    (warped | kept | none), points, before, after}, "maps": {ai_frame: D} and "mattes": {ai_frame: M} for warped
    frames (the result is compose(ai, D, M, real)), "summary"}."""
    if not frames:
        return {"box": box, "rows": [], "maps": {}, "mattes": {}, "summary": _summary([])}
    shape = _pic(frames[0]["real"]).shape
    t0 = 0
    if box is None:
        if find_people is None:
            raise ValueError("no person detector to pick the subject with: give the subject's box")
        t0, box, change = _pick_over_frames(frames, find_people)
        if box is None:
            raise ValueError("no person found on any frame with a real twin: give the subject's box")
        if change < MIN_CHANGE:
            raise ValueError("the AI changed nobody the person detector found (every person matches the real plate): "
                             "nothing to pin back; give the subject's box if the change is subtle")
        log(f"subject: picked the person the AI changed most (frame {frames[t0]['ai_frame']}), "
            f"box {[int(v) for v in box]}")
    box = [float(v) for v in box]
    # follow the person forwards from t0, then backwards from it
    T = len(frames)
    looks: list = [None] * T
    KR, SR, KA, SA = [None] * T, [None] * T, [None] * T, [None] * T
    for order in (range(t0, T), range(t0 - 1, -1, -1)):
        cur = list(box)
        for n, t in enumerate(order):
            real, ai = _pic(frames[t]["real"]), _pic(frames[t]["ai"])
            if find_people is not None and (n or t != t0):          # the person detector's box, while it overlaps
                cands = list(find_people(real) or [])
                if cands:
                    best = max(cands, key=lambda b: _iou(b, cur))
                    if _iou(best, cur) > 0.1:
                        cur = [float(v) for v in best]
            look = _grow(cur, shape)
            k, s_ = detect(real, look)
            KR[t], SR[t] = np.asarray(k, float), np.asarray(s_, float)
            k2, s2 = detect(ai, look)
            KA[t], SA[t] = np.asarray(k2, float), np.asarray(s2, float)
            looks[t] = look
            nb = _points_box(KR[t], SR[t], cur)
            if nb is not None and find_people is None:          # no person detector: follow the points
                cur = nb
    boxes = looks
    KR, SR, KA, SA = map(np.array, (KR, SR, KA, SA))
    kr_s, sr_s = smooth_track(KR, SR)
    ka_s, sa_s = smooth_track(KA, SA)

    rows, maps, mattes = [], {}, {}
    for t, fr in enumerate(frames):
        before = group_err(KR[t], SR[t], KA[t], SA[t])
        D = subject_map(kr_s[t], sr_s[t], ka_s[t], sa_s[t], shape)
        row = {"ai_frame": int(fr["ai_frame"]), "points": int(len(_agree(SR[t], SA[t]))), "before": before,
               "box": [round(float(v), 1) for v in boxes[t]]}
        if D is None:
            rows.append({**row, "verdict": "none", "after": before})
            continue
        ai, real = _pic(fr["ai"]), _pic(fr["real"])
        M = person_matte(ai, real, kr_s[t], sr_s[t], ka_s[t], sa_s[t])
        out = compose(ai, D, M, real)
        ko, so = detect(out, boxes[t])
        after = group_err(KR[t], SR[t], ko, so)
        b, a = _score(before), _score(after)
        if a is None or (b is not None and a > b):
            rows.append({**row, "verdict": "kept", "after": before, "would_be": after})
            continue
        rows.append({**row, "verdict": "warped", "after": after})
        maps[int(fr["ai_frame"])] = D
        mattes[int(fr["ai_frame"])] = M
    res = {"box": box, "rows": rows, "maps": maps, "mattes": mattes, "summary": _summary(rows)}
    log(f"subject: {res['summary']['text']}")
    return res


def _pic(v) -> np.ndarray:
    """A picture given as an array, or as a file to read (the conform keeps them on disk, not in memory)."""
    if isinstance(v, np.ndarray):
        return v
    import cv2
    img = cv2.imread(str(v), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not read {Path(str(v)).name}")
    return img


def _summary(rows: list[dict]) -> dict:
    counts = {v: sum(r["verdict"] == v for r in rows) for v in ("warped", "kept", "none")}

    def med(which, g):
        v = [r[which][g] for r in rows if r[which].get(g) is not None]
        return round(float(np.median(v)), 2) if v else None
    before = {g: med("before", g) for g in GROUPS}
    after = {g: med("after", g) for g in GROUPS}
    bits = [f"{counts['warped']} of {len(rows)} frames warped onto the actor"]
    for g in ("face", "body"):
        if before[g] is not None and after[g] is not None:
            bits.append(f"{g} {before[g]:.1f} -> {after[g]:.1f} px")
    return {"counts": counts, "before": before, "after": after, "text": ", ".join(bits)}


# ------------------------------------------------------------------------------------------------ DWPose
DWPOSE_POSE = ("ckpts", "hr16", "DWPose-TorchScript-BatchSize5", "dw-ll_ucoco_384_bs5.torchscript.pt")
DWPOSE_DET = ("ckpts", "yzd-v", "DWPose", "yolox_l.onnx")


def dwpose_paths(aux) -> dict:
    """DWPose as ComfyUI's comfyui_controlnet_aux installed it (no download, no new dependency): its code and two
    models. aux: the comfyui_controlnet_aux folder. ValueError in words when it is not there."""
    aux = Path(str(aux or ""))
    p = {"src": aux / "src", "pose": aux.joinpath(*DWPOSE_POSE), "det": aux.joinpath(*DWPOSE_DET)}
    missing = [k for k in ("src", "pose", "det") if not p[k].exists()]
    if missing:
        raise ValueError("the subject stage needs DWPose from ComfyUI's comfyui_controlnet_aux (code and the "
                         f"DWPose models, {', '.join(missing)} missing under {aux}): install comfyui_controlnet_aux, "
                         "then run its DWPose Estimator once (bbox yolox_l.onnx, pose "
                         "dw-ll_ucoco_384_bs5.torchscript.pt) so it downloads both models")
    return p


def find_aux() -> Path | None:
    """comfyui_controlnet_aux beside this pack in custom_nodes (or ATLAS_CONTROLNET_AUX), None when not found."""
    import os
    env = os.environ.get("ATLAS_CONTROLNET_AUX")
    if env:
        return Path(env)
    try:
        import folder_paths  # ComfyUI
        for d in folder_paths.get_folder_paths("custom_nodes"):
            if (Path(d) / "comfyui_controlnet_aux").is_dir():
                return Path(d) / "comfyui_controlnet_aux"
    except Exception:
        pass
    here = Path(__file__).resolve()
    for up in here.parents:
        if (up / "comfyui_controlnet_aux").is_dir():
            return up / "comfyui_controlnet_aux"
    return None


def dwpose(aux, device: str | None = None):
    """(detect, find_people) backed by DWPose: detect(BGR, box) -> (points (133, 2), scores (133,)), whole-body
    COCO order; find_people(BGR) -> person boxes from YOLOX."""
    import sys

    import torch
    p = dwpose_paths(aux)
    if str(p["src"]) not in sys.path:
        sys.path.insert(0, str(p["src"]))
    from custom_controlnet_aux.dwpose.dw_onnx.cv_ox_det import inference_detector
    from custom_controlnet_aux.dwpose.dw_torchscript.jit_pose import inference_pose
    import onnxruntime as ort
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.jit.load(str(p["pose"]), map_location=dev).to(dev)
    prov = [x for x in ("CUDAExecutionProvider", "CPUExecutionProvider") if x in ort.get_available_providers()]
    det = ort.InferenceSession(str(p["det"]), providers=prov)

    def detect(img, box):
        k, s = inference_pose(model, np.array([box], np.float32), img, (288, 384))
        return np.asarray(k[0], np.float64), np.asarray(s[0], np.float64)

    def find_people(img):
        b = inference_detector(det, img, detect_classes=[0], dtype=np.float32)
        return [] if b is None else [list(map(float, x[:4])) for x in np.asarray(b)]

    return detect, find_people
