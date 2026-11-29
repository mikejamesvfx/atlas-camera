"""Comp Kit (2026-11-28): fit/unfit, mattes, plate return, patch EXR, track crop, rack defocus."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from atlas_camera.plate import comp, exr_lite  # noqa: E402
from atlas_camera.plate import nuke_text as nt  # noqa: E402


def _disk_mask(n, h, w, cx, cy, r):
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    m = torch.zeros(n, h, w)
    for i in range(n):
        x = cx[i] if isinstance(cx, (list, tuple)) else cx
        m[i] = (((xx - x) ** 2 + (yy - cy) ** 2) <= r * r).float()
    return m


# --- fit / unfit ----------------------------------------------------------

def test_fit_plan_rules():
    p = comp.fit_plan(50, 3840, 2160)
    assert p["held"] == 57 and (p["held"] - 1) % 8 == 0
    assert p["work"][0] <= 1920 and p["work"][1] <= 1088
    assert p["padded"][0] % 32 == 0 and p["padded"][1] % 32 == 0
    assert comp.fit_plan(1, 640, 480)["held"] == 9          # still held
    assert comp.fit_plan(1, 640, 480)["work"] == [640, 480]   # never upscaled
    with pytest.raises(ValueError):
        comp.fit_plan(200, 640, 480)


def test_fit_unfit_round_trip_image_and_matte():
    img = torch.rand(9, 100, 150, 3)
    p = comp.fit_plan(9, 150, 100)
    fitted = comp.fit_prepare(img, p)
    assert tuple(fitted.shape) == (9, p["padded"][1], p["padded"][0], 3)
    assert torch.allclose(fitted[:, 100:, :, :], torch.full_like(fitted[:, 100:, :, :], 0.5))
    back = comp.unfit_images(fitted, p)
    assert back.shape == img.shape and torch.allclose(back, img, atol=1e-5)
    m = comp.unfit_matte(fitted, p, channel="green")
    assert m.shape == (9, 100, 150) and torch.allclose(m, img[..., 1], atol=1e-5)


def test_unfit_matte_still_averages_held_frames():
    p = comp.fit_plan(1, 64, 32)
    dec = torch.zeros(p["held"], p["padded"][1], p["padded"][0], 3)
    dec[: p["held"] // 2 + 1, :32, :64, 1] = 1.0
    m = comp.unfit_matte(dec, p)
    assert m.shape == (1, 32, 64)
    assert 0.4 < float(m.mean()) < 0.7


# --- matte ops ------------------------------------------------------------

def test_grow_is_an_exact_disk_and_shrink_inverts():
    m = torch.zeros(1, 41, 41)
    m[0, 20, 20] = 1
    g = comp.grow(m, 10)
    ref = _disk_mask(1, 41, 41, 20, 20, 10)
    assert torch.equal(g, ref)
    assert torch.equal(comp.grow(g, -10), m)


def test_soft_inside_hard_and_feather_and_temporal():
    from atlas_camera.comfy.nodes_comp import AtlasMatteRefine
    hard = _disk_mask(3, 64, 64, 32, 32, 10)
    soft = torch.full((3, 64, 64), 0.6)
    out, prev, rep = AtlasMatteRefine().refine(hard, soft_mask=soft, soft_limit_px=0, feather_px=0)
    assert float(out[0, 0, 0]) == 0.0 and abs(float(out[0, 32, 32]) - 0.6) < 1e-6
    flick = torch.stack([hard[0], torch.zeros(64, 64), hard[0]])
    sm = comp.temporal_smooth(flick, 3)
    assert 0.5 < float(sm[1, 32, 32]) < 0.8


def _islands():
    m = torch.zeros(2, 64, 64)
    m[:, 20:44, 20:34] = 1.0        # the person
    m[:, 24:30, 38:41] = 1.0        # her hand, 4 px off the body
    m[:, 2:6, 56:60] = 1.0          # a stray blob of someone else (SAM3 track noise)
    return m


def test_keep_main_blob_drops_far_islands_keeps_near_ones():
    out = comp.keep_main_blob(_islands(), near_px=8)
    assert float(out[0, 30, 25]) == 1.0 and float(out[1, 26, 39]) == 1.0
    assert float(out[0, 4, 58]) == 0.0 and float(out[1, 4, 58]) == 0.0
    empty = torch.zeros(1, 16, 16)
    assert torch.equal(comp.keep_main_blob(empty, near_px=8), empty)


def test_matte_refine_islands_px_cleans_before_grow():
    from atlas_camera.comfy.nodes_comp import AtlasMatteRefine
    out, _, rep = AtlasMatteRefine().refine(_islands(), islands_px=8, feather_px=0)
    assert float(out[0, 4, 58]) == 0.0 and float(out[0, 26, 39]) == 1.0
    assert "islands 8" in rep
    off, _, _ = AtlasMatteRefine().refine(_islands(), feather_px=0)
    assert float(off[0, 4, 58]) == 1.0


def test_hold_ends_fills_empty_leading_and_trailing_frames_only():
    m = torch.zeros(7, 64, 64)
    m[1, 20:24, 20:24] = 1.0
    m[3, 30:34, 30:34] = 1.0          # frame 2 empty in the middle: an occlusion, left alone
    m[4, 32:36, 32:36] = 1.0
    out = comp.hold_ends(m, edge_frames=5, grow_per_frame=4)
    assert float(out[2].sum()) == 0.0
    # trailing frames hold the union of the last masked frames, grown 4 px more per frame held
    assert bool((out[5][(m[3] + m[4] + m[1]) > 0] > 0.5).all())
    assert float(out[6].sum()) > float(out[5].sum()) > float((m[1] + m[3] + m[4]).clamp(0, 1).sum())
    assert float(out[0, 22, 22]) == 1.0 and float(out[0, 22, 27]) == 1.0      # leading frame: grown 4 px
    assert torch.equal(comp.hold_ends(torch.zeros(3, 4, 4)), torch.zeros(3, 4, 4))


def test_hold_ends_is_capped_so_a_whole_clip_run_stays_tight():
    m = torch.zeros(30, 64, 64)
    m[20:24, 30:34, 30:34] = 1.0      # person on screen 20-23 of a 30-frame whole-clip run
    out = comp.hold_ends(m, edge_frames=5, grow_per_frame=2, max_frames=4)
    assert float(out[16].sum()) > 0 and float(out[15].sum()) == 0.0     # 4 frames before 20, not 20
    assert float(out[27].sum()) > 0 and float(out[28].sum()) == 0.0     # 4 frames after 23


def test_matte_refine_hold_ends_option():
    from atlas_camera.comfy.nodes_comp import AtlasMatteRefine
    m = torch.zeros(4, 8, 8)
    m[1, 2:4, 2:4] = 1.0
    out, _, rep = AtlasMatteRefine().refine(m, hold_ends=True, feather_px=0)
    assert float(out[3].sum()) > 4.0 and float(out[3, 2, 2]) == 1.0 and "hold ends" in rep
    off, _, _ = AtlasMatteRefine().refine(m, feather_px=0)
    assert float(off[3].sum()) == 0.0


def test_changed_region_grows_only_touching_blobs():
    plate = torch.zeros(1, 64, 64, 3)
    render = plate.clone()
    render[0, 20:40, 20:44] = 1.0     # subject grew to x 20-44
    render[0, 2:8, 56:62] = 1.0       # unrelated change, not touching
    mask = torch.zeros(1, 64, 64)
    mask[0, 22:38, 22:30] = 1.0
    out = comp.changed_region(mask, plate, render, threshold=0.2, analysis_width=64)
    assert float(out[0, 30, 40]) == 1.0
    assert float(out[0, 4, 58]) == 0.0


def test_pushpull_fills_hole_only():
    img = torch.full((1, 32, 32, 3), 0.25)
    img[0, 10:20, 10:20] = 1.0
    hole = torch.zeros(1, 32, 32)
    hole[0, 10:20, 10:20] = 1
    out = comp.pushpull_fill(img, hole)
    assert torch.allclose(out[0, 15, 15], torch.full((3,), 0.25), atol=1e-3)
    assert torch.equal(out[0, 0, 0], img[0, 0, 0])


# --- plate return ---------------------------------------------------------

def test_grade_match_recovers_gain_offset():
    g = torch.Generator().manual_seed(0)
    plate = torch.rand(3, 96, 128, 3, generator=g) * 0.8 + 0.1
    render = ((plate - 0.03) / 1.15).clamp(0, 1)          # plate = render*1.15 + 0.03
    out, info = comp.grade_match(render, plate, fit="gain + offset", temporal=1, protect=0.0)
    assert info["applied"]
    assert float((out - plate).abs().mean()) < 0.01


def test_grade_match_skips_when_set_changed():
    g = torch.Generator().manual_seed(1)
    plate = torch.rand(2, 64, 64, 3, generator=g)
    render = torch.rand(2, 64, 64, 3, generator=g)
    out, info = comp.grade_match(render, plate, temporal=1)
    assert not info["applied"] and torch.equal(out, render)


def test_regrain_adds_missing_grain():
    g = torch.Generator().manual_seed(2)
    clean = torch.full((2, 128, 128, 3), 0.5)
    plate = (clean + torch.randn(2, 128, 128, 3, generator=g) * 0.03).clamp(0, 1)
    out, info = comp.regrain(clean, plate, temporal=1, grain_size=0.5)
    assert info["added_255"] > 0
    ratio = float(out.std()) / float(plate.std())
    assert 0.5 < ratio < 2.0
    out2, _ = comp.regrain(clean, plate, temporal=1, grain_size=0.5)
    assert torch.equal(out, out2)                       # same seed, same grain


def test_plate_return_outside_matte_is_plate_exact():
    from atlas_camera.comfy.nodes_comp import AtlasPlateReturn
    plate = torch.rand(2, 64, 64, 3)
    render = torch.rand(2, 64, 64, 3)
    matte = _disk_mask(2, 64, 64, 32, 32, 8)
    comp_img, rgb, alpha, rep = AtlasPlateReturn().plate_return(
        plate, render, matte, grade="off", regrain_strength=0, edge_feather_px=0)
    assert torch.equal(comp_img[:, 0, 0], plate[:, 0, 0])
    assert torch.allclose(comp_img[:, 32, 32], render[:, 32, 32])
    assert float(alpha[0, 0, 0]) == 0.0


# --- track crop -----------------------------------------------------------

def test_track_windows_follow_subject_and_stay_inside():
    n, h, w = 9, 120, 400
    xs = [40 + 40 * i for i in range(n)]
    m = _disk_mask(n, h, w, xs, 60, 12)
    cw, ch, offs = comp.track_windows(m, pad=8, align=8, smooth=1)
    assert cw % 8 == 0 and cw < 100                    # small, not the union across the frame
    for (x0, y0), x in zip(offs, xs):
        assert 0 <= x0 <= w - cw and 0 <= y0 <= h - ch
        assert x0 <= x - 12 and x + 12 < x0 + cw          # subject inside its window


def test_inpaint_crop_track_round_trip():
    from atlas_camera.comfy.nodes_inpaint import AtlasInpaintCrop, AtlasInpaintStitch
    n, h, w = 9, 128, 384
    img = torch.rand(n, h, w, 3)
    m = _disk_mask(n, h, w, [50 + 35 * i for i in range(n)], 64, 10)
    crop, cm, region = AtlasInpaintCrop().crop(img, m, context_pad_px=8, bbox_mode="track", align="32")
    assert "frames" in region and len(region["frames"]) == n
    assert crop.shape[1] % 32 == 0 and crop.shape[2] < w
    (back,) = AtlasInpaintStitch().stitch(img, crop, region)
    assert torch.equal(back, img)                       # exact pixel copy both ways
    edited = torch.zeros_like(crop)
    (out,) = AtlasInpaintStitch().stitch(img, edited, region, mask=m)
    assert float(out[4][m[4] > 0.5].abs().max()) == 0.0
    assert torch.equal(out[4][m[4] == 0], img[4][m[4] == 0])


def test_inpaint_crop_union_covers_every_frame():
    from atlas_camera.comfy.nodes_inpaint import AtlasInpaintCrop
    m = _disk_mask(2, 128, 256, [30, 220], 64, 6)
    _, _, r_union = AtlasInpaintCrop().crop(torch.rand(2, 128, 256, 3), m, context_pad_px=16)
    _, _, r_first = AtlasInpaintCrop().crop(torch.rand(2, 128, 256, 3), m, context_pad_px=16,
                                            bbox_mode="first")
    assert r_union["x1"] > 220 and r_first["x1"] < 220


def test_plate_return_with_tracked_region():
    from atlas_camera.comfy.nodes_comp import AtlasPlateReturn
    from atlas_camera.comfy.nodes_inpaint import AtlasInpaintCrop
    n, h, w = 5, 96, 320
    plate = torch.rand(n, h, w, 3)
    m = _disk_mask(n, h, w, [40 + 60 * i for i in range(n)], 48, 8)
    crop, cm, region = AtlasInpaintCrop().crop(plate, m, context_pad_px=8, bbox_mode="track", align="8")
    render = torch.ones_like(crop)
    c, rgb, alpha, rep = AtlasPlateReturn().plate_return(plate, render, cm, crop_region=region, grade="off",
                                                         regrain_strength=0, edge_feather_px=0)
    assert "tracked" in rep
    assert torch.allclose(c[3][m[3] > 0.5], torch.ones(1, 3))
    assert torch.equal(c[3][m[3] == 0], plate[3][m[3] == 0])


def _growing(n=9, h=160, w=480):
    """A subject walking right and growing (radius 6 -> 30): the far-to-near crowd case."""
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    m = torch.zeros(n, h, w)
    for i in range(n):
        r = 6 + 3 * i
        m[i] = (((xx - (60 + 40 * i)) ** 2 + (yy - 80) ** 2) <= r * r).float()
    return m


def test_stabilize_geometry_keeps_subject_size_constant():
    m = _growing()
    geo = comp.stabilize_geometry(m, margin_pct=30, align=16, smooth=1, blur_sigma=0)
    assert geo["anchor"] == 8                                   # largest fully visible box
    assert geo["crop_w"] % 16 == 0 and geo["crop_h"] % 16 == 0
    assert abs(geo["scales"][0] - 61 / 13) < 0.05 and abs(geo["scales"][8] - 1.0) < 1e-6
    cm = comp.stabilize_gather(m, geo)
    areas = [float((cm[i] > 0.5).sum()) for i in range(9)]
    assert max(areas) / min(areas) < 1.15                       # same size in every crop frame
    assert float((m[0] > 0.5).sum()) * 20 < areas[0]            # the far frame got magnified


def test_stabilize_round_trip_restores_the_plate():
    m = _growing()
    img = torch.rand(9, 160, 480, 3) * 0.2 + torch.linspace(0, 0.8, 480).view(1, 1, 480, 1)
    geo = comp.stabilize_geometry(m, margin_pct=30, align=16, smooth=3, blur_sigma=2)
    crop = comp.stabilize_gather(img, geo)
    back, alpha = comp.stabilize_scatter(crop, torch.ones(crop.shape[:3]), geo, 160, 480)
    inside = (m > 0.5)
    assert float(alpha[inside].min()) > 0.99                    # the subject is always inside the crop
    err = (back - img).abs().mean(-1)[inside]
    assert float(err.mean()) < 0.06                             # resampled twice, bilinear


def test_inpaint_crop_stabilize_and_plate_return():
    from atlas_camera.comfy.nodes_comp import AtlasPlateReturn
    from atlas_camera.comfy.nodes_inpaint import AtlasInpaintCrop, AtlasInpaintStitch
    m = _growing()
    plate = torch.rand(9, 160, 480, 3)
    crop, cm, region = AtlasInpaintCrop().crop(plate, m, bbox_mode="stabilize", align="32", track_smooth_frames=3)
    assert region["mode"] == "stabilize" and len(region["scales"]) == 9
    assert crop.shape[0] == 9 and crop.shape[1] % 32 == 0 and crop.shape[2] % 32 == 0
    render = torch.ones_like(crop)
    c, rgb, alpha, rep = AtlasPlateReturn().plate_return(plate, render, cm, crop_region=region, grade="off",
                                                         regrain_strength=0, edge_feather_px=0)
    assert "stabilized" in rep
    core = comp.grow(m, -2) > 0.5
    assert float((c[core] - 1.0).abs().max()) < 0.02           # the render landed on the subject
    far = comp.grow(m, 12) < 0.5
    assert torch.equal(c[far], plate[far])                      # plate exact away from it
    (st,) = AtlasInpaintStitch().stitch(plate, render, region, mask=cm)
    assert float((st[core] - 1.0).abs().max()) < 0.02 and torch.equal(st[far], plate[far])


# --- EXR + Nuke -----------------------------------------------------------

@pytest.mark.parametrize("pixel_type,compression", [("half", "zip"), ("float", "none"), ("float", "zip")])
def test_exr_lite_round_trip_with_data_window(tmp_path, pixel_type, compression):
    g = np.random.default_rng(3)
    ch = {c: g.random((37, 53)).astype(np.float32) for c in "RGBA"}
    ch["R"][:5] = 0.0                                  # compressible rows
    p = str(tmp_path / "x.exr")
    exr_lite.write_exr(p, ch, data_window=(100, 40), display_size=(1920, 1080), pixel_type=pixel_type,
                       compression=compression, attrs={"atlas:premultiplied": ("int", 1)})
    back, hdr = exr_lite.read_exr(p)
    assert hdr["_dataWindow"] == (100, 40, 152, 76)
    assert hdr["_displayWindow"] == (0, 0, 1919, 1079)
    tol = 1e-3 if pixel_type == "half" else 0
    for c in "RGBA":
        assert np.allclose(back[c], ch[c], atol=tol)


def test_exr_lite_readable_by_oiio_if_installed(tmp_path):
    oiio = pytest.importorskip("OpenImageIO")
    p = str(tmp_path / "o.exr")
    exr_lite.write_exr(p, {c: np.full((20, 30), 0.5, np.float32) for c in "RGBA"},
                       data_window=(7, 9), display_size=(64, 48))
    spec = oiio.ImageInput.open(p).spec()
    assert (spec.x, spec.y, spec.width, spec.height) == (7, 9, 30, 20)
    assert (spec.full_width, spec.full_height) == (64, 48)


def test_patch_write_outputs(tmp_path, monkeypatch):
    from atlas_camera.comfy.nodes_comp import AtlasPatchWrite
    monkeypatch.setattr(AtlasPatchWrite, "_out_dir", staticmethod(lambda: tmp_path))
    img = torch.rand(3, 64, 96, 3)
    a = _disk_mask(3, 64, 96, 48, 32, 10)
    res = AtlasPatchWrite().write(img, a, filename_prefix='shot 01"[x]', start_frame=1001,
                                  plate_path="/plates/sh01.####.exr", also_png=True)
    folder, report = res["result"]
    files = sorted(p.name for p in (tmp_path / "atlas_comp").rglob("*") if p.is_file())
    assert sum(f.endswith(".exr") for f in files) == 3
    assert any(f.endswith(".nk") for f in files) and any(f.endswith("_build.py") for f in files)
    meta = json.loads(next((tmp_path / "atlas_comp").rglob("*.json")).read_text())
    assert meta["premultiplied"] and meta["first"] == 1001 and meta["last"] == 1003
    x0, y0, x1, y1 = meta["bbox_union"]
    _, hdr = exr_lite.read_exr(str(next((tmp_path / "atlas_comp").rglob("*.1002.exr"))))
    assert hdr["_dataWindow"][:2] == (x0, y0) and hdr["_displayWindow"] == (0, 0, 95, 63)
    nk = next((tmp_path / "atlas_comp").rglob("*.nk")).read_text()
    assert "[x]" not in nk                             # sanitised / escaped, no TCL expression


def test_nk_str_escapes_tcl():
    assert nt.nk_str('a"[python os]$x') == '"a\\"\\[python os\\]\\$x"'


# --- rack defocus ---------------------------------------------------------

def test_defocus_rack_moves_focus_from_fg_to_bg():
    from atlas_camera.comfy.nodes_solve import AtlasDefocus
    n, h, w = 5, 48, 64
    g = torch.Generator().manual_seed(4)
    img = torch.rand(n, h, w, 3, generator=g)
    depth = torch.zeros(n, h, w, 3)
    depth[:, :, : w // 2] = 1.0                        # left half near (bright)
    out, prev, rep, coc = AtlasDefocus().defocus(img, depth_frames=depth, strength_px=8.0,
                                                 focus_mode="fg -> bg")
    assert coc.shape == (n, h, w)
    assert float(coc[0, :, : w // 2].mean()) < float(coc[0, :, w // 2:].mean())   # starts on FG
    assert float(coc[-1, :, : w // 2].mean()) > float(coc[-1, :, w // 2:].mean())  # ends on BG
    assert "rack" in rep


def test_defocus_edge_safe_has_no_fg_bleed():
    from atlas_camera.comfy.nodes_solve import AtlasDefocus
    h, w = 64, 64
    img = torch.zeros(1, h, w, 3)
    img[0, 16:48, 16:48] = 1.0                         # bright subject, dark BG
    depth = torch.zeros(1, h, w, 3)
    depth[0, 16:48, 16:48] = 1.0
    matte = torch.zeros(1, h, w)
    matte[0, 16:48, 16:48] = 1.0
    out, _, rep, _ = AtlasDefocus().defocus(img, depth_frames=depth, strength_px=12.0,
                                            focus_distance_m=1.0, subject_matte=matte)
    assert "edge-safe" in rep
    assert float(out[0, 2:10, 2:10].max()) < 0.05      # BG far from the subject stays dark
    assert float(out[0, 32, 32].min()) > 0.95          # in-focus subject stays sharp


# --- real compositor (Natron) ----------------------------------------------

def test_patch_lands_in_natron(tmp_path, monkeypatch):
    """Opt-in: set NATRON_RENDERER to NatronRenderer(.exe) to check placement + pixels in a real compositor."""
    import os
    from pathlib import Path
    natron = os.environ.get("NATRON_RENDERER")
    if not natron or not Path(natron).is_file():
        pytest.skip("set NATRON_RENDERER to run the Natron placement check")
    import importlib.util
    from atlas_camera.comfy.nodes_comp import AtlasPatchWrite
    monkeypatch.setattr(AtlasPatchWrite, "_out_dir", staticmethod(lambda: tmp_path))
    img = torch.rand(3, 90, 160, 3)
    a = _disk_mask(3, 90, 160, [40, 80, 120], 45, 14)
    AtlasPatchWrite().write(img, a, filename_prefix="natron_ci", bbox="per frame", start_frame=1001)
    spec = importlib.util.spec_from_file_location("npc", Path(__file__).parents[1] / "tools" / "natron_patch_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.check(str(tmp_path / "atlas_comp" / "natron_ci"), [1001, 1003], natron)


def test_fit_presets_wan_and_ltx():
    p = comp.fit_plan(50, 1920, 1080, preset="wan 480p")
    assert p["held"] == 53 and (p["held"] - 1) % 4 == 0
    assert p["work"][0] <= 832 and p["work"][1] <= 480 and p["padded"][0] % 16 == 0 and p["padded"][1] % 16 == 0
    portrait = comp.fit_plan(9, 1080, 1920, preset="wan 720p")
    assert portrait["work"][0] <= 720 and portrait["work"][1] <= 1280
    with pytest.raises(ValueError):
        comp.fit_plan(97, 1920, 1080, preset="wan 720p")          # Wan: at most 81 frames
    assert comp.fit_plan(97, 1920, 1080, preset="ltx")["held"] == 97
    assert comp.fit_plan(50, 1920, 1080)["held"] == 57           # custom default still LTX 8n+1


def test_track_summary_boxes_and_presence():
    import numpy as np
    m = np.zeros((5, 3, 18, 32), bool)
    m[1:4, 0, 2:10, 4:8] = True          # track 0: frames 1-3
    m[0:5, 2, 9:18, 20:30] = True        # track 2: all frames; track 1 never present
    m[2, 1, 0:1, 0:1] = True             # track 1: one-frame flicker
    info = comp.track_summary(m, 180, 320, min_frames=2)
    assert info["schema"] == "atlas.tracks/1" and info["format"] == [320, 180] and info["n_frames"] == 5
    ids = [t["id"] for t in info["tracks"]]
    assert ids == [0, 2]                                  # flicker dropped, ids keep their index
    t0 = info["tracks"][0]
    assert (t0["first"], t0["last"], t0["frames"]) == (1, 3, 3)
    assert t0["boxes"]["1"] == [40, 20, 80, 100]          # x 4..8 * 10, y 2..10 * 10, exclusive ends
    assert info["tracks"][1]["boxes"]["4"] == [200, 90, 300, 180]


def test_track_summary_node_unpacks_sam3_bits(tmp_path, monkeypatch):
    import json as _json
    from atlas_camera.comfy.nodes_comp import AtlasPatchWrite, AtlasTrackSummary
    monkeypatch.setattr(AtlasPatchWrite, "_out_dir", staticmethod(lambda: tmp_path))
    full = torch.zeros(4, 2, 16, 32, dtype=torch.bool)
    full[1:3, 1, 4:12, 8:16] = True
    shifts = torch.arange(8)
    packed = (full.view(4, 2, 16, 4, 8).to(torch.uint8) * (1 << shifts)).sum(-1).to(torch.uint8)  # SAM3 pack_masks
    td = {"packed_masks": packed, "orig_size": (64, 128), "n_frames": 4}
    out = AtlasTrackSummary().summarise(td, filename_prefix="crowd ci", min_frames=1)
    info = _json.loads(out["result"][0])
    assert [t["id"] for t in info["tracks"]] == [1]
    assert info["tracks"][0]["boxes"]["1"] == [32, 16, 64, 48]
    f = out["ui"]["atlas_files"][0]
    assert f["subfolder"] == "atlas_tracks" and (tmp_path / "atlas_tracks" / f["filename"]).exists()
