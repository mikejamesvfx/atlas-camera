"""Conform nodes (2026-11-30): AI movie back onto its plate (ground warp), AI person back onto the actor."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")

from atlas_camera.comfy import nodes_conform as nc  # noqa: E402
from atlas_camera.plate import conform as cf  # noqa: E402
from atlas_camera.plate import exr_lite  # noqa: E402
from test_conform_subject import H, W, _draw, _layout, _sequence, fake_detect  # noqa: E402


def _batch(bgr_frames):
    return torch.from_numpy(np.stack([f[..., ::-1].astype(np.float32) / 255.0 for f in bgr_frames], 0))


def _world(n=10, h=360, w=480, pan=4):
    """A textured 'plate' panning right, n frames."""
    rng = np.random.default_rng(7)
    big = (rng.random((h + 40, w + pan * n + 40)) * 255).astype(np.uint8)
    big = cv2.GaussianBlur(big, (0, 0), 1.2)
    big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    for k in range(60):                                              # corners for SIFT
        x, y = rng.integers(0, big.shape[1] - 20), rng.integers(0, big.shape[0] - 20)
        cv2.rectangle(big, (int(x), int(y)), (int(x) + 12, int(y) + 8), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    frames = []
    for t in range(n):                                               # detail unique to each moment: only the twin
        f = np.ascontiguousarray(big[20:20 + h, 20 + pan * t:20 + pan * t + w])   # fits (a flat pan alone is
        r = np.random.default_rng(100 + t)                                         # ambiguous to a homography)
        for k in range(80):
            x, y = int(r.integers(0, w - 14)), int(r.integers(0, h - 10))
            cv2.rectangle(f, (x, y), (x + 10, y + 7), tuple(int(v) for v in r.integers(0, 255, 3)), -1)
        frames.append(f)
    return frames


def _ai_from(plate, start, n, deg=2.0, shift=(6.0, -4.0)):
    """AI frames made from plate[start:]: a small camera turn the AI added, and a grey blob (the 'person')."""
    h, w = plate[0].shape[:2]
    R = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.02)
    R[:, 2] += shift
    Hm = np.vstack([R, [0, 0, 1]])
    out = []
    for t in range(n):
        a = cv2.warpPerspective(plate[start + t], Hm, (w, h), borderMode=cv2.BORDER_REFLECT)
        cv2.circle(a, (200 + 3 * t, 180), 40, (128, 128, 128), -1)
        out.append(a)
    return out, Hm


def test_anchor_search_finds_the_plate_frame_the_movie_starts_on():
    """Distinct plate frames (a flat synthetic pan is ambiguous to a homography; real footage has parallax)."""
    rng = np.random.default_rng(11)
    plate = []
    for t in range(8):
        f = cv2.GaussianBlur((rng.random((360, 480)) * 255).astype(np.uint8), (0, 0), 1.2)
        plate.append(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    ai, _ = _ai_from(plate, 4, 3)          # the coarse pass reads every 2nd frame (neighbours carry it on footage)
    found = cf.find_anchor(ai[0], plate)
    assert found["plate_frame"] == 4 and found["verified_matches"] >= cf.MIN_ANCHOR_MATCHES


def test_match_and_warp_land_the_ai_on_the_plate():
    plate = _world()
    ai, Hm = _ai_from(plate, 3, 5)
    warps, report = nc.AtlasConformMatch().run(_batch(ai), _batch(plate), anchor=3, proxy_width=480)
    assert warps["anchor"]["plate_frame"] == 3
    assert all(r["good"] for r in warps["frames"]) and "5 of 5" in report
    img, valid, twins, rep = nc.AtlasConformWarp().run(_batch(ai), _batch(plate), warps)
    assert tuple(img.shape) == (5, 360, 480, 3) and tuple(valid.shape) == (5, 360, 480)
    for t in range(5):
        a, p = img[t].numpy(), twins[t].numpy()
        assert np.allclose(p, _batch(plate)[3 + t].numpy())          # the twin beside each frame
        m = (valid[t].numpy() > 0.99)
        m[120:240, 140:280] = False                                  # the blob is the AI's, not the plate's
        m[:30], m[-30:], m[:, :30], m[:, -30:] = False, False, False, False
        assert np.abs(a - p)[m].mean() < 0.03, t


def test_match_refuses_a_movie_from_another_plate():
    plate = _world()
    other = [cv2.GaussianBlur((np.random.default_rng(1).random((360, 480, 3)) * 255).astype(np.uint8), (0, 0), 3)
             for _ in range(3)]
    with pytest.raises(ValueError, match="plate"):
        nc.AtlasConformMatch().run(_batch(other), _batch(plate), anchor=-1, proxy_width=480)


def test_given_anchor_and_frames_past_the_plate_are_held_and_flagged():
    plate = _world(n=6)
    ai, _ = _ai_from(plate, 2, 4)
    ai = ai + [ai[-1]]                                               # one more AI frame than the plate has
    warps, _ = nc.AtlasConformMatch().run(_batch(ai), _batch(plate), anchor=2, proxy_width=480)
    assert warps["frames"][4]["twin_frame"] is None and not warps["frames"][4]["good"]
    assert cf.frame_warp(warps, 4)[1] == "held"
    img, _, _, rep = nc.AtlasConformWarp().run(_batch(ai), _batch(plate), warps, fill="plate")
    assert img.shape[0] == 5 and "1 held" in rep


def _fake_pose(people=None):
    return {"detect": fake_detect, "find_people": people}


def test_subject_node_pins_the_person_and_writes_st_maps(tmp_path):
    seq = _sequence()
    ground, plate = _batch([f["ai"] for f in seq]), _batch([f["real"] for f in seq])
    img, person, st, check, rep = nc.AtlasSubjectConform().run(ground, plate, _fake_pose(), box="40,20,280,220")
    assert tuple(img.shape) == tuple(ground.shape) and tuple(person.shape) == (len(seq), H, W)
    assert "6 of 6 frames warped" in rep
    data = json.loads(rep.splitlines()[-1])
    assert all(f["verdict"] == "warped" and f["after"]["body"] < 1.5 for f in data["frames"])
    for t in range(len(seq)):                                        # the result's points sit on the actor's
        out = np.clip(img[t].numpy()[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8)
        k, s = fake_detect(out, None)
        kr, sr = fake_detect(seq[t]["real"], None)
        ok = (s > 0.5) & (sr > 0.5)
        assert ok.sum() >= 12 and np.median(np.linalg.norm(k[ok] - kr[ok], axis=1)) < 1.5
    assert float(person.max()) > 0.5 and check.shape[1] == 540
    path = nc.write_stmaps(st, tmp_path, name="subject_stmap", frame_offset=1001)
    assert path.endswith("subject_stmap.%04d.exr")
    ch, _hdr = exr_lite.read_exr(str(tmp_path / "subject_stmap" / "subject_stmap.1001.exr"))
    assert set(ch) == {"R", "G", "B", "A"} and ch["R"].shape == (H, W) and ch["R"].dtype == np.float32
    assert 0.0 <= ch["R"].min() and ch["R"].max() <= 1.0 and ch["A"].max() > 0.5
    assert ch["G"][0, 0] > ch["G"][-1, 0]                            # t is up
    meta = json.loads((tmp_path / "subject_stmap.json").read_text())
    assert meta["first_frame"] == 1001 and meta["size"] == [W, H]


def test_subject_node_off_and_changed_nobody_pass_through():
    seq = [{"ai_frame": t, "real": _draw(_layout()), "ai": _draw(_layout())} for t in range(3)]
    ground, plate = _batch([f["ai"] for f in seq]), _batch([f["real"] for f in seq])
    out = nc.AtlasSubjectConform().run(ground, plate, _fake_pose(), enabled=False)
    assert out[0] is ground and "off" in out[4]
    out = nc.AtlasSubjectConform().run(ground, plate, _fake_pose(lambda img: [[40, 20, 280, 220]]))
    assert out[0] is ground and "changed nobody" in out[4] and float(out[1].max()) == 0.0
    with pytest.raises(ValueError, match="no subject frames"):
        nc.write_stmaps(out[2], "unused")


def test_subject_node_box_scales_to_the_work_size_and_bad_boxes_are_refused():
    seq = _sequence(2)
    big = [cv2.resize(f, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST) for f in (seq[0]["ai"], seq[1]["ai"])]
    bigr = [cv2.resize(f, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST) for f in (seq[0]["real"], seq[1]["real"])]
    _img, _p, st, _c, rep = nc.AtlasSubjectConform().run(_batch(big), _batch(bigr), _fake_pose(),
                                                         box="80, 40, 560, 440", work_width=W)
    assert st["size"] == [W, H] and json.loads(rep.splitlines()[-1])["box_work"] == [40.0, 20.0, 280.0, 220.0]
    with pytest.raises(ValueError, match="x0, y0, x1, y1"):
        nc.AtlasSubjectConform().run(_batch(big), _batch(bigr), _fake_pose(), box="10, 10, 5")


def test_dwpose_loader_says_what_is_missing(tmp_path):
    with pytest.raises(ValueError, match="DWPose"):
        nc.AtlasDWPoseLoader().load(aux_path=str(tmp_path))


def _builder():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "tools" / "build_conform_workflow.py"
    spec = importlib.util.spec_from_file_location("build_conform_workflow", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _widget_names(cls):
    spec = cls.INPUT_TYPES()
    out = []
    for part in ("required", "optional"):
        for name, v in (spec.get(part) or {}).items():
            t = v[0]
            if isinstance(t, list) or t in ("INT", "FLOAT", "STRING", "BOOLEAN"):
                out.append(name)
    return out


def test_conform_workflows_are_linked_both_ways_and_match_the_nodes():
    from atlas_camera.comfy.node_registry import NODE_CLASS_MAPPINGS
    b = _builder()
    flat = b.flat()
    nodes = {n["id"]: n for n in flat["nodes"]}
    for lid, a, s, t, ts, _typ in flat["links"]:
        assert lid in nodes[a]["outputs"][s]["links"] and nodes[t]["inputs"][ts]["link"] == lid
    for n in flat["nodes"]:
        if n["type"].startswith("Atlas"):
            cls = NODE_CLASS_MAPPINGS[n["type"]]
            assert len(n["widgets_values"]) == len(_widget_names(cls)), n["type"]
    sub = b.subgraph()
    sg = sub["definitions"]["subgraphs"][0]
    inner = {n["id"]: n for n in sg["nodes"]}
    for l in sg["links"]:
        if l["origin_id"] == -10:
            assert l["id"] in sg["inputs"][l["origin_slot"]]["linkIds"]
        else:
            assert l["id"] in inner[l["origin_id"]]["outputs"][l["origin_slot"]]["links"]
        if l["target_id"] == -20:
            assert l["id"] in sg["outputs"][l["target_slot"]]["linkIds"]
        else:
            assert inner[l["target_id"]]["inputs"][l["target_slot"]]["link"] == l["id"]
    inst = [n for n in sub["nodes"] if n["type"] == sg["id"]][0]
    assert [i["name"] for i in inst["inputs"]] == [i["name"] for i in sg["inputs"]]
    assert [o["name"] for o in inst["outputs"]] == [o["name"] for o in sg["outputs"]]
