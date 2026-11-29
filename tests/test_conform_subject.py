"""The subject stage of the conform: an AI-changed person warped back onto the real actor (body and face).

The detector is faked: each keypoint is drawn as a 9x9 blob whose green says "a point is here" and whose blue says
which point it is, so a warp moves the points exactly as it moves the picture."""
import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")

from atlas_camera.plate import subject  # noqa: E402

H, W = 240, 320
IDS = list(range(0, 12)) + list(range(23, 35))          # 12 body points, 12 face points


def _layout(cx=150.0, cy=120.0, s=1.0):
    rng = np.random.default_rng(3)                              # a jittered 6 x 4 grid: blobs never overlap
    gx, gy = np.meshgrid(np.linspace(-55, 55, 6), np.linspace(-45, 45, 4))
    base = np.stack([gx.ravel(), gy.ravel()], 1) + rng.uniform(-3, 3, size=(len(IDS), 2))
    K = np.zeros((133, 2))
    for n, i in enumerate(IDS):
        K[i] = [cx + s * base[n, 0], cy + s * base[n, 1]]
    return K


def _draw(K, bg=0):
    img = np.full((H, W, 3), bg, np.uint8)
    for n, i in enumerate(IDS):
        x, y = int(round(K[i, 0])), int(round(K[i, 1]))
        img[y - 4:y + 5, x - 4:x + 5] = (10 + 8 * n, 255, 0)
    return img


def fake_detect(img, box):
    K, S = np.zeros((133, 2)), np.zeros(133)
    g, b = img[..., 1].astype(int), img[..., 0].astype(int)
    for n, i in enumerate(IDS):
        ys, xs = np.nonzero((g > 230) & (np.abs(b - (10 + 8 * n)) <= 2))
        if len(xs) >= 4:
            K[i], S[i] = [xs.mean(), ys.mean()], 0.9
    return K, S


def test_smooth_track_weights_by_score_and_keeps_a_steady_point():
    K = np.zeros((7, 133, 2)); S = np.full((7, 133), 0.9)
    K[:, 0] = [10.0, 20.0]
    K[3, 0] = [90.0, 90.0]; S[3, 0] = 0.0                      # a frame where point 0 was not seen
    Ks, _ = subject.smooth_track(K, S)
    assert np.allclose(Ks[:, 0], [10.0, 20.0], atol=1e-6)


def test_subject_map_lands_the_ai_points_on_the_actor_and_leaves_far_pixels_alone():
    kr = _layout()
    ka = _layout(cx=158.0, cy=113.0, s=1.06)                    # the AI person: shifted and a little bigger
    sr = np.zeros(133); sr[IDS] = 0.9
    D = subject.subject_map(kr, sr, ka, sr.copy(), (H, W))
    assert D is not None
    for i in IDS:                                               # sampling the AI picture at p + D(p) finds the AI point
        x, y = kr[i]
        src = np.array([x + D[int(round(y)), int(round(x)), 0], y + D[int(round(y)), int(round(x)), 1]])
        assert np.linalg.norm(src - ka[i]) < 1.0
    assert np.abs(D[2, 2]).max() < 1e-3 and np.abs(D[H - 3, W - 3]).max() < 1e-3


def test_subject_map_needs_enough_points():
    kr, ka = _layout(), _layout(cx=155)
    sr = np.zeros(133); sr[IDS[:4]] = 0.9
    assert subject.subject_map(kr, sr, ka, sr.copy(), (H, W)) is None


def test_group_err_by_body_face_hands():
    kr = _layout(); ko = kr.copy(); ko[IDS[:12]] += [3.0, 4.0]
    s = np.zeros(133); s[IDS] = 0.9
    e = subject.group_err(kr, s, ko, s)
    assert e["body"] == pytest.approx(5.0) and e["face"] == pytest.approx(0.0) and e["hands"] is None


def test_apply_map_and_stmap():
    img = np.zeros((H, W, 3), np.uint8); img[100:110, 200:210] = 255
    D = np.zeros((H, W, 2), np.float32); D[..., 0] = 20.0           # every output pixel samples 20 px to the right
    out = subject.apply_map(img, D)
    assert out[105, 185].max() == 255 and out[105, 205].max() == 0
    big = subject.apply_map(np.zeros((2 * H, 2 * W, 3), np.uint8), D)  # a map made at half size scales up
    assert big.shape == (2 * H, 2 * W, 3)
    st = subject.stmap(D)
    assert st.shape == (H, W, 2)
    assert st[0, 0, 0] == pytest.approx((0 + 20 + 0.5) / W) and st[0, 0, 1] == pytest.approx(1 - 0.5 / H)


def test_pick_subject_is_the_person_the_ai_changed_most():
    real = np.full((H, W, 3), 90, np.uint8); ai = real.copy()
    ai[30:90, 200:260] = 230                                        # the AI changed the person on the right
    assert subject.pick_subject(real, ai, [[20, 30, 80, 90], [200, 30, 260, 90]]) == 1


def _sequence(n=6, drift=(7.0, -5.0)):
    frames = []
    for t in range(n):
        kr = _layout(cx=140 + 2 * t)
        ka = _layout(cx=140 + 2 * t + drift[0], cy=120 + drift[1], s=1.05)
        frames.append({"ai_frame": t, "real": _draw(kr), "ai": _draw(ka)})
    return frames


def test_subject_stage_pins_the_ai_person_onto_the_actor_and_reports_before_and_after():
    res = subject.subject_stage(_sequence(), fake_detect, box=[40, 20, 280, 220])
    rows = res["rows"]
    assert [r["verdict"] for r in rows] == ["warped"] * 6
    for r in rows:
        assert r["before"]["body"] > 5.0 and r["after"]["body"] < 1.5 and r["after"]["face"] < 1.5
    assert set(res["maps"]) == set(range(6))
    s = res["summary"]
    assert s["counts"] == {"warped": 6, "kept": 0, "none": 0}
    assert s["before"]["face"] > 5.0 and s["after"]["face"] < 1.5


def test_subject_stage_keeps_the_ground_only_frame_when_the_warp_would_make_it_worse():
    calls = {"n": 0}

    def worse_after(img, box):                                      # the re-detection on the result is way off
        K, S = fake_detect(img, box)
        calls["n"] += 1
        if calls["n"] > 12:                                         # 6 real + 6 AI first, then the results
            K = K + 30.0
        return K, S

    res = subject.subject_stage(_sequence(), worse_after, box=[40, 20, 280, 220])
    assert all(r["verdict"] == "kept" for r in res["rows"])
    assert res["maps"] == {}


def test_subject_stage_with_no_person_found_says_so():
    blank = [{"ai_frame": t, "real": np.zeros((H, W, 3), np.uint8), "ai": np.zeros((H, W, 3), np.uint8)}
             for t in range(3)]
    res = subject.subject_stage(blank, fake_detect, box=[40, 20, 280, 220])
    assert [r["verdict"] for r in res["rows"]] == ["none"] * 3 and res["maps"] == {}


def test_subject_stage_picks_the_changed_person_when_no_box_is_given():
    seq = _sequence(3)
    people = lambda img: [[0, 0, 30, 30], [40, 20, 280, 220]]       # a person in the corner who did not change
    res = subject.subject_stage(seq, fake_detect, find_people=people)
    assert res["box"] == [40, 20, 280, 220]
    assert all(r["verdict"] == "warped" for r in res["rows"])


def test_dwpose_paths_point_into_the_comfyui_controlnet_aux_install(tmp_path):
    with pytest.raises(ValueError, match="DWPose"):
        subject.dwpose_paths(tmp_path / "custom_nodes" / "comfyui_controlnet_aux")
    aux = tmp_path / "custom_nodes" / "comfyui_controlnet_aux"
    pose = aux / "ckpts" / "hr16" / "DWPose-TorchScript-BatchSize5" / "dw-ll_ucoco_384_bs5.torchscript.pt"
    det = aux / "ckpts" / "yzd-v" / "DWPose" / "yolox_l.onnx"
    for f in (pose, det):
        f.parent.mkdir(parents=True); f.write_bytes(b"x")
    (aux / "src").mkdir()
    p = subject.dwpose_paths(aux)
    assert p["pose"] == pose and p["det"] == det and p["src"] == aux / "src"


def test_subject_box_does_not_collapse_onto_a_few_stray_points():
    """Live 11-29: a real frame with only 3 confident points shrank the box to 5 px and lost the person for good."""
    seq = _sequence(4)
    calls = []

    def flaky(img, box):
        calls.append([round(v) for v in box])
        K, S = fake_detect(img, box)
        if len(calls) == 1:                                         # the first real frame: only 3 points seen
            S = np.where(np.arange(133) < 3, S, 0.0)
        return K, S

    people = lambda img: [[40, 20, 280, 220]]
    res = subject.subject_stage(seq, flaky, find_people=people, box=[40, 20, 280, 220])
    later = calls[2:8:2]                                            # the boxes read on later real frames
    assert all((b[2] - b[0]) > 150 and (b[3] - b[1]) > 150 for b in later)
    assert [r["verdict"] for r in res["rows"][1:]] == ["warped"] * 3


def _striped():
    bg = np.zeros((H, W, 3), np.uint8)
    bg[:, ::6] = (0, 0, 120)                                    # red stripes: background the AI did not change
    return bg


def test_compose_moves_only_the_person_and_never_bends_the_background():
    """Live 11-29: warping the whole person region bent the road and a lane line around the person."""
    kr, ka = _layout(), _layout(cx=162.0, cy=110.0, s=1.08)
    real, ai = _striped(), _striped()
    for K, img in ((kr, real), (ka, ai)):
        img[:] = np.maximum(img, _draw(K))
    s = np.zeros(133); s[IDS] = 0.9
    D = subject.subject_map(kr, s, ka, s, (H, W))
    M = subject.person_matte(ai, real, kr, s, ka, s)
    out = subject.compose(ai, D, M, real)
    bg = _striped()
    hull = subject.region_weight(np.vstack([kr[IDS], ka[IDS]]), (H, W)) > 0
    person = (np.abs(ai.astype(int) - real.astype(int)).max(axis=2) > 0)
    person = cv2.dilate(person.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0   # the matte's soft edge
    free = hull & ~person                                       # inside the warp's reach, but plain background
    assert free.sum() > 500
    assert np.abs(out[free].astype(int) - bg[free].astype(int)).max() <= 2
    k_out, s_out = fake_detect(out, None)
    assert subject.group_err(kr, s, k_out, s_out)["body"] < 1.5


def test_subject_stage_picks_the_person_on_the_frame_the_ai_changed_most_not_the_first():
    """Live 11-29: three crowd runs picked an unchanged woman because the AI had changed nobody on frame 0."""
    seq = []
    for t in range(6):
        kr = _layout(cx=140 + 2 * t)
        changed = t >= 3                                            # the AI person only from frame 3
        ka = _layout(cx=140 + 2 * t + (7.0 if changed else 0.0), cy=120 - (5.0 if changed else 0.0), s=1.05 if changed else 1.0)
        real, ai = _draw(kr), _draw(ka)
        decoy = (5, 5, 25, 25)                                      # an unchanged person in the corner on every frame
        for img in (real, ai):
            img[5:25, 5:25] = (40, 40, 40)
        seq.append({"ai_frame": t, "real": real, "ai": ai})
    people = lambda img: [[5, 5, 25, 25], [40, 20, 280, 220]]
    res = subject.subject_stage(seq, fake_detect, find_people=people)
    assert res["box"] == [40, 20, 280, 220]
    assert [r["verdict"] for r in res["rows"][3:]] == ["warped"] * 3


def test_subject_stage_says_so_when_the_ai_changed_nobody():
    seq = [{"ai_frame": t, "real": _draw(_layout()), "ai": _draw(_layout())} for t in range(3)]
    people = lambda img: [[40, 20, 280, 220]]
    with pytest.raises(ValueError, match="changed nobody"):
        subject.subject_stage(seq, fake_detect, find_people=people)
