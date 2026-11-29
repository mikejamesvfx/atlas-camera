"""Build the Conform to plate workflows (2026-11-30): flat, and the same graph as one subgraph.

    python tools/build_conform_workflow.py [out_dir]

Writes atlas_conform_to_plate.json (flat) and atlas_conform_to_plate_subgraph.json (one subgraph,
"Atlas · Conform to plate") into out_dir (default docs/conform/). Not under examples/: shipped examples must run
green through tools/workflow_benchmark.py against a live ComfyUI first.
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

AI_MOVIE = "X:/path/to/ai_movie.mp4"
PLATE = "X:/path/to/real_plate.mp4"


def _vhs_load(nid, pos, title, path):
    return {"id": nid, "type": "VHS_LoadVideoPath", "pos": pos, "size": [340, 300], "flags": {}, "order": 0,
            "mode": 0, "title": title, "inputs": [],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []},
                        {"name": "frame_count", "type": "INT", "links": None},
                        {"name": "audio", "type": "AUDIO", "links": None},
                        {"name": "video_info", "type": "VHS_VIDEOINFO", "links": None}],
            "properties": {"Node name for S&R": "VHS_LoadVideoPath"},
            "widgets_values": {"video": path, "force_rate": 0, "custom_width": 0, "custom_height": 0,
                               "frame_load_cap": 0, "skip_first_frames": 0, "select_every_nth": 1,
                               "format": "None"}}


def _vhs_save(nid, pos, title, prefix):
    return {"id": nid, "type": "VHS_VideoCombine", "pos": pos, "size": [340, 600], "flags": {}, "order": 9,
            "mode": 0, "title": title,
            "inputs": [{"name": "images", "type": "IMAGE", "link": None},
                       {"name": "audio", "type": "AUDIO", "link": None, "shape": 7},
                       {"name": "meta_batch", "type": "VHS_BatchManager", "link": None, "shape": 7},
                       {"name": "vae", "type": "VAE", "link": None, "shape": 7}],
            "outputs": [{"name": "Filenames", "type": "VHS_FILENAMES", "links": None}],
            "properties": {"Node name for S&R": "VHS_VideoCombine"},
            "widgets_values": {"frame_rate": 24, "loop_count": 0, "filename_prefix": prefix,
                               "format": "video/h264-mp4", "pix_fmt": "yuv420p", "crf": 14, "save_metadata": True,
                               "trim_to_audio": False, "pingpong": False, "save_output": True}}


def _node(nid, typ, pos, inputs, outputs, widgets, title=None, size=(320, 200)):
    n = {"id": nid, "type": typ, "pos": pos, "size": list(size), "flags": {}, "order": 1, "mode": 0,
         "inputs": [{"name": nm, "type": t, "link": None, **({"shape": 7} if opt else {})} for nm, t, opt in inputs],
         "outputs": [{"name": nm, "type": t, "links": []} for nm, t in outputs],
         "properties": {"Node name for S&R": typ}, "widgets_values": widgets}
    if title:
        n["title"] = title
    return n


def conform_nodes(base=10, x=420):
    """The five Atlas nodes (ids base..base+4) and the links between them."""
    match = _node(base, "AtlasConformMatch", [x, 0],
                  [("ai_images", "IMAGE", False), ("plate_images", "IMAGE", False), ("added_mask", "MASK", True)],
                  [("warps", "CONFORM_WARPS"), ("report", "STRING")], [-1, 1280])
    warp = _node(base + 1, "AtlasConformWarp", [x + 360, 0],
                 [("ai_images", "IMAGE", False), ("plate_images", "IMAGE", False), ("warps", "CONFORM_WARPS", False)],
                 [("image", "IMAGE"), ("valid", "MASK"), ("plate", "IMAGE"), ("report", "STRING")], ["black"])
    pose = _node(base + 2, "AtlasDWPoseLoader", [x + 360, 260], [], [("dwpose", "ATLAS_DWPOSE"), ("info", "STRING")],
                 ["auto", ""])
    subj = _node(base + 3, "AtlasSubjectConform", [x + 720, 0],
                 [("ground_images", "IMAGE", False), ("plate_images", "IMAGE", False), ("dwpose", "ATLAS_DWPOSE", False)],
                 [("image", "IMAGE"), ("person", "MASK"), ("stmap", "ATLAS_STMAP"), ("check", "IMAGE"),
                  ("report", "STRING")], [True, "", 1920], size=(340, 260))
    stw = _node(base + 4, "AtlasSTMapWrite", [x + 1100, 300], [("stmap", "ATLAS_STMAP", False)], [("path", "STRING")],
                ["atlas_conform/shot", "subject_stmap", 1001])
    inner = [(match, 0, warp, 2, "CONFORM_WARPS"), (warp, 0, subj, 0, "IMAGE"), (warp, 2, subj, 1, "IMAGE"),
             (pose, 0, subj, 2, "ATLAS_DWPOSE"), (subj, 2, stw, 0, "ATLAS_STMAP")]
    return [match, warp, pose, subj, stw], inner


class Graph:
    def __init__(self):
        self.nodes, self.links, self.next = [], [], 1

    def add(self, *nodes):
        self.nodes.extend(nodes)

    def link(self, a, a_slot, b, b_slot, typ):
        lid = self.next
        self.next += 1
        a["outputs"][a_slot]["links"] = (a["outputs"][a_slot]["links"] or []) + [lid]
        b["inputs"][b_slot]["link"] = lid
        self.links.append([lid, a["id"], a_slot, b["id"], b_slot, typ])
        return lid


def _preview(nid, pos, title):
    return _node(nid, "PreviewAny", pos, [("source", "*", False)], [], [], title=title, size=(420, 200))


def _workflow(g: Graph, extra_defs=None):
    wf = {"id": str(uuid.uuid4()), "revision": 0, "last_node_id": max(n["id"] for n in g.nodes),
          "last_link_id": g.next - 1, "nodes": g.nodes, "links": g.links, "groups": [], "config": {},
          "extra": {"ds": {"scale": 0.7, "offset": [40, 80]}}, "version": 0.4}
    if extra_defs:
        wf["definitions"] = {"subgraphs": extra_defs}
    return wf


def flat():
    g = Graph()
    ai = _vhs_load(1, [0, 0], "AI movie (made from the plate)", AI_MOVIE)
    pl = _vhs_load(2, [0, 340], "real plate", PLATE)
    nodes, inner = conform_nodes()
    match, warp, _pose, subj, stw = nodes
    save = _vhs_save(20, [1600, -300], "conformed movie", "atlas_conform/shot/conformed")
    check = _vhs_save(21, [1600, 340], "check: plate | ground | ground + person", "atlas_conform/shot/check")
    rep = _preview(22, [1600, 1000], "subject report")
    g.add(ai, pl, *nodes, save, check, rep)
    for a in (ai,):
        g.link(a, 0, match, 0, "IMAGE"); g.link(a, 0, warp, 0, "IMAGE")
    g.link(pl, 0, match, 1, "IMAGE"); g.link(pl, 0, warp, 1, "IMAGE")
    for a, s, b, t, typ in inner:
        g.link(a, s, b, t, typ)
    g.link(subj, 0, save, 0, "IMAGE"); g.link(subj, 3, check, 0, "IMAGE"); g.link(subj, 4, rep, 0, "STRING")
    return _workflow(g)


def subgraph():
    sid = "a7c0f0e2-5c1e-4d6b-9a77-c0f0a11a7e13"
    nodes, inner = conform_nodes(base=10, x=300)
    match, warp, pose, subj, stw = nodes
    links, nxt = [], [100]

    def ln(o, os_, t, ts, typ):
        lid = nxt[0]; nxt[0] += 1
        links.append({"id": lid, "origin_id": o, "origin_slot": os_, "target_id": t, "target_slot": ts, "type": typ})
        return lid
    ins = [("ai_images", "IMAGE"), ("plate_images", "IMAGE"), ("anchor", "INT"), ("pin_person", "BOOLEAN"),
           ("box", "STRING"), ("work_width", "INT")]
    outs = [("image", "IMAGE"), ("person", "MASK"), ("stmap_path", "STRING"), ("check", "IMAGE"), ("report", "STRING")]
    sg_in = [{"id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"atlas-conform-in-{n}")), "name": n, "type": t,
              "linkIds": [], "pos": [100, 40 + 30 * k]} for k, (n, t) in enumerate(ins)]
    sg_out = [{"id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"atlas-conform-out-{n}")), "name": n, "type": t,
               "linkIds": [], "pos": [1700, 40 + 30 * k]} for k, (n, t) in enumerate(outs)]

    def node_in(node, name, lid, widget=False):
        for i, e in enumerate(node["inputs"]):
            if e["name"] == name:
                e["link"] = lid
                return i
        node["inputs"].append({"name": name, "type": None, "widget": {"name": name}, "link": lid})
        return len(node["inputs"]) - 1

    def from_in(k, node, name, typ, widget=False):
        slot_guess = next((i for i, e in enumerate(node["inputs"]) if e["name"] == name), len(node["inputs"]))
        lid = ln(-10, k, node["id"], slot_guess, typ)
        i = node_in(node, name, lid)
        if widget:
            node["inputs"][i]["type"] = typ
        links[-1]["target_slot"] = i
        sg_in[k]["linkIds"].append(lid)

    def to_out(k, node, slot, typ):
        lid = ln(node["id"], slot, -20, k, typ)
        node["outputs"][slot]["links"].append(lid)
        sg_out[k]["linkIds"].append(lid)

    from_in(0, match, "ai_images", "IMAGE"); from_in(0, warp, "ai_images", "IMAGE")
    from_in(1, match, "plate_images", "IMAGE"); from_in(1, warp, "plate_images", "IMAGE")
    from_in(2, match, "anchor", "INT", widget=True)
    from_in(3, subj, "enabled", "BOOLEAN", widget=True)
    from_in(4, subj, "box", "STRING", widget=True)
    from_in(5, subj, "work_width", "INT", widget=True)
    for a, s, b, t, typ in inner:
        lid = ln(a["id"], s, b["id"], t, typ)
        a["outputs"][s]["links"].append(lid); b["inputs"][t]["link"] = lid
    to_out(0, subj, 0, "IMAGE"); to_out(1, subj, 1, "MASK"); to_out(2, stw, 0, "STRING")
    to_out(3, subj, 3, "IMAGE"); to_out(4, subj, 4, "STRING")
    definition = {"id": sid, "version": 1, "state": {"lastGroupId": 0, "lastNodeId": 20, "lastLinkId": nxt[0],
                                                     "lastRerouteId": 0},
                  "revision": 0, "config": {}, "name": "Atlas · Conform to plate",
                  "inputNode": {"id": -10, "bounding": [0, 0, 160, 220]},
                  "outputNode": {"id": -20, "bounding": [1700, 0, 160, 190]},
                  "inputs": sg_in, "outputs": sg_out, "widgets": [], "nodes": nodes, "groups": [], "links": links,
                  "extra": {}}

    g = Graph()
    ai = _vhs_load(1, [0, 0], "AI movie (made from the plate)", AI_MOVIE)
    pl = _vhs_load(2, [0, 340], "real plate", PLATE)
    inst = {"id": 5, "type": sid, "pos": [420, 0], "size": [340, 260], "flags": {}, "order": 1, "mode": 0,
            "title": "Atlas · Conform to plate",
            "inputs": [{"name": "ai_images", "type": "IMAGE", "link": None},
                       {"name": "plate_images", "type": "IMAGE", "link": None},
                       {"name": "anchor", "type": "INT", "widget": {"name": "anchor"}, "link": None},
                       {"name": "pin_person", "type": "BOOLEAN", "widget": {"name": "pin_person"}, "link": None},
                       {"name": "box", "type": "STRING", "widget": {"name": "box"}, "link": None},
                       {"name": "work_width", "type": "INT", "widget": {"name": "work_width"}, "link": None}],
            "outputs": [{"name": n, "type": t, "links": []} for n, t in outs],
            "properties": {"proxyWidgets": [], "previewExposures": []}, "widgets_values": [-1, True, "", 1920]}
    save = _vhs_save(20, [900, -300], "conformed movie", "atlas_conform/shot/conformed")
    check = _vhs_save(21, [900, 340], "check: plate | ground | ground + person", "atlas_conform/shot/check")
    rep = _preview(22, [900, 1000], "subject report")
    g.add(ai, pl, inst, save, check, rep)
    g.link(ai, 0, inst, 0, "IMAGE"); g.link(pl, 0, inst, 1, "IMAGE")
    g.link(inst, 0, save, 0, "IMAGE"); g.link(inst, 3, check, 0, "IMAGE"); g.link(inst, 4, rep, 0, "STRING")
    return _workflow(g, [definition])


# ---- layout + notes (2026-11-30 cleanup): groups and a READ ME in the learn-library style -------------------------
README = """# Conform an AI movie back onto the plate

Takes an AI movie that was made from a real plate and pins it back onto that plate. The camera first (a homography per frame on static ground), then the AI-changed person onto the actor (DWPose whole body, 133 points). Writes 32-bit ST map EXRs so the person warp can be redone in comp.

**You give:** AI movie (made from the plate), the real plate

**You get:** conformed movie, a check movie (plate | ground | ground + person), a report, ST map EXRs + json

**Run it**
1. Set both video paths. Keep custom_width 1920 and custom_height 1080 on both loaders for a 4K source (4K as float needs about 19 GB of RAM).
2. anchor -1 finds the plate frame AI frame 0 came from. Set it if you know it.
3. Leave pin the person on. Give a box (x0, y0, x1, y1 on the plate's first frame) if more than one person changed.
4. Run.

**Tips**
- One person per node: chain a second Atlas Subject Conform with its own box.
- If the AI changed nobody, the person step passes through and the report says why.
- ST map EXRs: R = s, G = t (up), A = where the person lands. Apply them to the ground-conformed movie in comp.
- No optical flow in the person warp: where the AI changed the pose the actor's ghost can show at the edge.

*Menu: Atlas / 13 Conform. Groups run left to right: inputs, settings, engine, save.*"""

STAGE = {"readme": "#432", "in": "#8a5a1e", "set": "#2a6a4a", "eng": "#3f5f8f", "out": "#6a3a6a"}


def _note(nid, pos, size, text, color="#432"):
    return {"id": nid, "type": "MarkdownNote", "pos": pos, "size": size, "flags": {}, "order": 0, "mode": 0,
            "inputs": [], "outputs": [], "properties": {}, "color": color, "bgcolor": "#2b2118", "widgets_values": [text]}


def _group(title, x, y, w, h, color):
    return {"title": title, "bounding": [x, y, w, h], "color": color, "font_size": 24, "flags": {}}


def _prim(nid, typ, out_type, pos, title, widgets):
    return {"id": nid, "type": typ, "pos": pos, "size": [300, 82], "flags": {}, "order": 0, "mode": 0, "title": title,
            "inputs": [], "outputs": [{"name": out_type, "type": out_type, "links": []}],
            "properties": {"Node name for S&R": typ}, "widgets_values": widgets}


def _place(wf, nid, pos, size=None):
    for n in wf["nodes"]:
        if n["id"] == nid:
            n["pos"] = pos
            if size:
                n["size"] = size


def _loaders_4k(wf):
    for n in wf["nodes"]:
        if n["type"] == "VHS_LoadVideoPath":
            n["widgets_values"]["custom_width"], n["widgets_values"]["custom_height"] = 1920, 1080


def dress_flat(wf):
    _loaders_4k(wf)
    wf["nodes"].append(_note(30, [-780, 0], [720, 820], README))
    _place(wf, 1, [0, 0], [360, 330]); _place(wf, 2, [0, 400], [360, 330])
    _place(wf, 10, [460, 0], [320, 110]); _place(wf, 11, [840, 0], [320, 130])
    _place(wf, 12, [460, 400], [320, 110]); _place(wf, 13, [840, 400], [340, 200]); _place(wf, 14, [1240, 400], [320, 130])
    _place(wf, 20, [1680, 0], [360, 640]); _place(wf, 21, [2080, 0], [360, 640]); _place(wf, 22, [1680, 700], [760, 200])
    wf["groups"] = [
        _group("0  READ ME", -800, -60, 760, 900, STAGE["readme"]),
        _group("1  YOUR INPUTS", -20, -60, 400, 810, STAGE["in"]),
        _group("4  CAMERA: find the frame, fit + warp", 440, -60, 740, 220, STAGE["eng"]),
        _group("5  PERSON: DWPose, pin to the actor, ST map", 440, 340, 1140, 290, STAGE["eng"]),
        _group("7  FINISH + SAVE", 1660, -60, 800, 980, STAGE["out"])]
    for i, gr in enumerate(wf["groups"], 1):
        gr["id"] = i
    wf["last_node_id"] = max(n["id"] for n in wf["nodes"])
    return wf


def dress_subgraph(wf):
    _loaders_4k(wf)
    sg = wf["definitions"]["subgraphs"][0]
    # inside the subgraph: camera row on top, person row under it
    pos = {10: ([0, 0], [320, 110]), 11: ([380, 0], [320, 130]), 12: ([0, 380], [320, 110]),
           13: ([380, 380], [340, 200]), 14: ([780, 380], [320, 130])}
    for n in sg["nodes"]:
        if n["id"] in pos:
            n["pos"], n["size"] = pos[n["id"]]
    sg["nodes"][0]["title"] = "match: AI frame 0 to its plate frame"
    sg["nodes"][1]["title"] = "warp the AI movie into the plate camera"
    sg["nodes"][2]["title"] = "DWPose whole body"
    sg["nodes"][3]["title"] = "pin the AI person onto the actor"
    sg["nodes"][4]["title"] = "write ST map EXRs"
    sg["inputNode"]["bounding"] = [-340, 60, 160, 220]
    sg["outputNode"]["bounding"] = [1260, 60, 160, 190]
    sg["groups"] = [_group("camera onto the plate", -20, -60, 740, 230, STAGE["eng"]),
                    _group("person onto the actor", -20, 320, 1140, 300, STAGE["eng"])]
    for i, gr in enumerate(sg["groups"], 1):
        gr["id"] = i
    sg["state"]["lastGroupId"] = len(sg["groups"])

    # outside: READ ME, inputs, settings as primitives wired into the promoted inputs, engine, save
    inst = next(n for n in wf["nodes"] if n["id"] == 5)
    inst["pos"], inst["size"] = [860, 0], [340, 250]
    _place(wf, 1, [0, 0], [360, 330]); _place(wf, 2, [0, 400], [360, 330])
    _place(wf, 20, [1300, 0], [360, 640]); _place(wf, 21, [1700, 0], [360, 640]); _place(wf, 22, [1300, 700], [760, 200])
    prims = [_prim(40, "PrimitiveInt", "INT", [460, 0], "anchor (-1 = find it)", [-1, "fixed"]),
             _prim(41, "PrimitiveBoolean", "BOOLEAN", [460, 130], "pin the person", [True]),
             _prim(42, "PrimitiveString", "STRING", [460, 260], "box x0, y0, x1, y1 (empty = auto)", [""]),
             _prim(43, "PrimitiveInt", "INT", [460, 390], "work width (faces need the pixels)", [1920, "fixed"])]
    lid = wf["last_link_id"]
    for k, p in enumerate(prims):
        lid += 1
        p["outputs"][0]["links"] = [lid]
        inst["inputs"][2 + k]["link"] = lid
        wf["links"].append([lid, p["id"], 0, 5, 2 + k, p["outputs"][0]["type"]])
    wf["nodes"] += prims + [_note(30, [-780, 0], [720, 820], README)]
    wf["last_link_id"] = lid
    wf["groups"] = [
        _group("0  READ ME", -800, -60, 760, 900, STAGE["readme"]),
        _group("1  YOUR INPUTS", -20, -60, 400, 810, STAGE["in"]),
        _group("2  SETTINGS", 440, -60, 340, 550, STAGE["set"]),
        _group("4-6  ENGINE (double-click to open)", 840, -60, 380, 330, STAGE["eng"]),
        _group("7  FINISH + SAVE", 1280, -60, 800, 980, STAGE["out"])]
    for i, gr in enumerate(wf["groups"], 1):
        gr["id"] = i
    wf["last_node_id"] = max(n["id"] for n in wf["nodes"])
    return wf


def main(out_dir=None):
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "docs" / "conform"
    out.mkdir(parents=True, exist_ok=True)
    for name, wf in (("atlas_conform_to_plate.json", dress_flat(flat())), ("atlas_conform_to_plate_subgraph.json", dress_subgraph(subgraph()))):
        (out / name).write_text(json.dumps(wf, indent=1, ensure_ascii=False), encoding="utf-8")
        print(out / name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
