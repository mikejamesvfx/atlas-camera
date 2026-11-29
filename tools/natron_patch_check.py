"""Check AtlasPatchWrite output in a real compositor (Natron), headless.

    python tools/natron_patch_check.py <patch folder or .json> [--frames 1001,1025] [--natron PATH]

For each frame: runs the folder's `<prefix>_natron.py` under NatronRenderer with ATLAS_NATRON_OUT set (patch only,
no plate), reads Natron's render back, places both it and the patch EXR on the format by their own dataWindows
and compares every pixel. PASS = same placement, same pixels (Natron adds an empty 1 px border; that is ignored).

Natron 2.5 (open source, https://natrongithub.github.io/) stands in for Nuke and for in-house compositors: if a
compositor that honours the OpenEXR dataWindow / displayWindow and premultiplied alpha lands the patch, any of them
should. NatronRenderer is found from --natron, $NATRON_RENDERER, or PATH. Needs numpy + OpenImageIO (else the
pure-Python reader in atlas_camera.plate.exr_lite is used for the patch side).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _full_frame(path: str):
    """(H, W, 4) float32 on the display window, pixels placed by the dataWindow."""
    import numpy as np
    try:
        import OpenImageIO as oi
        inp = oi.ImageInput.open(path)
        sp = inp.spec()
        px = inp.read_image("float")
        inp.close()
        x, y, w, h, fw, fh = sp.x, sp.y, sp.width, sp.height, sp.full_width, sp.full_height
        names = list(sp.channelnames)
        chans = {n: px[..., i] for i, n in enumerate(names)}
    except ImportError:
        from atlas_camera.plate.exr_lite import read_exr
        chans, hdr = read_exr(path)
        x0, y0, x1, y1 = hdr["_dataWindow"]
        _, _, fx1, fy1 = hdr["_displayWindow"]
        x, y, w, h, fw, fh = x0, y0, x1 - x0 + 1, y1 - y0 + 1, fx1 + 1, fy1 + 1
    pad = 8
    out = np.zeros((fh + 2 * pad, fw + 2 * pad, 4), np.float32)
    for k, c in enumerate("RGBA"):
        if c in chans:
            out[pad + y: pad + y + h, pad + x: pad + x + w, k] = chans[c]
    return out[pad:-pad, pad:-pad]


def _natron_renderer(given: str | None) -> str:
    for cand in (given, os.environ.get("NATRON_RENDERER"), shutil.which("NatronRenderer")):
        if cand and Path(cand).is_file():
            return cand
    raise SystemExit("NatronRenderer not found: pass --natron or set NATRON_RENDERER")


def _run_natron(natron: str, script: Path, env: dict, rendered: Path, timeout: float = 240.0) -> str:
    """Run NatronRenderer on `script`. NatronRenderer 2.5 on Windows sometimes renders and then never exits, so
    once `rendered` exists and its size stops changing the process tree is stopped. Returns the console log."""
    import time
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out:
        proc = subprocess.Popen([natron, "--no-settings", str(script)], env=env, stdout=out, stderr=subprocess.STDOUT)
        t0, last = time.time(), -1
        while proc.poll() is None and time.time() - t0 < timeout:
            time.sleep(1.0)
            if rendered.exists():
                size = rendered.stat().st_size
                if size == last and size > 0:
                    break                      # written and stable: done, whether or not Natron exits
                last = size
        if proc.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
            else:
                proc.kill()
            proc.wait(timeout=30)
        out.seek(0)
        return out.read()


def check(folder_or_json: str, frames: list[int] | None, natron: str, tol: float = 1e-3) -> bool:
    p = Path(folder_or_json)
    meta_path = p if p.suffix == ".json" else next(p.glob("*.json"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    script = meta_path.with_name(meta_path.stem + "_natron.py")
    if not script.exists():
        raise SystemExit(f"{script.name} missing: re-run AtlasPatchWrite with a Comp Kit build that writes it")
    frames = frames or sorted({meta["first"], (meta["first"] + meta["last"]) // 2, meta["last"]})
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for f in frames:
            out = Path(tmp) / "natron.####.exr"
            env = dict(os.environ, ATLAS_NATRON_OUT=out.as_posix(), ATLAS_NATRON_FIRST=str(f), ATLAS_NATRON_LAST=str(f))
            # patch only: the plate is the comper's; placement + pixels of the patch is what is checked
            if meta.get("plate"):
                tmp_meta = dict(meta, plate="")
                script_text = script.read_text(encoding="utf-8")
                start = script_text.index("cfg = ")
                end = script_text.index("\n", start)
                from atlas_camera.plate.nuke_text import py_literal
                script_text = script_text[:start] + f"cfg = {py_literal(tmp_meta)}" + script_text[end:]
                run_script = Path(tmp) / "patch_only_natron.py"
                run_script.write_text(script_text, encoding="utf-8")
            else:
                run_script = script
            rendered = Path(tmp) / f"natron.{f:04d}.exr"
            log = _run_natron(natron, run_script, env, rendered)
            if not rendered.exists():
                print(f"frame {f}: FAIL, Natron wrote nothing\n{log[-1500:]}")
                ok = False
                continue
            ours = _full_frame(str(Path(meta["sequence"].replace("####", f"{f:04d}"))))
            theirs = _full_frame(str(rendered))
            if ours.shape != theirs.shape:
                print(f"frame {f}: FAIL, format {ours.shape[:2]} vs Natron {theirs.shape[:2]}")
                ok = False
                continue
            diff = float(abs(ours - theirs).max())
            alpha = (float(ours[..., 3].sum()), float(theirs[..., 3].sum()))
            good = diff <= tol
            ok &= good
            print(f"frame {f}: {'PASS' if good else 'FAIL'}  max diff {diff:.2e}, alpha sum ours {alpha[0]:.1f} "
                  f"natron {alpha[1]:.1f}, format {ours.shape[1]}x{ours.shape[0]}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("patch", help="AtlasPatchWrite folder or its .json")
    ap.add_argument("--frames", default="", help="comma list, default first / middle / last")
    ap.add_argument("--natron", default=None, help="path to NatronRenderer(.exe)")
    a = ap.parse_args()
    frames = [int(x) for x in a.frames.split(",") if x.strip()] or None
    sys.exit(0 if check(a.patch, frames, _natron_renderer(a.natron)) else 1)


if __name__ == "__main__":
    main()
