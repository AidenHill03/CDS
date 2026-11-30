"""bench/gpu_bench.py -- fixed views on GPU float32, GPU float64 and the CPU.

    PYTHONPATH=cdx/build python -m bench.gpu_bench [--res 1024] [--repeat 3] [--out notes/bench]

Writes a markdown table to notes/bench/gpu-<date>-<gpu>.md (and prints it):
the GPU's name and driver, the CPU, and the best of --repeat timings per
case and engine, after one untimed warm-up (shader compile). A case or
engine the GPU cannot run yet says why instead of a time.

Cases (prompt C): Mandelbrot at the default view and at zoom 1e-4, a
degree-6 rational family, and Lyapunov. Only the escape-time modes have a
GPU kernel so far (step 1); the rational family and Lyapunov report the CPU
alone until steps 2-3 port them. The degree-6 multibrot (polynomial) is
timed too, as the GPU's degree-6 case for now.

Needs a display (an OpenGL 3.3 core context): not QT_QPA_PLATFORM=offscreen.
"""
from __future__ import annotations

import argparse
import datetime
import os
import platform
import re
import subprocess
import sys
import time

import cdx

from app.gpu import routing
from app.gpu.engine import GpuEngine
from app.gpu.routing import Decision, past_float32_precision


def cpu_name() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip()
        if sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def cases():
    m = cdx.RationalMap.mandelbrot()
    seahorse = complex(-0.743643887037151, 0.131825904205330)
    rational6 = cdx.RationalMap.from_expression("(z^6 + a)/(z^5 - 1)", "a", {}, "rational6")
    return [
        # (name, map, a, mode, centre, scale, max_iter)
        ("Mandelbrot, default view", m, 0j, "parameter", complex(-0.75, 0), 1.5, 500),
        ("Mandelbrot, zoom 1e-4 (seahorse)", m, 0j, "parameter", seahorse, 1e-4, 1000),
        ("Julia z² + (−0.12 + 0.75i)", m, complex(-0.12, 0.75), "julia", 0j, 1.5, 500),
        ("multibrot 6 (polynomial)", cdx.RationalMap.multibrot(6), 0j, "parameter", 0j, 1.3, 500),
        ("degree-6 rational (z⁶ + a)/(z⁵ − 1)", rational6, 0j, "parameter", 0j, 2.0, 200),
        ("Lyapunov χ, Mandelbrot", m, 0j, "parameter_lyapunov", complex(-0.75, 0), 1.5, 500),
    ]


def time_cpu(m, a, mode, vp, st, repeat):
    from app.session import render_map
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        render_map(m, a, vp, st, mode)
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0


def time_gpu(engine, kind, m, a, mode, vp, st, repeat):
    if mode not in routing.GPU_MODES:
        return "not on the GPU yet"
    plan = routing.escape_plan(m, a, vp, st, mode)
    if not plan["ok"]:
        return f"not on the GPU yet ({plan['reason']})"
    routing.render_on_gpu(engine, Decision(kind), plan, mode, vp, st)   # compile + warm up
    best = float("inf")
    for _ in range(repeat):
        _, rep = routing.render_on_gpu(engine, Decision(kind), plan, mode, vp, st)
        best = min(best, rep.ms)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default="notes/bench")
    args = ap.parse_args()

    from PySide6.QtWidgets import QApplication
    if sys.platform == "win32":
        from PySide6.QtCore import Qt
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication.instance() or QApplication(sys.argv)
    engine = GpuEngine()
    info = engine.info
    kinds = []
    if engine.available and routing.self_test(engine, False):
        kinds.append("gpu32")
    fp64 = routing.has_fp64(engine)
    if fp64:
        kinds.append("gpu64")

    lines = [f"# GPU benchmark — {datetime.date.today().isoformat()}", "",
             f"- GPU: {info.renderer or '—'} ({info.vendor or '—'})",
             f"- Driver / OpenGL: {info.version or '—'}",
             f"- GPU usable: {'yes' if engine.available else 'no — ' + info.reason}; "
             f"float64: {'yes' if fp64 else 'no'}"
             + (f"; float64 beats the CPU here: {routing.engine_fp64_beats_cpu(engine)}" if fp64 else ""),
             f"- CPU: {cpu_name()} ({os.cpu_count()} threads); {platform.system()} {platform.release()} "
             f"{platform.machine()}",
             f"- {args.res}² pixels, best of {args.repeat} after one warm-up; times in ms. "
             "Speed-up: CPU over the GPU engine Auto would use (not float32 past its limit).", ""]
    header = "| case | max_iter | " + " | ".join(
        {"gpu32": "GPU float32", "gpu64": "GPU float64"}[k] for k in kinds) + " | CPU | speed-up |"
    lines += [header, "|" + "---|" * (header.count("|") - 1)]
    for name, m, a, mode, center, scale, max_iter in cases():
        vp = cdx.Viewport(center, scale, args.res)
        st = cdx.RenderSettings()
        st.max_iter = max_iter
        cells = []
        auto_gpu = None   # the GPU time Auto would get (float32 only above its limit)
        past = past_float32_precision(vp)
        for k in kinds:
            t = time_gpu(engine, k, m, a, mode, vp, st, args.repeat)
            if isinstance(t, str):
                cells.append(t)
            else:
                cells.append(f"{t:.0f}" + (" (past float32 precision)" if k == "gpu32" and past else ""))
                if not (k == "gpu32" and past):
                    auto_gpu = t if auto_gpu is None else min(auto_gpu, t)
        if mode in routing.GPU_MODES:
            cpu_cell = f"{time_cpu(m, a, mode, vp, st, args.repeat):.0f}"
            cpu = float(cpu_cell)
        else:   # CPU only for now: timed at a quarter of the side, scaled by 16
            small = cdx.Viewport(center, scale, max(8, args.res // 4))
            cpu = 16.0 * time_cpu(m, a, mode, small, st, 1)
            cpu_cell = f"≈{cpu:.0f} (timed at {small.resolution}², ×16)"
        speed = f"{cpu / auto_gpu:.1f}×" if auto_gpu else "—"
        lines.append(f"| {name} | {max_iter} | " + " | ".join(cells) + f" | {cpu_cell} | {speed} |")
        print(lines[-1], flush=True)
    engine.shutdown()

    text = "\n".join(lines) + "\n"
    print()
    print(text)
    os.makedirs(args.out, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", (info.short_renderer if info.renderer else "no-gpu").lower()).strip("-")
    path = os.path.join(args.out, f"gpu-{datetime.date.today().isoformat()}-{slug}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
