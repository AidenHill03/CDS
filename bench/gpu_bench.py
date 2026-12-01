"""bench/gpu_bench.py -- fixed views on GPU float32, GPU float64 and the CPU.

    PYTHONPATH=cdx/build python -m bench.gpu_bench [--res 1024] [--repeat 3] [--out bench/results]

Writes a markdown table to bench/results/gpu-<date>-<gpu>.md (and prints it):
the GPU's name and driver, the CPU, and the best of --repeat timings per
case and engine, after one untimed warm-up (shader compile). A case or
engine the GPU cannot run yet says why instead of a time. The Auto column is
what the app does by default (app/gpu/routing.py, display-exact): GPU
float32, then the float64 fix-up on the fastest validated float64 engine
(GPU or CPU, named), with the share of pixels recomputed and the time split
between the two; past the float32 limit, that float64 engine alone.

Cases (prompt C): Mandelbrot at the default view and at zoom 1e-4, a
degree-6 rational family (CPU only: the GPU kernels are for certified
polynomials), Lyapunov, every other mode ported in steps 2-3, and a cubic
whose critical points move with a (step 4a). The
degree-6 multibrot (polynomial) is timed as the GPU's degree-6 case.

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
from app.gpu.routing import Decision, past_float32_precision  # noqa: F401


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
    from app.lyapunov import LyapunovConfig
    from app.targets import legacy_preset
    m = cdx.RationalMap.mandelbrot()
    seahorse = complex(-0.743643887037151, 0.131825904205330)
    rational6 = cdx.RationalMap.from_expression("(z^6 + a)/(z^5 - 1)", "a", {}, "rational6")
    moving = cdx.RationalMap.from_expression("z^3 + a*z + 1", "a", {}, "moving cubic")   # step 4a
    return [
        # (name, map, a, mode, centre, scale, max_iter, render_map keywords)
        ("Mandelbrot, default view", m, 0j, "parameter", complex(-0.75, 0), 1.5, 500, {}),
        ("Mandelbrot, zoom 1e-4 (seahorse)", m, 0j, "parameter", seahorse, 1e-4, 1000, {}),
        ("Julia z² + (−0.12 + 0.75i)", m, complex(-0.12, 0.75), "julia", 0j, 1.5, 500, {}),
        ("multibrot 6 (polynomial)", cdx.RationalMap.multibrot(6), 0j, "parameter", 0j, 1.3, 500, {}),
        ("Green's, Mandelbrot", m, 0j, "parameter_greens", complex(-0.75, 0), 1.5, 500, {}),
        ("Green's, Julia z² + (−0.12 + 0.75i)", m, complex(-0.12, 0.75), "greens", 0j, 1.5, 500, {}),
        ("L(a), Mandelbrot", m, 0j, "parameter_lyapunov_exponent", complex(-0.75, 0), 1.5, 500, {}),
        ("Lyapunov χ, Mandelbrot", m, 0j, "parameter_lyapunov", complex(-0.75, 0), 1.5, 500,
         {"lyapunov": LyapunovConfig()}),
        ("Lyapunov χ, Julia z² + (−0.12 + 0.75i)", m, complex(-0.12, 0.75), "lyapunov", 0j, 1.5, 500,
         {"lyapunov": LyapunovConfig()}),
        ("Targets, Mandelbrot (1, ∞)", m, 0j, "parameter_targets", complex(-0.75, 0), 1.5, 500,
         {"targets": legacy_preset()}),
        ("Basins, Julia z² − 1", m, complex(-1.0, 0), "basin", 0j, 1.8, 500, {}),
        ("Period, Mandelbrot", m, 0j, "parameter_period", complex(-0.75, 0), 1.5, 500, {}),
        ("z³ + az + 1, slowest (moving critical points)", moving, 0j, "parameter", complex(0, 0.1), 2.2,
         500, {}),
        ("L(a), z³ + az + 1", moving, 0j, "parameter_lyapunov_exponent", complex(0, 0.1), 2.2, 500, {}),
        ("Lyapunov χ, z³ + az + 1 (max)", moving, 0j, "parameter_lyapunov", complex(0, 0.1), 2.2, 500,
         {"lyapunov": LyapunovConfig()}),
        ("Period, z³ + az + 1", moving, 0j, "parameter_period", complex(0, 0.1), 2.2, 500, {}),
        ("degree-6 rational (z⁶ + a)/(z⁵ − 1)", rational6, 0j, "parameter", 0j, 2.0, 200, {}),
    ]


def time_cpu(m, a, mode, vp, st, repeat, kw=None):
    from app.session import render_map
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        render_map(m, a, vp, st, mode, **(kw or {}))
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0


def time_gpu(engine, kind, m, a, mode, vp, st, repeat, kw=None):
    kw = kw or {}
    if mode not in routing.GPU_MODES:
        return "not on the GPU yet"
    plan = routing.escape_plan(m, a, vp, st, mode)
    if "targets" in kw:
        plan = routing.targets_plan(plan, kw["targets"], a,
                                    "parameter" if mode == "parameter_targets" else "julia")
    if not plan["ok"]:
        return f"not on the GPU yet ({plan['reason']})"
    extra = {"lyapunov": kw.get("lyapunov"), "critical_index": 0}
    routing.render_on_gpu(engine, Decision(kind), plan, mode, vp, st, extra=extra)   # compile + warm up
    best = float("inf")
    for _ in range(repeat):
        _, rep = routing.render_on_gpu(engine, Decision(kind), plan, mode, vp, st, extra=extra)
        best = min(best, rep.ms)
    return best


def time_auto(engine, m, a, mode, vp, st, repeat, kw=None):
    """Auto through render_map, best total of `repeat` after a warm-up: the
    EngineReport (engine, ms, gpu_ms, fixup_ms, fixup_fraction, fixup_engine),
    or None when Auto rendered on the CPU."""
    from app.session import render_map
    best = None
    for i in range(repeat + 1):   # the first is the warm-up
        rep = routing.EngineReport()
        render_map(m, a, vp, st, mode, engine="auto", gpu=engine, report=rep, **(kw or {}))
        if rep.engine == "cpu":
            return None
        if i and (best is None or rep.ms < best.ms):
            best = rep
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default="bench/results")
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
             ,
             f"- CPU: {cpu_name()} ({os.cpu_count()} threads); {platform.system()} {platform.release()} "
             f"{platform.machine()}",
             f"- Auto's float64 engine here: {'GPU' if routing.fp64_beats_cpu(engine) else 'CPU'} "
             f"(validated, and faster than the CPU at {routing.FP64_BENCH_RES}²)",
             f"- {args.res}² pixels, best of {args.repeat} after one warm-up; times in ms. "
             "Auto speed-up: CPU time over Auto's. Auto is display-exact (labels as float64, "
             "values within 1e-4, the painted image within one colour level); Engine = CPU is "
             "the bit-exact reference.", ""]
    header = ("| case | max_iter | Auto: total (float32 + fix-up), fix-up share and engine | " + " | ".join(
        {"gpu32": "raw GPU float32", "gpu64": "raw GPU float64"}[k] for k in kinds)
        + " | CPU | Auto speed-up |")
    lines += [header, "|" + "---|" * (header.count("|") - 1)]
    for name, m, a, mode, center, scale, max_iter, kw in cases():
        vp = cdx.Viewport(center, scale, args.res)
        st = cdx.RenderSettings()
        st.max_iter = max_iter
        cells = []
        past = past_float32_precision(vp)
        auto = time_auto(engine, m, a, mode, vp, st, args.repeat, kw) if kinds else None
        if auto is not None and auto.engine == "gpu32fix":
            auto_cell = (f"{auto.ms:.0f} ({auto.gpu_ms:.0f} + {auto.fixup_ms:.0f}), "
                         f"{100 * auto.fixup_fraction:.1f} % on {auto.fixup_engine}")
        elif auto is not None:
            auto_cell = f"{auto.ms:.0f}, GPU float64 ({auto.reason or 'chosen'})"
        else:
            auto_cell = ("CPU (past float32 precision)" if past and mode in routing.GPU_MODES
                         else "CPU (not on the GPU yet)")
        for k in kinds:
            t = time_gpu(engine, k, m, a, mode, vp, st, args.repeat, kw)
            if isinstance(t, str):
                cells.append(t)
            else:
                cells.append(f"{t:.0f}" + (" (past float32 precision)" if k == "gpu32" and past else ""))
        gpu_capable = mode in routing.GPU_MODES and routing.escape_plan(m, a, vp, st, mode)["ok"]
        if gpu_capable:
            cpu_cell = f"{time_cpu(m, a, mode, vp, st, args.repeat, kw):.0f}"
            cpu = float(cpu_cell)
        else:   # CPU only for now: timed at a quarter of the side, scaled by 16
            small = cdx.Viewport(center, scale, max(8, args.res // 4))
            cpu = 16.0 * time_cpu(m, a, mode, small, st, 1, kw)
            cpu_cell = f"≈{cpu:.0f} (timed at {small.resolution}², ×16)"
        speed = f"{cpu / auto.ms:.2f}×" if auto is not None else "1× (CPU)"
        lines.append(f"| {name} | {max_iter} | {auto_cell} | " + " | ".join(cells)
                     + f" | {cpu_cell} | {speed} |")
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
