# Rendering engine

**Render ▸ Rendering settings…** (also File ▸ Settings…, $KEY_app_settings) and **Render ▸ Coloring…** open as windows you can leave open while you work. Changes apply after a short pause; a value that is not valid shows its error under the field and is not applied. Settings are kept for next time.

![Rendering settings](img/rendering-settings.png)

- **Rendering** — the engine, the resolution ($RESOLUTION_MIN–$RESOLUTION_MAX pixels a side), the iteration limit ($MAX_ITER by default), the escape radius, the basin tolerance (a chordal distance, $BASIN_TOL by default) and the number of threads.
- **Parameter plane** — how several free critical points combine (see [View modes](guide:modes)).
- **Lyapunov** — metric, burn-in, N and strategy (see [Lyapunov](guide:lyapunov)).
- **Navigation** and **Cache** — how far the arrow keys move *a*, and how much memory finished renders may keep.
- **Coloring…** — palette, colour scaling, the Green's-function bands and contours, the Lyapunov colours, and the [Targets](guide:targets) table.

The thin bar under the planes shows a render's progress; hover over it for what is rendering, on which engine, and why when that is not the engine you chose.

## Engine

**Render ▸ Engine** chooses what computes the image.

- **Auto** (the default) is **display-exact**. Every label — escaped or not, which basin — is the one double precision gives, and every continuous value is within 10<sup>−4</sup> relative of the double-precision value, so the image differs from Engine = CPU by at most one colour level almost everywhere. While single precision can resolve the view, a fast GPU float32 pass is shown first and every pixel it cannot be sure of is then recomputed in double precision; past that point Auto uses the fastest double-precision engine on this machine.
- **GPU float32** and **GPU float64** run that engine *raw*, with no recomputation. Forcing float32 when zoomed in further than it can resolve shows its artifacts.
- **CPU** is the **bit-exact reference**: the same numbers on every machine, every time.

Anything the GPU cannot run — a mode or map it does not support, no usable GPU, a driver that fails — renders on the CPU. Readouts under the cursor are always computed in double precision at that point.
