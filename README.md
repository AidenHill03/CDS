# Project Phoenix

A rational-map dynamics sandbox, on the Riemann sphere throughout. Explore
Julia sets, parameter planes, basins of attraction, and Green's-function
potentials for a built-in family (Mandelbrot, multibrot, McMullen, Newton)
or a custom rational map you build term-by-term.

Built to eventually support the simultaneous-approximation construction
(Fisher–Hill–Lazebnik–Thompson) this sandbox exists for in the first
place; see `ARCHITECTURE.md` for the layering and `CLAUDE.md` for the
non-obvious decisions behind the numerics.

## Download

Grab the build for your platform from the
[latest release](https://github.com/AidenHill03/CDS/releases/latest).
Each release ships four separately-built artifacts, each built and
launch-tested on its own platform in CI, not cross-compiled:

| Zip | For |
|---|---|
| `ProjectPhoenix-macOS.zip` | Macs with Apple Silicon (M1 and later) |
| `ProjectPhoenix-macOS-Intel.zip` | Intel Macs |
| `ProjectPhoenix-Windows.zip` | Windows (64-bit) |
| `ProjectPhoenix-Linux.zip` | Linux (x86-64) |

Not sure which Mac you have? Apple menu ▸ About This Mac: "Chip: Apple M…"
is Apple Silicon, "Processor: … Intel …" is Intel.

### macOS: unsigned build, right-click → Open

These builds are **not signed** with an Apple Developer ID. On first
launch, Gatekeeper will refuse to open `Project Phoenix.app` with a
message like *"Apple could not verify..."* or *"is damaged and can't be
opened."* This is expected for an unsigned app, not a broken download.

To open it anyway:

1. Unzip `ProjectPhoenix-macOS.zip`.
2. **Right-click** `Project Phoenix.app` → **Open**.
3. Click **Open** again in the dialog that appears.

You only need to do this once — after the first right-click → Open, the
app launches normally (double-click) from then on.

### Windows / Linux

Unzip the archive and run `Project Phoenix.exe` (Windows) or
`Project Phoenix` (Linux) directly — both are onedir builds, so keep the
whole extracted folder together (the executable needs the files sitting
next to it).

## The window

The two planes sit side by side: the parameter plane (amber) on the left and
the dynamical plane (teal) on the right, each with its mode buttons above it
and overlay chips below it. The top bar holds the current map, Coupled |
Single, the render status, Reset view and Export. The sidebar on the right
has Info, Library and Facts; the Equations & Settings dock along the bottom
has Equation, Rendering, Coloring and Orbit. Both docks collapse to their
tabs and can be reopened from the View menu (View ▸ Reset Layout puts
everything back).

## Controls

Drag to pan, Shift-drag to zoom into a box, scroll or pinch to zoom at the
cursor, and click to seed an orbit (dynamical plane) or set `a` (parameter
plane). Esc cancels a drag. With a plot focused, arrow keys pan (or nudge
`a` on the parameter plane), `+`/`-` zoom, and Space steps the orbit.

The **Info** tab (Help ▸ Controls & Shortcuts, F1) lists every control and
keyboard shortcut, labelled for your platform. It is generated from
`app/controls.py`, so it always matches what the app does.

## Building from source

Requires a C++17 compiler, CMake ≥ 3.15, and Python 3.12 with
`pybind11`/`PySide6`/`numpy` installed (see `requirements.txt`).

```bash
cd cdx && cmake -B build -DCDX_BUILD_PYTHON=ON && cmake --build build
./build/cdx_test                     # C++ tests
PYTHONPATH=build python python/demo.py
```

Interactive sandbox (from the repository root):

```bash
PYTHONPATH=cdx/build python -m app.sandbox
```

Packaging your own `.app`/`.exe`/binary (must be built ON the target
platform — PyInstaller cannot cross-compile):

```bash
pip install pyinstaller
PYTHONPATH=cdx/build pyinstaller complexdynamics.spec
```

## Development

`tools/snapshot_ui.py` renders the window offscreen at 1389×868 and
1100×720 and saves PNGs of every workspace, sidebar tab and dock tab (to
`phoenix-ui-redesign/snapshots/` by default) for visual review:

```bash
PYTHONPATH=cdx/build python tools/snapshot_ui.py
```

`.github/workflows/build.yml` builds the C++ core, the pybind11
extension, runs both test suites, and packages the app on
macOS/Windows/Linux runners on every push and pull request. Every
packaged artifact must pass a launch self-test (a real window actually
comes up under that platform's real display plugin) before it's uploaded
— a bundle that builds but doesn't open is a failed CI run, not a warning.

Tagging a commit `vX.Y.Z` publishes that run's four artifacts as a
GitHub Release.
