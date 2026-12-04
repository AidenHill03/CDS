# Project Phoenix

A rational-map dynamics sandbox, on the Riemann sphere throughout. Explore
Julia sets, parameter planes, basins of attraction, and Green's-function
potentials for a built-in family (Mandelbrot, multibrot, McMullen, Newton)
or any rational map you type, such as `cz^3 + 1` or `(z^2 - a)/(z^2 + 1)`.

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

### First launch

The builds are not signed with an Apple Developer ID or a Windows
code-signing certificate (the macOS app is ad-hoc signed), so the first
launch needs one extra step. It is expected, not a broken download.

**macOS.** Unzip, move `Project Phoenix.app` to Applications, and
double-click it. macOS refuses the first time (*"Apple could not
verify…"*): click **Done**, open **System Settings ▸ Privacy & Security**,
scroll to the message about Project Phoenix, click **Open Anyway** and
confirm. From then on it opens normally.

If macOS says the app *"is damaged and can't be opened"*, remove the
quarantine flag the download added, then open it again:

```bash
xattr -dr com.apple.quarantine "/Applications/Project Phoenix.app"
```

**Windows.** Unzip and run `Project Phoenix.exe`. If SmartScreen shows
*"Windows protected your PC"*, click **More info**, then **Run anyway**.

**Windows and Linux** builds are onedir: keep the whole extracted folder
together (the executable needs the files next to it). On Linux, run
`Project Phoenix` from that folder.

## The window

The two planes fill the window: the parameter plane on the left, the
dynamical plane on the right. The header bar above them shows the map,
its formula f(z) (click it to edit) and the value of `a`; a thin bar
under them shows rendering progress (hover for the status). Everything
else is in the menus: View for each plane's mode and the overlay layers,
Points for the finders and the orbit, Render for rendering, colouring and
the engine, and Window for Facts, Library and Info, each its own window.
⌘K / Ctrl+K opens a command box that runs any menu command, loads a
Library family or applies a formula, by fuzzy name.

Help ▸ Welcome and Help ▸ Guides explain each feature, and Help ▸ Send
Feedback… reports a bug or an idea; the guides'
text is in [`docs/guides/`](docs/guides/).

## Controls

Drag to pan, Shift-drag to zoom into a box, scroll or pinch to zoom at the
cursor, and click to seed an orbit (dynamical plane) or set `a` (parameter
plane). Esc cancels a drag. With a plane active (the one you last clicked),
the digit keys pick its mode (1–8 on the parameter plane, 1–5 on the
dynamical plane, in View-menu order), R resets its view, arrow keys pan (or
nudge `a` on the parameter plane), `+`/`-` zoom, and Space steps the orbit;
click the orbit bar at the bottom of the dynamical plane to step, run or
re-seed it.

**Window ▸ Info** (F1) lists every control and keyboard shortcut, labelled
for your platform. It is generated from `app/controls.py`, so it always
matches what the app does.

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
1100×720 and saves PNGs of the window and its pop-out windows (to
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
