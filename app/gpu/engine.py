"""The GPU engine: one dedicated render thread that owns an OpenGL 3.3 core
context (through Qt) and runs fragment-shader jobs in tiles.

THREADING. The OpenGL context is created on, lives on, and is only ever
current on the engine's own QThread. Callers (the render pool's worker
threads, a test, the benchmark) submit a job and wait on its future; the GUI
thread never touches GL. Only the QOffscreenSurface is created on the GUI
thread, because Qt requires that on some platforms, and Qt documents exactly
this split for offscreen rendering threads.

TILES. A job renders its image in tiles: at most TILE_MAX_WIDTH columns,
with a height that adapts after every tile so each takes about
TILE_TARGET_S (100 ms). Each tile ends with glFinish, and the CancelToken is
checked between tiles. This keeps every GPU submission far below the
Windows watchdog (TDR, ~2 s), which resets the driver when a single
submission runs too long. The first tile is small (TILE_FIRST_PIXELS),
because nothing is known yet about the cost of a pixel.

CONTEXT LOSS. If the context is lost or reset mid-job, it is recreated once
and the job is rerun. If that fails too, the engine marks itself unavailable
and raises GpuUnavailable, and the caller renders on the CPU and says so.

SOFTWARE GL. A renderer string matching SOFTWARE_MARKERS (llvmpipe, the
Windows GDI or Basic Render driver, SwiftShader, ...) counts as "no usable
GPU", because it is slower than cdx's own threaded CPU code. Tests can still
use it as a GL implementation by setting CDX_GPU_ALLOW_SOFTWARE=1 (CI runs
the parity tests on Mesa llvmpipe this way); the app never sets it.
"""
from __future__ import annotations

import atexit
import concurrent.futures
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from app.gpu import glsl

SOFTWARE_MARKERS = ("GDI Generic", "Microsoft Basic Render", "llvmpipe", "softpipe",
                    "SwiftShader", "Apple Software Renderer")
ALLOW_SOFTWARE_ENV = "CDX_GPU_ALLOW_SOFTWARE"
# Test-only: pretend no GPU exists at all (the CPU fallback tests).
FORCE_UNAVAILABLE_ENV = "CDX_GPU_FORCE_UNAVAILABLE"

TILE_TARGET_S = 0.1
TILE_MAX_WIDTH = 1024
TILE_MAX_HEIGHT = 1024
TILE_FIRST_PIXELS = 16_384

# GL enums (PySide6 does not export the GL constants)
GL_RENDERER, GL_VERSION, GL_VENDOR = 0x1F01, 0x1F02, 0x1F00
GL_RGBA, GL_FLOAT, GL_RGBA32F = 0x1908, 0x1406, 0x8814
GL_TRIANGLES = 0x0004
GL_NO_ERROR, GL_OUT_OF_MEMORY, GL_CONTEXT_LOST = 0, 0x0505, 0x0507


class GpuUnavailable(RuntimeError):
    """The GPU cannot run this job (no usable context, or it was lost and
    could not be recreated). The message says why, for the status chip."""


class GpuShaderError(RuntimeError):
    """A generated shader failed to compile or link on this driver."""


class _ContextLost(RuntimeError):
    pass


@dataclass(frozen=True)
class GpuInfo:
    available: bool
    renderer: str = ""
    vendor: str = ""
    version: str = ""
    gl_version: tuple[int, int] = (0, 0)
    fp64: bool = False
    software: bool = False
    reason: str = ""      # why not available, for the chip ("no usable GPU: <reason>")

    @property
    def short_renderer(self) -> str:
        """The renderer string without vendor boilerplate, for the chip."""
        name = self.renderer
        for junk in ("(R)", "(TM)", " OpenGL Engine", " Graphics"):
            name = name.replace(junk, "")
        name = " ".join(name.split())
        if name.startswith("Intel "):
            name = "Intel " + name[6:]
        return name or "GPU"


def is_software_renderer(renderer: str) -> bool:
    return any(m.lower() in renderer.lower() for m in SOFTWARE_MARKERS)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip() not in ("", "0", "false", "no")


@dataclass
class Uniforms:
    """A job's uniforms, typed. `real` entries are doubles: a float in a
    float32 program, a three-float split in a float64 one (see glsl.py)."""
    ints: dict[str, int] = field(default_factory=dict)
    ivec2: dict[str, tuple[int, int]] = field(default_factory=dict)
    floats: dict[str, float] = field(default_factory=dict)
    reals: dict[str, float] = field(default_factory=dict)
    complex_arrays: dict[str, np.ndarray] = field(default_factory=dict)   # name -> complex128


@dataclass
class GpuJob:
    source: str
    fp64: bool
    uniforms: Uniforms
    width: int
    height: int
    cancel: object | None = None           # cdx.CancelToken (anything with is_cancelled)
    progress: object | None = None         # callable(done_pixels, total_pixels), any thread
    # uint8 (height, width), row 0 at the bottom: compute only where nonzero
    # (Auto's float64 fix-up; glsl masked_out); elsewhere the output is
    # meaningless. A tile with no masked pixel is not drawn at all (zeros).
    mask: np.ndarray | None = None
    future: concurrent.futures.Future = field(default_factory=concurrent.futures.Future)


@dataclass
class JobStats:
    ms: float = 0.0
    tiles: int = 0
    retried: bool = False


class GpuEngine:
    """Create on the GUI thread (a QGuiApplication must exist). Thread-safe:
    render() may be called from any thread, and blocks only its caller."""

    def __init__(self, allow_software: bool | None = None, start: bool = True) -> None:
        self.allow_software = _env_flag(ALLOW_SOFTWARE_ENV) if allow_software is None else allow_software
        self._queue: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._info = GpuInfo(False, reason="not started")
        self._lock = threading.Lock()
        self._stop = threading.Event()   # shutdown: the GL thread abandons its job at the next tile
        self._thread = None
        self._surface = None
        self.last_stats = JobStats()
        self._simulate_loss = 0          # test hook: lose the context this many times
        if _env_flag(FORCE_UNAVAILABLE_ENV):
            self._info = GpuInfo(False, reason="disabled for testing")
            self._ready.set()
            return
        if start:
            self._start()

    # ---- lifecycle ----------------------------------------------------------------
    def _start(self) -> None:
        from PySide6.QtGui import QGuiApplication, QOffscreenSurface
        if QGuiApplication.instance() is None:
            self._info = GpuInfo(False, reason="no Qt GUI application")
            self._ready.set()
            return
        self._surface = QOffscreenSurface()
        self._surface.setFormat(_requested_format())
        self._surface.create()
        self._thread = _GlThread(self)
        _LIVE_ENGINES.add(self)
        # atexit runs newest first, and PySide registers its own teardown
        # (which destroys every Qt object, the running QThread included)
        # when the QApplication is created -- so re-register now, after it
        atexit.unregister(_shutdown_live_engines)
        atexit.register(_shutdown_live_engines)
        self._thread.start()
        self._ready.wait(30.0)

    def shutdown(self, timeout_ms: int = 30000) -> None:
        """Stops the GL thread and releases the context on its own thread.
        Pending jobs, and the one running (at its next ~100 ms tile), fail
        with GpuUnavailable. Idempotent. Also runs at interpreter exit for
        any engine nobody shut down (_shutdown_live_engines).

        The thread must have FINISHED before its QThread is destroyed: Qt
        aborts the process on "QThread: Destroyed while thread is still
        running", and GL objects left alive get destroyed from the main
        thread at exit (a fatal makeCurrent, or a segfault in
        ~QOffscreenSurface) -- the three "Python quit unexpectedly" crashes.
        So this waits for it, and if it ever does not finish in
        `timeout_ms` (a hung driver), keeps it referenced rather than
        destroying it running."""
        thread = self._thread
        if thread is None:
            return
        self._thread = None
        _LIVE_ENGINES.discard(self)
        self._stop.set()
        while True:   # fail what is queued now; the stop marker goes in after
            try:
                job = self._queue.get_nowait()
            except queue.Empty:
                break
            if job is not None and not job.future.done():
                job.future.set_exception(GpuUnavailable("GPU engine shut down"))
        self._queue.put(None)
        if not thread.wait(timeout_ms):
            _UNFINISHED_THREADS.append(thread)
            print(f"GpuEngine.shutdown: the GL thread did not finish in {timeout_ms} ms",
                  file=sys.stderr, flush=True)
        with self._lock:
            self._info = GpuInfo(False, reason="shut down")

    @property
    def info(self) -> GpuInfo:
        with self._lock:
            return self._info

    @property
    def available(self) -> bool:
        return self.info.available

    # ---- jobs -----------------------------------------------------------------------
    def render(self, job: GpuJob, timeout: float | None = None) -> np.ndarray | None:
        """Runs `job` on the GL thread: an (height, width, 4) float32 array,
        row 0 at the bottom, or None if it was cancelled. Raises
        GpuUnavailable or GpuShaderError."""
        if not self.available or self._thread is None or self._stop.is_set():
            raise GpuUnavailable(self.info.reason or "no usable GPU")
        if job.fp64 and not self.info.fp64:
            raise GpuUnavailable("no GPU float64")
        self._queue.put(job)
        return job.future.result(timeout)

    def simulate_context_loss(self, times: int = 1) -> None:
        """Test hook: the next `times` tiles report a lost context."""
        self._simulate_loss = times

    # ---- GL-thread side ------------------------------------------------------------
    def _set_info(self, info: GpuInfo) -> None:
        with self._lock:
            self._info = info


def _requested_format():
    from PySide6.QtGui import QSurfaceFormat
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setOption(QSurfaceFormat.FormatOption.ResetNotification)
    return fmt


def _make_thread_class():
    from PySide6.QtCore import QThread

    class GlThread(QThread):
        def __init__(self, engine: GpuEngine) -> None:
            super().__init__()
            self.engine = engine
            self.ctx = None
            self.gl = None
            self.fbo = None
            self.vao = None
            self.programs: dict[str, tuple[object, dict[str, int]]] = {}
            self.tile_h_hint: dict[int, float] = {}

        # -- context ---------------------------------------------------------------
        def _create_context(self) -> GpuInfo:
            from PySide6.QtGui import QOpenGLContext, QSurfaceFormat
            from PySide6.QtOpenGL import (QOpenGLVersionFunctionsFactory, QOpenGLVersionProfile,
                                          QOpenGLVertexArrayObject)
            self._destroy_context()
            ctx = QOpenGLContext()
            ctx.setFormat(_requested_format())
            if not ctx.create():
                return GpuInfo(False, reason="no OpenGL 3.3 context")
            if not ctx.makeCurrent(self.engine._surface):
                return GpuInfo(False, reason="cannot make the OpenGL context current")
            fmt = ctx.format()
            ver = (fmt.majorVersion(), fmt.minorVersion())
            f = ctx.functions()
            renderer = f.glGetString(GL_RENDERER) or ""
            vendor = f.glGetString(GL_VENDOR) or ""
            version = f.glGetString(GL_VERSION) or ""
            software = is_software_renderer(renderer)
            base = dict(renderer=renderer, vendor=vendor, version=version, gl_version=ver,
                        software=software)
            if ver < (3, 3) or fmt.profile() != QSurfaceFormat.OpenGLContextProfile.CoreProfile:
                ctx.doneCurrent()
                return GpuInfo(False, reason=f"OpenGL {ver[0]}.{ver[1]} below 3.3 core", **base)
            if software and not self.engine.allow_software:
                ctx.doneCurrent()
                short = next((m for m in SOFTWARE_MARKERS if m.lower() in renderer.lower()), renderer)
                return GpuInfo(False, reason=short, **base)
            prof = QOpenGLVersionProfile()
            prof.setVersion(3, 3)
            prof.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
            gl = QOpenGLVersionFunctionsFactory.get(prof, ctx)
            if gl is None or not gl.initializeOpenGLFunctions():
                ctx.doneCurrent()
                return GpuInfo(False, reason="no OpenGL 3.3 core functions", **base)
            self.ctx, self.gl = ctx, gl
            self.vao = QOpenGLVertexArrayObject()
            self.vao.create()
            self.vao.bind()
            self._ensure_fbo()
            fp64 = (ver >= (4, 0) or ctx.hasExtension(b"GL_ARB_gpu_shader_fp64"))
            if fp64:   # believe a compile, not an extension string
                try:
                    self._program(glsl.escape_julia_source(True, 3))
                except GpuShaderError:
                    fp64 = False
            return GpuInfo(True, fp64=fp64, **base)

        def _ensure_fbo(self) -> None:
            from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
            if self.fbo is not None:
                return
            ff = QOpenGLFramebufferObjectFormat()
            ff.setInternalTextureFormat(GL_RGBA32F)
            self.fbo = QOpenGLFramebufferObject(TILE_MAX_WIDTH, TILE_MAX_HEIGHT, ff)
            if not self.fbo.isValid():
                raise GpuUnavailable("no float framebuffer")
            self.fbo.bind()

        def _destroy_context(self) -> None:
            if self.ctx is None:
                return
            try:
                self.ctx.makeCurrent(self.engine._surface)
                for prog, _ in self.programs.values():
                    prog.removeAllShaders()
                self.programs.clear()
                if self.fbo is not None:
                    self.fbo.release()
                if self.vao is not None:
                    self.vao.destroy()
                self.ctx.doneCurrent()
            except Exception:
                pass
            self.fbo = None
            self.vao = None
            self.gl = None
            self.ctx = None

        def _program(self, source: str):
            from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
            hit = self.programs.get(source)
            if hit is not None:
                return hit
            prog = QOpenGLShaderProgram()
            ok = (prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, glsl.VERTEX_SOURCE)
                  and prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, source)
                  and prog.link())
            if not ok:
                raise GpuShaderError(prog.log().strip() or "shader failed to compile")
            entry = (prog, {})
            self.programs[source] = entry
            return entry

        # -- uniforms ----------------------------------------------------------------
        def _loc(self, prog, cache: dict[str, int], name: str) -> int:
            loc = cache.get(name)
            if loc is None:
                loc = prog.uniformLocation(name)
                cache[name] = loc
            return loc

        def _apply_uniforms(self, prog, cache, u: Uniforms, fp64: bool) -> None:
            gl = self.gl
            for name, v in u.ints.items():
                loc = self._loc(prog, cache, name)
                if loc >= 0:
                    gl.glUniform1i(loc, int(v))
            for name, (x, y) in u.ivec2.items():
                loc = self._loc(prog, cache, name)
                if loc >= 0:
                    gl.glUniform2i(loc, int(x), int(y))
            for name, v in u.floats.items():
                loc = self._loc(prog, cache, name)
                if loc >= 0:
                    gl.glUniform1f(loc, float(v))
            for name, v in u.reals.items():
                loc = self._loc(prog, cache, name)
                if loc < 0:
                    continue
                if fp64:
                    h, m, l_ = glsl.split3(np.array([v]))
                    gl.glUniform3f(loc, float(h[0]), float(m[0]), float(l_[0]))
                else:
                    gl.glUniform1f(loc, float(v))
            for name, arr in u.complex_arrays.items():
                arr = np.asarray(arr, dtype=np.complex128)
                if arr.size == 0:
                    continue
                flat = np.empty(2 * arr.size, dtype=np.float64)
                flat[0::2] = arr.real
                flat[1::2] = arr.imag
                parts = glsl.split3(flat) if fp64 else (flat.astype(np.float32),)
                for suffix, part in zip("HML", parts):
                    loc = self._loc(prog, cache, f"{name}{suffix}[0]")
                    if loc < 0:
                        loc = self._loc(prog, cache, f"{name}{suffix}")
                    if loc >= 0:
                        gl.glUniform2fv(loc, arr.size, np.ascontiguousarray(part, dtype=np.float32))

        # -- one job -----------------------------------------------------------------
        def _run_job(self, job: GpuJob) -> np.ndarray | None:
            prog, cache = self._program(job.source)
            if not prog.bind():
                raise GpuShaderError("cannot bind program")
            self._apply_uniforms(prog, cache, job.uniforms, job.fp64)
            loc_tile = self._loc(prog, cache, "uTileOrigin")
            W, H = job.width, job.height
            texture = self._bind_mask(prog, cache, job)
            try:
                return self._draw_tiles(job, loc_tile, W, H)
            finally:
                if texture is not None:
                    texture.release()
                    texture.destroy()

        def _bind_mask(self, prog, cache, job: GpuJob):
            """Uploads job.mask as an R8 texture on unit 0 (None: no mask)."""
            from PySide6.QtOpenGL import QOpenGLPixelTransferOptions, QOpenGLTexture
            loc_use = self._loc(prog, cache, "uUseMask")
            if job.mask is None:
                if loc_use >= 0:
                    self.gl.glUniform1i(loc_use, 0)
                return None
            data = np.ascontiguousarray(np.where(job.mask != 0, 255, 0).astype(np.uint8))
            tex = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
            tex.setFormat(QOpenGLTexture.TextureFormat.R8_UNorm)
            tex.setSize(job.width, job.height)
            tex.setMipLevels(1)
            tex.allocateStorage(QOpenGLTexture.PixelFormat.Red, QOpenGLTexture.PixelType.UInt8)
            opts = QOpenGLPixelTransferOptions()
            opts.setAlignment(1)
            tex.setData(QOpenGLTexture.PixelFormat.Red, QOpenGLTexture.PixelType.UInt8,
                        data.tobytes(), opts)
            tex.setMinMagFilters(QOpenGLTexture.Filter.Nearest, QOpenGLTexture.Filter.Nearest)
            tex.bind(0)
            loc_s = self._loc(prog, cache, "uMask")
            if loc_s >= 0:
                self.gl.glUniform1i(loc_s, 0)
            if loc_use >= 0:
                self.gl.glUniform1i(loc_use, 1)
            return tex

        def _draw_tiles(self, job: GpuJob, loc_tile: int, W: int, H: int) -> np.ndarray | None:
            gl = self.gl
            out = np.empty((H, W, 4), dtype=np.float32)
            total = W * H
            done = 0
            tiles = 0
            for tx in range(0, W, TILE_MAX_WIDTH):
                tw = min(TILE_MAX_WIDTH, W - tx)
                # Adaptive tile height: rows per ~100 ms, remembered per width
                # across jobs (the next frame of the same view costs the same).
                th_f = self.tile_h_hint.get(tw, max(1.0, TILE_FIRST_PIXELS / tw))
                ty = 0
                while ty < H:
                    if self.engine._stop.is_set():
                        raise GpuUnavailable("GPU engine shut down")
                    if job.cancel is not None and job.cancel.is_cancelled:
                        return None
                    th = int(max(1, min(TILE_MAX_HEIGHT, th_f, H - ty)))
                    if job.mask is not None and not job.mask[ty:ty + th, tx:tx + tw].any():
                        out[ty:ty + th, tx:tx + tw] = 0.0   # nothing to compute here
                        ty += th
                        done += th * tw
                        continue
                    t0 = time.perf_counter()
                    if loc_tile >= 0:
                        gl.glUniform2i(loc_tile, tx, ty)
                    gl.glViewport(0, 0, tw, th)
                    gl.glDrawArrays(GL_TRIANGLES, 0, 3)
                    gl.glFinish()
                    err = gl.glGetError()
                    if self.engine._simulate_loss > 0:
                        self.engine._simulate_loss -= 1
                        err = GL_CONTEXT_LOST
                    if err == GL_CONTEXT_LOST or not self.ctx.isValid():
                        raise _ContextLost()
                    if err == GL_OUT_OF_MEMORY:
                        raise GpuUnavailable("GPU out of memory")
                    buf = np.empty((th, tw, 4), dtype=np.float32)
                    gl.glReadPixels(0, 0, tw, th, GL_RGBA, GL_FLOAT, buf)
                    out[ty:ty + th, tx:tx + tw] = buf
                    dt = max(time.perf_counter() - t0, 1e-4)
                    th_f = max(1.0, min(TILE_MAX_HEIGHT, th * min(4.0, max(0.25, TILE_TARGET_S / dt))))
                    ty += th
                    done += th * tw
                    tiles += 1
                    if job.progress is not None:
                        try:
                            job.progress(done, total)
                        except Exception:
                            pass
                self.tile_h_hint[tw] = th_f
            self.engine.last_stats = JobStats(tiles=tiles)
            return out

        def _execute(self, job: GpuJob) -> None:
            if job.future.done():
                return
            if job.cancel is not None and job.cancel.is_cancelled:
                job.future.set_result(None)
                return
            t0 = time.perf_counter()
            retried = False
            for attempt in (0, 1):
                try:
                    if self.ctx is None or not self.ctx.makeCurrent(self.engine._surface):
                        raise _ContextLost()
                    result = self._run_job(job)
                    stats = self.engine.last_stats
                    stats.ms = (time.perf_counter() - t0) * 1000.0
                    stats.retried = retried
                    job.future.set_result(result)
                    return
                except _ContextLost:
                    if attempt == 0:
                        retried = True
                        info = self._create_context()
                        self.engine._set_info(info)
                        if info.available:
                            continue
                    self._destroy_context()
                    self.engine._set_info(GpuInfo(False, reason="GPU context lost",
                                                  renderer=self.engine.info.renderer))
                    job.future.set_exception(GpuUnavailable("GPU context lost"))
                    return
                except Exception as exc:   # shader errors, OOM: the caller falls back
                    job.future.set_exception(exc)
                    return

        def run(self) -> None:
            try:
                info = self._create_context()
            except Exception as exc:
                info = GpuInfo(False, reason=f"OpenGL error: {exc}")
            self.engine._set_info(info)
            self.engine._ready.set()
            while True:
                job = self.engine._queue.get()
                if job is None:
                    break
                if self.engine._stop.is_set():
                    job.future.set_exception(GpuUnavailable("GPU engine shut down"))
                    continue
                if not self.engine.available and self.ctx is None:
                    job.future.set_exception(GpuUnavailable(self.engine.info.reason))
                    continue
                self._execute(job)
            self._destroy_context()

    return GlThread


_GlThreadClass = None
# Strong references: an engine and its GL thread only reference each other,
# so a weak set would let the garbage collector destroy the running thread.
_LIVE_ENGINES: "set[GpuEngine]" = set()
_UNFINISHED_THREADS: list = []   # GL threads that outlived shutdown's wait: never destroyed running


def _shutdown_live_engines() -> None:
    """At interpreter exit (registered by GpuEngine._start): an engine
    nobody shut down (a script, a test that raised) is shut down here,
    while Python and Qt are still intact. PySide's own teardown runs after
    this and would otherwise destroy a running QThread and the GL thread's
    objects from the main thread."""
    for engine in list(_LIVE_ENGINES):
        try:
            engine.shutdown()
        except Exception:
            pass


def _GlThread(engine: GpuEngine):
    global _GlThreadClass
    if _GlThreadClass is None:
        _GlThreadClass = _make_thread_class()
    return _GlThreadClass(engine)
