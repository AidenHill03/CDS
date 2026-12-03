"""GPU-vs-CPU parity measures (prompt C, "Correctness"), shared by the tests
and bench/gpu_bench.py.

  * labels (the escaped mask, a label image, period, ...): the fraction of
    pixels that agree, and whether every disagreement lies within
    BOUNDARY_PX pixels of a label boundary in the CPU image;
  * smooth values: relative error |gpu - cpu| / max(|cpu|, 1) on pixels both
    engines labelled the same (escaped in both, for escape time).

float32 iterates diverge from float64 along chaotic orbits -- near the
Julia set or the boundary of the Mandelbrot set, where an orbit lingers
many iterations before it leaves -- so the smooth criterion is reported
both over every co-labelled pixel and over those farther than BOUNDARY_PX
from a label boundary.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BOUNDARY_PX = 2
LABEL_AGREE = 0.995
SMOOTH_REL = 1e-3


def near_boundary(labels: np.ndarray, radius: int = BOUNDARY_PX) -> np.ndarray:
    """True where some pixel within `radius` (Chebyshev) has another label."""
    lab = np.asarray(labels)
    h, w = lab.shape
    pad = np.pad(lab, radius, mode="edge")
    out = np.zeros((h, w), dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            shifted = pad[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            out |= shifted != lab
    return out


@dataclass
class Parity:
    label_agree: float
    disagreements: int
    disagreements_off_boundary: int
    smooth_ok_all: float          # fraction of co-labelled pixels with rel err < SMOOTH_REL
    smooth_ok_interior: float     # same, excluding pixels near a label boundary
    smooth_max_rel_interior: float
    compared: int

    @property
    def labels_pass(self) -> bool:
        return self.label_agree >= LABEL_AGREE and self.disagreements_off_boundary == 0

    def row(self) -> str:
        return (f"labels {100 * self.label_agree:.3f} % ({self.disagreements} differ, "
                f"{self.disagreements_off_boundary} off-boundary) · smooth < 1e-3: "
                f"{100 * self.smooth_ok_all:.3f} % all, {100 * self.smooth_ok_interior:.3f} % "
                f"off-boundary (max {self.smooth_max_rel_interior:.1e})")


def compare(cpu_labels: np.ndarray, gpu_labels: np.ndarray, cpu_value: np.ndarray | None = None,
            gpu_value: np.ndarray | None = None, smooth_where: np.ndarray | None = None) -> Parity:
    cpu_labels = np.asarray(cpu_labels)
    gpu_labels = np.asarray(gpu_labels)
    differ = cpu_labels != gpu_labels
    near = near_boundary(cpu_labels)
    smooth_all = smooth_int = 1.0
    max_int = 0.0
    compared = 0
    if cpu_value is not None and gpu_value is not None:
        same = ~differ if smooth_where is None else (~differ & smooth_where)
        rel = np.abs(gpu_value - cpu_value) / np.maximum(np.abs(cpu_value), 1.0)
        if same.any():
            smooth_all = float(np.mean(rel[same] < SMOOTH_REL))
            compared = int(same.sum())
        interior = same & ~near
        if interior.any():
            smooth_int = float(np.mean(rel[interior] < SMOOTH_REL))
            max_int = float(rel[interior].max())
    return Parity(label_agree=float(np.mean(~differ)), disagreements=int(differ.sum()),
                  disagreements_off_boundary=int((differ & ~near).sum()),
                  smooth_ok_all=smooth_all, smooth_ok_interior=smooth_int,
                  smooth_max_rel_interior=max_int, compared=compared)
