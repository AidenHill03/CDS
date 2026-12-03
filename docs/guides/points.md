# Points

The **Points** menu finds special parameters on the parameter plane and marks points on the dynamical plane. Each finder opens a small dialog that starts from the current *a* (or z₀); change it if you like, then click **Find**. Finders run in the background and report in a message when they are done.

![Centres, bond points and a Misiurewicz point; an orbit on the dynamical plane](img/points.png)

## Finding parameters

- **Find centre…** — Newton's method in *a*, from the start point, to the centre of a hyperbolic component of period n: a parameter where the critical point is periodic of period n. n defaults to the period detected at the start point.
- **Find bifurcation…** — the point on the component's boundary where its attracting cycle has multiplier e<sup>2πi p/q</sup>: the p/q bond point, or the root for p/q = 0/1. The component is the one the start point is in, or the last centre found.
- **Mark all bond points (q ≤ $MARK_ALL_MAX_Q)** and **Trace component boundary** — the same for every p/q at once, or the whole boundary curve |λ| = 1.
- **Find Misiurewicz…** — a parameter where the critical point is strictly pre-periodic: f<sup>k+p</sup>(c) = f<sup>k</sup>(c) with k ≥ 1, while c itself is not periodic. The pre-period k is counted from the critical point itself.

Each point found is listed in **Window ▸ Facts** under "Found in the parameter plane", with how certain it is, and drawn with a label on the plane. Click the label or the row to move *a* there. A point within chordal distance $DUPLICATE_CHORDAL of one already found is not added again. **Show found points** shows or hides them all; **Clear found** forgets this family's points.

## Pre-images

**Pre-images…** marks every z with f<sup>n</sup>(z) equal to the source point (z₀ by default), for n = 1 … depth, up to depth $PREIMAGE_DEPTH_MAX and at most $PREIMAGE_MAX_POINTS points: rings at depth 1, fading dots deeper. Right-click a marked critical, fixed or cycle point on the dynamical plane for its own pre-images. **Clear pre-images** removes them.

## Orbits

Click the dynamical plane to start an orbit there. A bar at the bottom of the plane reads out z₀, the step n and where the orbit is going. Click the bar to open it: it gains a z₀ field (type a point and press Return to re-seed), **Step**, a number N with **Run N**, and **Clear**. Esc, or a click on the plane, folds it again. Space takes one step and Shift+Space runs N steps.

**Points ▸ Orbit…** opens the full controls in their own window, with a readout of n, z<sub>n</sub> and the orbit's fate: an attracting fixed point or cycle (with its multiplier), and its Lyapunov exponent.
