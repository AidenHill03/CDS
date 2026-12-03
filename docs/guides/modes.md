# View modes

Each plane has a mode, chosen in **View ▸ Parameter plane** and **View ▸ Dynamical plane**. The menus group the modes: escape and potential, attractors, and Lyapunov. With a plane active (the one you last clicked, outlined), the keys $KEY_plot_parameter_mode pick a parameter-plane mode and $KEY_plot_dynamical_mode a dynamical-plane mode, in menu order.

![Period on the parameter plane, Basins on the dynamical plane](img/view-modes.png)

The parameter plane follows the *free critical orbits*: the orbits of the critical points of f<sub>a</sub> that are not fixed in advance. That is where it looks because every attracting cycle attracts at least one critical point (Fatou), so the critical orbits find every attracting cycle there is.

## Parameter plane

**Escape.** For a polynomial family, the number of steps before the critical orbit leaves the disc of the escape radius — a disc outside of which every orbit tends to ∞. Black where the orbit stays within the iteration limit. For z² + a the black set is the Mandelbrot set.

**Green's.** The escape-rate potential of the critical value, G<sub>a</sub>(c) = lim log|f<sub>a</sub><sup>n</sup>(c)| / d<sup>n</sup>. For z² + a it is 0 exactly on the Mandelbrot set; its level curves are smooth, unlike escape-time bands.

**Period.** The period of the attracting cycle the critical orbit converges to; a hyperbolic component has one period throughout. Undecided where the orbit has not settled within the iteration limit.

**Cycles.** How many distinct attracting cycles the free critical orbits converge to, ∞ included — at most the number of free critical points.

**Targets.** Which of your targets the seed's orbit reaches; see [Targets](guide:targets).

**Lyapunov**, **L(a)** and **Bifurcation measure.** The Lyapunov exponent of the critical orbits, the Lyapunov exponent of the map, and its Laplacian; see [Lyapunov, L(a) and the bifurcation measure](guide:lyapunov).

When a map has more than one free critical point, **Render ▸ Rendering settings… ▸ Parameter plane** chooses how their orbits combine: the slowest to escape or settle (the default), the fastest, or one numbered critical point ("per-critical"). With per-critical, dashed rays mark where the numbering of the critical points switches over — a labelling convention, not dynamics. A choice other than the default is shown in the corner label.

## Dynamical plane

**Escape.** How many steps each starting point's orbit takes to reach an attractor. For a polynomial that is the escape time to ∞ (past the escape radius); for a rational map it is the step at which the orbit comes within the basin tolerance, in the chordal metric, of an attracting cycle — ∞ included when it is one. Black where it reaches none within the iteration limit: the filled Julia set, for a polynomial.

**Green's.** For a polynomial, the escape-rate potential G(z) = log|z<sub>n</sub>| / d<sup>n</sup>, taken at each point's own escape step n; points that do not escape have G = 0. It satisfies G(f(z)) = d · G(z). For a rational map, the corresponding potential of the attractor each orbit reaches.

**Basins.** The basin of attraction of each attracting cycle, one colour per cycle (∞ included), shaded by how fast the orbit converges. The boundaries between basins lie in the Julia set.

**Targets** and **Lyapunov** — as in the parameter plane, for each starting point's own orbit.

## Layers

**View ▸ Layers** switches the overlays: critical points and their orbits, the seeded orbit, fixed points, attracting cycles, pre-images, the parameter marker and crosshair, and the points found with the [Points](guide:points) menu.
