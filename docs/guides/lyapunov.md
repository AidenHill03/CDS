# Lyapunov, L(a) and the bifurcation measure

## The Lyapunov exponent χ of an orbit

The **Lyapunov** mode (both planes) colours each pixel by the Lyapunov exponent χ of an orbit: of the pixel's own orbit in the dynamical plane, and of the free critical orbits in the parameter plane.

- Where the orbit settles on an attracting cycle of period p with multiplier λ, χ is exactly (1/p) log|λ| ("exact (cycle)").
- Otherwise χ is the average of log f<sup>#</sup>(z<sub>k</sub>) over the steps k = B … N − 1, after a burn-in of B steps (B = $LYAPUNOV_BURN_IN, N = $LYAPUNOV_N by default).

f<sup>#</sup> is the spherical derivative (the default metric), finite at poles and at ∞. Under it an orbit tending to a superattracting point — ∞ for a polynomial — has χ = −∞: that is correct, not a failure. With the Euclidean metric χ averages log|f′| instead, and an orbit that reaches ∞ or a pole stops there. In the parameter plane χ is the largest over the free critical orbits by default (or the smallest, or one numbered critical point). These are in **Render ▸ Rendering settings… ▸ Lyapunov**; the colour map and its range ±$LYAPUNOV_CLAMP are in **Render ▸ Coloring…** and only repaint.

![Lyapunov on both planes](img/lyapunov.png)

## L(a): the Lyapunov exponent of the map

L(a) is the Lyapunov exponent of f<sub>a</sub> with respect to its measure of maximal entropy μ, L = ∫ log f<sup>#</sup> dμ. It is computed exactly, never sampled:

- for a polynomial of degree d, L(a) = log d + Σ G(c<sub>j</sub>), the sum of the Green's function over the critical points ("exact");
- for any other rational map, by DeMarco's formula L(a) + log d = Σ G<sub>F</sub>(ĉ<sub>j</sub>) − (2/d) log|Res F|, over the critical points of a homogeneous lift F, ∞ included ("exact (DeMarco)"). Common factors of the numerator and denominator are cancelled first.

The corner label and **Window ▸ Facts** say which formula was used.

## The bifurcation measure

The bifurcation measure is μ<sub>bif</sub> = (1/2π) ΔL, the Laplacian of L(a) in *a*. It lives on the parameters where the map's dynamics change — for z² + a, the boundary of the Mandelbrot set. The mode computes it with a five-point Laplacian of L on the pixel grid, shows its density on a log scale spanning $BIFURCATION_DECADES decades below the maximum, and a chip gives its mass in the view.

![L(a) and the bifurcation measure](img/l-and-bifurcation.png)

Because a Laplacian amplifies small errors, L is computed in double precision everywhere in this mode. The values under the cursor (χ, L) are always computed in double precision at that point, not read from the image.
