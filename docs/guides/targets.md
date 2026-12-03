# Targets

The **Targets** mode colours each pixel by *which* of an ordered list of targets its orbit reaches. In the dynamical plane the orbit starts at the pixel z; in the parameter plane it starts at a seed: an expression in *a*, or a free critical point or critical value.

![Newton's method for z³ − 1, one colour per root](img/targets.png)

## The targets table

Switch a plane to Targets and open **Render ▸ Coloring…**: the table of targets takes the place of the ordinary colouring settings while the focused plane is in Targets mode.

![The targets table](img/targets-editor.png)

- Each row is a target (a number, an expression in *a*, or ∞) with its colour and label. The **first** matching row wins; reorder rows with the arrows.
- **converges to** — the orbit settles onto an attracting cycle with a point within the tolerance of the target (∞: the orbit tends to ∞). A target that is not attracting at this *a* cannot match this way.
- **lands on** — some iterate z<sub>n</sub> comes within the tolerance of the target, attracting or not. The exact pre-images of a point form a countable set, so in floating point this shows only a thin halo around them; it is meant for use with the Misiurewicz finder.
- **Tolerance** is a chordal distance ($TARGETS_TOLERANCE by default).
- **Other attractor** colours orbits that settle somewhere not in the table; **Undecided** colours orbits that have not settled within the iteration limit. Keeping the two apart is what makes "neither" honest.

Colours, labels and shading only repaint the image; changing a target, a rule, the seed or the tolerance renders again.

## Presets

**Presets ▾** fills the table: **Legacy** (0 → 1 white, ∞ blue, everything else black), **Attractors at this a** (one row per attracting cycle at the current *a*; a row whose point moves with *a* is flagged — type it as an expression in *a* instead), and the family's own preset where it has one.
