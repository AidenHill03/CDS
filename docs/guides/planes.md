# Planes and navigation

The window shows two planes side by side. The **parameter plane** has one pixel per value of the parameter *a* and follows the critical orbits of f<sub>a</sub>. The **dynamical plane** has one pixel per starting point *z* for the current *a*. The small label in each plane's corner names the plane and its mode (**View ▸ Plane labels** turns it off).

![The window: the parameter plane, the dynamical plane, and the header bar](img/planes.png)

Everything is computed on the Riemann sphere: ∞ is an ordinary point, and its basin is one Fatou component among the others, not a separate "escaped" outcome. Closeness to a point is measured in the chordal metric.

## Choosing a and seeding orbits

- Click the parameter plane to set *a*; the marker shows where it is, and the dynamical plane renders again for the new *a*. The arrow keys nudge the marker; with the parameter plane focused, $KEY_app_undo and $KEY_app_redo step back and forth through the values of *a*.
- Type a value of *a* into the header bar, or into the *a* field in the equation editor.
- When the marker is outside the view, an arrow on the edge of the plane points to it; click the arrow to re-centre on it.
- Click the dynamical plane to seed an orbit at that point. Space takes one step, Shift+Space runs N steps. See [Points](guide:points) for the orbit bar.

## Moving around

- Drag (or middle-drag) to pan; scroll or pinch to zoom at the cursor; Shift-drag to zoom into a box. Esc cancels a drag in progress.
- $KEY_app_zoom_in and $KEY_app_zoom_out zoom the focused plane at its centre; $KEY_plot_reset_view (or **View ▸ Reset View**, $KEY_app_reset_view) goes back to the active plane's own framing.
- On the parameter plane the arrow keys move *a*; Alt+arrows pan. On the dynamical plane the arrows pan by a tenth of the view.
- The active plane is the one you last clicked; a thin outline marks it. Its keys — digits for its modes, R to reset its view, the arrows — never act while you are typing in a field.
- Zooming has a floor near 10<sup>−14</sup> of the coordinates in view: below it neighbouring pixels round to the same double-precision number, and a warning says so.

## Couple and Single view

**View ▸ Couple view** shows both planes; drag the divider to give one more room. **View ▸ Single view** shows only the plane you last clicked; clicking the parameter plane there switches it to the dynamical plane for the new *a*. **View ▸ Reset Layout** restores the window's default arrangement.

## The command box

$KEY_app_command_box (also **Edit ▸ Command…**) opens a box that runs anything by name: a menu command ("single view", "lyap"), a Library family ("mcmullen"), or a new formula f(z) ("z^2 + c"). Matching is fuzzy — the letters you type must appear in order — so "sv" finds Single view. Up and Down choose, Return runs, Esc closes.

![The command box](img/command-box.png)

## Windows

**Window ▸ Facts** ($KEY_app_facts) lists what is known about this map at this *a*: its critical points, fixed points, attracting cycles and the points found with the Points menu. **Window ▸ Library** ($KEY_app_library) is the [Library](guide:library). **Window ▸ Info** ($KEY_app_info) lists every control and shortcut, and this map's details. Each opens as its own window, which you can move, resize and leave open; it reopens where you left it.

A thin bar under the planes shows rendering progress; hover over it for what is rendering and on which engine.
