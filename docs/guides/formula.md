# Formula editor and forms

The header bar shows the map's name, its formula f(z) typeset, and the value of the parameter *a*. Click f(z), or choose **Map ▸ Edit equation…** ($KEY_app_edit_equation), to open the editor.

![The equation editor](img/equation-editor.png)

## Editing f(z)

Type a formula and press Return. If it does not parse, the error appears under the field and the map is left as it was. **Undo** and **Redo** in the Edit menu step through your edits. The editor also has a field for the value of *a*, the same value as in the header bar.

## Writing formulas

Operators are + − * / and ^ (an integer power), with parentheses. A product can be written without the *: `2z^3`, `cz`, `3a z^2`, `2(z+1)`, `(z+1)(z-1)`, `a(z+1)`. Writing factors side by side means exactly the same as *, so powers bind tighter: `2z^3` is 2·z³, and (2z)³ needs its brackets.

A run of letters is split into names, longest first: a Greek name such as `lambda` or `alpha`, or a parameter the map already has, stays whole; otherwise each letter is its own name, so `abz` is a·b·z. A name followed by ( is a function only when it is one; otherwise it multiplies. If a run can be read two ways (a parameter `ab`, and also `a` and `b`), the editor refuses it and names both readings: write the * you mean. When a formula uses implicit multiplication, its reading is shown in grey beside the field ("= c·z³ + 1").

Any name other than *z* (and *i*) is a parameter. The table on the right lists them: the **On plane** radio chooses the one the parameter plane sweeps (its value is *a*, in the header bar), and the others get a fixed value of their own.

## Common factors

When the numerator P and denominator Q share a factor, it is cancelled before the map is analysed: the dynamics of P/Q are those of the reduced map, of lower degree. The formula as typed is never changed; a note under it says what was cancelled and gives the reduced map and its degree. When the common factor moves with *a*, the note says so and gives it at the current *a*.

## Three forms

The picker next to the formula (also **Map ▸ Forms**) shows the same map three ways:

- **Expression** — what you typed.
- **Factored** — k · ∏ (z − ζ<sub>i</sub>)<sup>m<sub>i</sub></sup> / ∏ (z − π<sub>j</sub>)<sup>n<sub>j</sub></sup>, over the zeros ζ<sub>i</sub> and poles π<sub>j</sub>.
- **Partial fractions** — P(z) + Σ<sub>j</sub> Σ<sub>s</sub> r<sub>j,s</sub> / (z − π<sub>j</sub>)<sup>s</sup>.

A family's zeros, poles and residues move with *a*, so a computed form is worked out at one value of *a* and says so ("at a = …"); it follows *a* as you move it.

## Building a map

**Build ▾** in the editor (also **Map ▸ Build**) makes a map:

- **from a classical polynomial** — Hermite, Legendre, Laguerre, Chebyshev and others — turned into a root-finding map (Newton, relaxed Newton, Halley, …) or a family such as p(z) + a;
- **from zeros & poles** — a table of locations and multiplicities;
- **from poles & residues** — a polynomial part plus the principal part at each pole.

A map built from a table keeps that table: shown in the form it was built in, it is displayed exactly as you entered it, including entries written in terms of *a*. To keep a map, save it to the [Library](guide:library).
