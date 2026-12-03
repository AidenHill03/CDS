# Export

**File ▸ Export** writes out the focused plane — the one you last clicked.

## Export Image

**File ▸ Export ▸ Export Image (PNG)…** ($KEY_app_export_image) opens a preview of the focused plane. Choose a resolution (the image is square) and which overlays to draw — critical points, traced orbits, the seeded orbit and its connecting lines, the parameter marker, the legend — then click **Save** and choose where. The image is rendered again at that resolution from the same map, *a*, view, mode and settings, so the file shows what the preview showed, at full resolution.

![The Export Image dialog](img/export.png)

## Export Facts

**File ▸ Export ▸ Export Facts (JSON)…** saves the facts **Window ▸ Facts** shows — the map and *a*, its degree, critical points, fixed points with their multipliers, attracting cycles and poles — as a JSON file, with the focused plane's mode and view for reference.

## Experiments

**File ▸ Save Experiment…** ($KEY_app_save) saves the whole session — the map, *a*, each plane's view and mode, the layout and the seeded orbit — to a `.cdsx` file; **File ▸ Open Experiment…** ($KEY_app_open) restores it.
