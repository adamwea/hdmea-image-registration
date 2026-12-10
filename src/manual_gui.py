"""Tiny ipywidgets GUI for nudging one channel onto another by eye (shift + rotation).

Used from notebooks/manual_alignment.ipynb:  from manual_gui import gui; gui()

The tweak is stored per channel in outputs/manual_adjust.json as
  {"dx_um", "dy_um", "rot_deg", "pivot_um": [x, y]}
meaning the channel is drawn shifted by (dx, dy) and rotated by rot_deg about the pivot (chip µm).
`python src/align.py resample figures` applies it to the full chip-frame stack.
"""
from __future__ import annotations

import json

import ipywidgets as W
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

import align
import tilemodel

PRESETS = {
    "array centre": (1916, 1041),
    "corner top-left": (40, 40),
    "corner top-right": (3790, 40),
    "corner bottom-left": (40, 2040),
    "corner bottom-right": (3790, 2040),
}


def _rot(th_deg, v):
    th = np.radians(th_deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _norm(im):
    nz = im[im > 0]
    if nz.size < 10:
        return np.zeros_like(im)
    lo, hi = np.percentile(nz, [1, 99.7])
    return np.clip((im - lo) / (hi - lo + 1e-9), 0, 1)


def gui():
    tm = align.load_model()
    path = align.ADJUST_JSON
    state = json.load(open(path)) if path.exists() else {"orientation": tm.orientation, "channels": {}}
    xmax, ymax = (tm.n_j - 1) * tilemodel.PITCH_UM, (tm.n_i - 1) * tilemodel.PITCH_UM

    sl = dict(continuous_update=False, layout=W.Layout(width="420px"), style={"description_width": "110px"})
    moving = W.Dropdown(options=["cy5", "dapi", "bf"], value="cy5", description="move channel", **sl)
    ref = W.Dropdown(options=["dapi", "bf", "cy5"], value="dapi", description="against", **sl)
    preset = W.Dropdown(options=["(pan with sliders)"] + list(PRESETS), description="jump to", **sl)
    cx = W.FloatSlider(1916, min=0, max=xmax, step=1, description="view x (µm)", **sl)
    cy = W.FloatSlider(1041, min=0, max=ymax, step=1, description="view y (µm)", **sl)
    size = W.FloatSlider(120, min=20, max=800, step=5, description="view size (µm)", **sl)
    dx = W.FloatSlider(0, min=-30, max=30, step=0.05, readout_format=".2f", description="shift x (µm)", **sl)
    dy = W.FloatSlider(0, min=-30, max=30, step=0.05, readout_format=".2f", description="shift y (µm)", **sl)
    rot = W.FloatSlider(0, min=-3, max=3, step=0.01, readout_format=".2f", description="rotate (°)", **sl)
    grid = W.Checkbox(True, description="electrode centres")
    only = W.ToggleButtons(options=["overlay", "moving only", "reference only"], value="overlay")
    orient = W.Dropdown(options=list(tilemodel.ORIENTATIONS), value=state.get("orientation", tm.orientation),
                        description="chip orientation", **sl)
    b_pin, b_reset, b_save = W.Button(description="pin pivot at view centre"), W.Button(description="reset channel"), \
        W.Button(description="save", button_style="success")
    status = W.HTML()
    out = W.Output()
    pivot = {"p": np.array([1916.0, 1041.0])}
    busy = {"on": False}  # suppress redraws while sliders are set programmatically

    def set_sliders(vx, vy, vr):
        busy["on"] = True
        dx.value, dy.value, rot.value = vx, vy, vr
        busy["on"] = False

    def load_channel(*_):
        a = state["channels"].get(moving.value, {})
        pivot["p"] = np.array(a.get("pivot_um", [cx.value, cy.value]), float)
        set_sliders(a.get("dx_um", 0.0), a.get("dy_um", 0.0), a.get("rot_deg", 0.0))

    def current():
        return {"dx_um": dx.value, "dy_um": dy.value, "rot_deg": rot.value, "pivot_um": pivot["p"].tolist()}

    def draw(*_):
        if busy["on"]:
            return
        h = size.value / 2
        step = size.value / 600
        X, Y = np.meshgrid(np.arange(cx.value - h, cx.value + h, step), np.arange(cy.value - h, cy.value + h, step))
        R = tm.render(ref.value, X, Y, adjust=state["channels"].get(ref.value, {}), orientation=orient.value)
        M = tm.render(moving.value, X, Y, adjust=current(), orientation=orient.value)
        r, m = _norm(R), _norm(M)
        if only.value == "moving only":
            rgb = np.dstack([m, m, m])
        elif only.value == "reference only":
            rgb = np.dstack([r, r, r])
        else:  # reference magenta, moving green; aligned structure turns white
            rgb = np.dstack([r, m, r])
        with out:
            out.clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=90)
            ext = [X[0, 0], X[0, -1], Y[-1, 0], Y[0, 0]]
            ax.imshow(rgb, extent=ext)
            if grid.value and size.value <= 400:
                ex = np.arange(max(0, np.ceil(ext[0] / 17.5)), min(tm.n_j - 1, np.floor(ext[1] / 17.5)) + 1) * 17.5
                ey = np.arange(max(0, np.ceil(ext[3] / 17.5)), min(tm.n_i - 1, np.floor(ext[2] / 17.5)) + 1) * 17.5
                EX, EY = np.meshgrid(ex, ey)
                ax.plot(EX.ravel(), EY.ravel(), "+", color="yellow", ms=5, mew=0.6, alpha=0.7)
            ax.plot(*pivot["p"], "o", mfc="none", mec="cyan", ms=10)
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            ax.set_xlabel("chip x (µm)"); ax.set_ylabel("chip y (µm)")
            ax.set_title(f"{ref.value} (magenta) vs {moving.value} (green)  |  cyan ring = pivot", fontsize=9)
            plt.show()
            plt.close(fig)
        status.value = (f"<b>{moving.value}</b>: shift ({dx.value:.2f}, {dy.value:.2f}) µm, rotate {rot.value:.2f}°"
                        f" about ({pivot['p'][0]:.0f}, {pivot['p'][1]:.0f}) µm")

    def on_preset(ch):
        if ch["new"] in PRESETS:
            cx.value, cy.value = PRESETS[ch["new"]]

    def on_pin(_):
        # move the pivot to the view centre without changing the current transform
        p, p2 = pivot["p"], np.array([cx.value, cy.value])
        d = np.array([dx.value, dy.value])
        d2 = p + d - p2 - _rot(rot.value, p - p2)
        pivot["p"] = p2
        set_sliders(float(d2[0]), float(d2[1]), rot.value)
        draw()

    def on_reset(_):
        pivot["p"] = np.array([cx.value, cy.value])
        set_sliders(0.0, 0.0, 0.0)
        draw()

    def on_save(_):
        state["channels"][moving.value] = current()
        state["orientation"] = orient.value
        json.dump(state, open(path, "w"), indent=1)
        status.value += f"<br>saved to {path.name}. Run <code>python src/align.py resample figures</code> to apply it to the full stack."

    moving.observe(lambda _: (load_channel(), draw()), "value")
    preset.observe(on_preset, "value")
    for w in (ref, cx, cy, size, dx, dy, rot, grid, only, orient):
        w.observe(draw, "value")
    b_pin.on_click(on_pin); b_reset.on_click(on_reset); b_save.on_click(on_save)

    load_channel()
    controls = W.VBox([moving, ref, preset, cx, cy, size, W.HTML("<hr>"), dx, dy, rot,
                       W.HBox([b_pin, b_reset, b_save]), W.HTML("<hr>"), grid, only, orient, status])
    display(W.HBox([controls, out]))
    draw()

