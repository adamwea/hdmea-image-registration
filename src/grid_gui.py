"""Electrode-grid tweak tool (ipywidgets): nudge where the electrodes sit on the brightfield image.

Used from notebooks/electrode_grid_tweak.ipynb:  from grid_gui import gui; gui()

The image stays put (automatic registration). Crosses mark where each electrode is placed; the sliders
move them. Scope is either the whole array ("global") or one microscope tile (its electrodes only).
Parameters per scope: shift x/y (µm), rotation (°), scale x/y (pitch), shear; rotation, scale and shear act
about the scope's centre (array centre, or the tile's centre). A tile tweak is applied on top of the global one.

Saving writes outputs/electrode_overrides.json (version + 1) and a copy in
outputs/electrode_overrides_history/. TileModel.render, the chip-frame stack and electrode_map read it;
re-render with `python src/align.py resample figures`.
"""
from __future__ import annotations

import copy
import datetime as dt
import json

import ipywidgets as W
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

import align
import tilemodel
from tilemodel import GRID_PARAMS, PITCH_UM

SLIDERS = {  # name: (min, max, step, format, label)
    "dx_um": (-10, 10, 0.02, ".2f", "shift x (µm)"),
    "dy_um": (-10, 10, 0.02, ".2f", "shift y (µm)"),
    "rot_deg": (-1, 1, 0.002, ".3f", "rotate (°)"),
    "scale_x": (0.99, 1.01, 0.0001, ".4f", "scale x (pitch)"),
    "scale_y": (0.99, 1.01, 0.0001, ".4f", "scale y (pitch)"),
    "shear": (-0.01, 0.01, 0.0001, ".4f", "shear (x per y)"),
}


def clean(ov):
    """Drop identity entries so the saved file lists only real tweaks."""
    def nz(p):
        return {k: float(v) for k, v in p.items() if abs(v - GRID_PARAMS[k]) > 1e-12}
    out = {"global": nz(ov.get("global", {})), "tiles": {}}
    for key, p in ov.get("tiles", {}).items():
        q = nz(p)
        if q:
            out["tiles"][key] = q
    return out


def gui():
    tm = align.load_model()
    obs = align.electrode_observations(tm)
    path, hist = align.OVERRIDES_JSON, align.OVERRIDES_HISTORY
    disk = json.load(open(path)) if path.exists() else tilemodel.empty_overrides()
    ov = {"global": dict(disk.get("global", {})), "tiles": copy.deepcopy(disk.get("tiles", {}))}
    xmax, ymax = (tm.n_j - 1) * PITCH_UM, (tm.n_i - 1) * PITCH_UM

    lay = dict(continuous_update=False, layout=W.Layout(width="430px"), style={"description_width": "120px"})
    tile_opts = [(f"tile row {r}, col {c}", f"{r},{c}") for r, c in tm.tiles]
    scope = W.Dropdown(options=[("whole array (global)", "global")] + tile_opts, value="global",
                       description="tweak scope", **lay)
    cx = W.FloatSlider(xmax / 2, min=0, max=xmax, step=1, description="view x (µm)", **lay)
    cy = W.FloatSlider(ymax / 2, min=0, max=ymax, step=1, description="view y (µm)", **lay)
    size = W.FloatSlider(140, min=40, max=800, step=10, description="view size (µm)", **lay)
    sl = {k: W.FloatSlider(GRID_PARAMS[k], min=a, max=b, step=s, readout_format=f, description=lab, **lay)
          for k, (a, b, s, f, lab) in SLIDERS.items()}
    show_det = W.Checkbox(True, description="show automatic detections (cyan)")
    b_reset, b_reset_all, b_save = W.Button(description="reset this scope"), W.Button(description="reset all"), \
        W.Button(description="save", button_style="success")
    stats, status, out = W.HTML(), W.HTML(), W.Output()
    busy = {"on": False}
    cache = {}

    def scope_params():
        if scope.value == "global":
            return ov.setdefault("global", {})
        return ov.setdefault("tiles", {}).setdefault(scope.value, {})

    def load_sliders():
        p = scope_params()
        busy["on"] = True
        for k, w in sl.items():
            w.value = p.get(k, GRID_PARAMS[k])
        busy["on"] = False

    def err(o):
        xg, yg = tm.grid_forward(obs["xe"], obs["ye"], o)
        return np.hypot(obs["xo"] - xg, obs["yo"] - yg)

    def fmt(e):
        return f"{np.median(e):.2f} / {np.percentile(e, 95):.2f} µm (n={len(e)})" if len(e) else "–"

    def update_stats():
        e0, e1 = err({}), err(clean(ov))
        h = size.value / 2
        inview = (np.abs(obs["xe"] - cx.value) < h) & (np.abs(obs["ye"] - cy.value) < h)
        rows = [("whole array", np.ones_like(inview))]
        if scope.value != "global":
            kk = tm.tiles.index(tuple(int(v) for v in scope.value.split(",")))
            rows.append((f"this tile ({scope.value})", obs["tile"] == kk))
        rows.append(("this view", inview))
        html = "<b>Distance, crosses to automatic detections</b> (median / 95th)<br><table>"
        html += "<tr><td></td><td>automatic</td><td>&nbsp;with tweaks</td></tr>"
        for name, m in rows:
            html += f"<tr><td>{name}</td><td>{fmt(e0[m])}</td><td>&nbsp;{fmt(e1[m])}</td></tr>"
        html += "</table>"
        med = [(np.median(e1[obs['tile'] == k]), tm.tiles[k]) for k in np.unique(obs["tile"])
               if (obs["tile"] == k).sum() >= 30]
        worst = sorted(med, reverse=True)[:5]
        html += "worst tiles (median, with tweaks): " + ", ".join(f"r{r}c{c} {m:.2f}" for m, (r, c) in worst)
        stats.value = html

    def view_image():
        key = (round(cx.value), round(cy.value), round(size.value))
        if key not in cache:
            h = size.value / 2
            step = size.value / 700
            X, Y = np.meshgrid(np.arange(cx.value - h, cx.value + h, step), np.arange(cy.value - h, cy.value + h, step))
            cache.clear()
            cache[key] = (X, Y, tm.render("bf", X, Y, use_grid=False))   # automatic image; it never moves
        return cache[key]

    def draw(*_):
        if busy["on"]:
            return
        p = scope_params()
        for k, w in sl.items():
            p[k] = w.value
        X, Y, im = view_image()
        h = size.value / 2
        o = clean(ov)
        ex = np.arange(max(0, np.floor((cx.value - h) / PITCH_UM) - 1), min(tm.n_j - 1, np.ceil((cx.value + h) / PITCH_UM) + 1) + 1)
        ey = np.arange(max(0, np.floor((cy.value - h) / PITCH_UM) - 1), min(tm.n_i - 1, np.ceil((cy.value + h) / PITCH_UM) + 1) + 1)
        EX, EY = np.meshgrid(ex * PITCH_UM, ey * PITCH_UM)
        gx, gy = tm.grid_forward(EX.ravel(), EY.ravel(), o)
        own = tm.auto_owner(EX.ravel(), EY.ravel())
        sel_k = None if scope.value == "global" else tm.tiles.index(tuple(int(v) for v in scope.value.split(",")))
        with out:
            out.clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(7.8, 7.8), dpi=90)
            lo, hi = np.percentile(im[im > 0], [1, 99.5]) if (im > 0).any() else (0, 1)
            ax.imshow(np.clip((im - lo) / (hi - lo + 1e-9), 0, 1), cmap="gray",
                      extent=[X[0, 0], X[0, -1], Y[-1, 0], Y[0, 0]])
            if show_det.value:
                m = (np.abs(obs["xo"] - cx.value) < h) & (np.abs(obs["yo"] - cy.value) < h)
                ax.plot(obs["xo"][m], obs["yo"][m], ".", color="cyan", ms=3)
            mine = own == sel_k if sel_k is not None else np.zeros(len(gx), bool)
            ax.plot(gx[~mine], gy[~mine], "+", color="red", ms=9, mew=1)
            ax.plot(gx[mine], gy[mine], "+", color="yellow", ms=9, mew=1)
            ax.set_xlim(cx.value - h, cx.value + h); ax.set_ylim(cy.value + h, cy.value - h)
            ax.set_xlabel("chip x (µm)"); ax.set_ylabel("chip y (µm)")
            ax.set_title("brightfield (fixed) + electrode centres (yellow = this tile)", fontsize=9)
            plt.show()
            plt.close(fig)
        update_stats()

    def on_scope(_):
        busy["on"] = True   # moving the view must not write the old scope's sliders into the new scope
        if scope.value == "global":
            cx.value, cy.value = xmax / 2, ymax / 2
        else:
            kk = tm.tiles.index(tuple(int(v) for v in scope.value.split(",")))
            x, y = tm.tile_centre_chip(kk)
            cx.value, cy.value = float(np.clip(x, 0, xmax)), float(np.clip(y, 0, ymax))
        busy["on"] = False
        load_sliders()
        draw()

    def on_reset(_):
        if scope.value == "global":
            ov["global"] = {}
        else:
            ov.get("tiles", {}).pop(scope.value, None)
        load_sliders()
        draw()

    def on_reset_all(_):
        ov["global"], ov["tiles"] = {}, {}
        load_sliders()
        draw()

    def on_save(_):
        cur = json.load(open(path)) if path.exists() else tilemodel.empty_overrides()
        o = clean(ov)
        o["version"] = int(cur.get("version", 0)) + 1
        o["saved"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        o["note"] = ("Electrode-grid tweaks on top of the automatic registration; chip µm, rotation/scale/shear "
                     "about the array centre (global) or the tile centre (tiles). Written by grid_gui.py.")
        path.write_text(json.dumps(o, indent=1))
        hist.mkdir(parents=True, exist_ok=True)
        (hist / f"electrode_overrides_v{o['version']:03d}.json").write_text(json.dumps(o, indent=1))
        status.value = (f"saved version {o['version']} to {path.name}. Re-render with "
                        f"<code>python src/align.py resample figures</code>.")

    scope.observe(on_scope, "value")
    for w in [cx, cy, size, show_det, *sl.values()]:
        w.observe(draw, "value")
    b_reset.on_click(on_reset); b_reset_all.on_click(on_reset_all); b_save.on_click(on_save)
    status.value = f"loaded {path.name} version {disk.get('version', 0)}"
    load_sliders()
    controls = W.VBox([scope, cx, cy, size, W.HTML("<hr>"), *sl.values(),
                       W.HBox([b_reset, b_reset_all, b_save]), show_det, W.HTML("<hr>"), stats, status])
    display(W.HBox([controls, out]))
    draw()
