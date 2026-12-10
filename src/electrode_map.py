"""MaxWell electrodes <-> the registered images of a MaxOne chip.

The chip frame used throughout this repo equals MaxWell's electrode coordinates (given the right
chip_orientation in the config; src/orientation.py checks it against recorded activity), so a recording's
mapping (x, y) in µm is already a chip-frame point:

    electrode e  ->  x = (e % 220) * 17.5 µm,  y = (e // 220) * 17.5 µm   (MaxOne / MaxOne Plus array)

Image coordinates offered:
  * chip-frame stack  outputs/chip_frame_bf_dapi_cy5.tif, 0.5 µm/px, origin at (-40, -40) µm
  * raw scanner tiles  (tile row, tile col, y px, x px) in fovs/*.tiff of each channel
  * scanner stitched TIFF  (y px, x px); the stitched image is the tiles pasted at nominal stage steps, and
    where tiles overlap (~10% at each tile edge) the scanner BLENDS them, so the stitched image is ghosted
    there by up to ~6.5 µm. Use the raw tiles or the chip-frame stack for µm-level work.

Error on the pilot scan (see README; recompute for your own data):
  brightfield    0.41 µm median / 1.24 µm 95th pct, in-sample residual of the pad fit
  Hoechst, βIII  registered to brightfield to ~1 µm (per-tile offsets; culture-edge cross-check 0.5-1 µm)
  weak tiles     two culture-edge tiles (model weak_tiles) have too few visible electrodes to fit; their
                 electrodes come back with uncertain=True (placement off by ~5-14 µm) unless tweaked in the grid tool
  recording      best spike-vs-Hoechst match at (0, +2.5) µm from this mapping (2.5 µm scan step); a check on
                 the absolute registration, not a precision figure
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import align  # noqa: E402
import tilemodel  # noqa: E402

N_COL, N_ROW, PITCH = 220, 120, 17.5
ERROR_UM = {"bf": {"median": 0.41, "p95": 1.24}, "dapi": {"approx": 1.0}, "cy5": {"approx": 1.0}}


def electrode_to_xy(e):
    e = np.asarray(e)
    return (e % N_COL) * PITCH, (e // N_COL) * PITCH


def xy_to_electrode(x_um, y_um):
    """Nearest electrode number and the distance to its centre (µm)."""
    x_um, y_um = np.asarray(x_um, float), np.asarray(y_um, float)
    col = np.clip(np.round(x_um / PITCH), 0, N_COL - 1).astype(int)
    row = np.clip(np.round(y_um / PITCH), 0, N_ROW - 1).astype(int)
    d = np.hypot(x_um - col * PITCH, y_um - row * PITCH)
    return row * N_COL + col, d


class ElectrodeImageMap:
    def __init__(self):
        self.tm = align.load_model()
        self.overrides_version = self.tm.overrides_version
        expected = tilemodel.chip_orientation()
        if self.tm.orientation != expected:
            raise ValueError(f"orientation is {self.tm.orientation!r}, expected {expected!r} from the config "
                             f"(check outputs/manual_adjust.json)")
        self.nominal = {ch: tilemodel.nominal_positions(p) for ch, p in align.CHANNELS.items()}
        self.s, self.m = align.OUT_UM_PER_PX, align.OUT_MARGIN_UM

    # ---- chip-frame stack
    def xy_to_stack_px(self, x_um, y_um):
        """-> (row px, col px) in outputs/chip_frame_bf_dapi_cy5.tif."""
        return (np.asarray(y_um) + self.m) / self.s, (np.asarray(x_um) + self.m) / self.s

    def stack_px_to_xy(self, row_px, col_px):
        return np.asarray(col_px) * self.s - self.m, np.asarray(row_px) * self.s - self.m

    # ---- raw tiles and stitched image
    def xy_to_image(self, x_um, y_um, channel: str = "bf") -> dict:
        """-> tile (row, col), tile px (y, x) and stitched px (y, x) for one channel.
        Electrode-grid overrides (outputs/electrode_overrides.json) ARE applied; channel-vs-channel tweaks in
        outputs/manual_adjust.json are not."""
        tm = self.tm
        x_um, y_um = np.atleast_1d(np.asarray(x_um, float)), np.atleast_1d(np.asarray(y_um, float))
        xg, yg = tm.grid_forward(x_um, y_um)
        i, j = tm.chip_to_index(xg, yg)
        py, px = tm.index_to_stage(i, j)
        _, kk = tm.tree.query(np.c_[py, px])
        uy, ux = np.empty_like(py), np.empty_like(px)
        for k in np.unique(kk):
            sel = kk == k
            uy[sel], ux[sel] = tm.stage_to_tile(py[sel], px[sel], k)
            if channel != "bf":
                uy[sel] += tm.offsets[channel][k, 0]; ux[sel] += tm.offsets[channel][k, 1]
        tiles = [tm.tiles[k] for k in kk]
        nom = np.array([self.nominal[channel][t] for t in tiles])

        tweaked = {tuple(int(v) for v in key.split(",")) for key in (tm.overrides.get("tiles") or {})}
        uncertain = np.array([k in tm.weak_k and tm.tiles[k] not in tweaked for k in kk])
        return {"tile": tiles, "tile_px": np.c_[uy, ux], "stitched_px": np.c_[uy, ux] + nom,
                "uncertain": uncertain}

    def stitched_to_xy(self, sy, sx, channel: str = "bf"):
        """Stitched px -> chip µm (uses the tile whose nominal centre is nearest the pixel)."""
        tm = self.tm
        sy, sx = np.atleast_1d(np.asarray(sy, float)), np.atleast_1d(np.asarray(sx, float))
        nom = np.array([self.nominal[channel][t] for t in tm.tiles])
        centres = nom + np.array([tilemodel.TILE_H / 2, tilemodel.TILE_W / 2])
        kk = np.argmin(np.hypot(sy[:, None] - centres[None, :, 0], sx[:, None] - centres[None, :, 1]), 1)
        x, y = np.empty_like(sy), np.empty_like(sx)
        for k in np.unique(kk):
            sel = kk == k
            uy, ux = sy[sel] - nom[k, 0], sx[sel] - nom[k, 1]
            if channel != "bf":
                uy, ux = uy - tm.offsets[channel][k, 0], ux - tm.offsets[channel][k, 1]
            py, px = tm.tile_to_stage(uy, ux, k)
            i, j = tm.stage_to_index(py, px)
            x[sel], y[sel] = tm.index_to_chip(i, j)
        return tm.grid_inverse(x, y)

    # ---- convenience
    def electrode_to_image(self, e, channel: str = "bf") -> dict:
        x, y = electrode_to_xy(e)
        out = self.xy_to_image(x, y, channel)
        out["xy_um"] = np.c_[np.atleast_1d(x), np.atleast_1d(y)]
        out["stack_px"] = np.c_[self.xy_to_stack_px(np.atleast_1d(x), np.atleast_1d(y))]
        return out
