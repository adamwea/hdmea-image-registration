"""Per-tile registration: raw scanner tiles -> electrode grid, without the scanner's stitched image.

The scanner's stitched TIFF is just the tiles pasted at nominal stage steps (verified: tile centres are
byte-identical to the stitched image at info.json fovs_pos). Its seam errors are therefore systematic
(camera rotation/scale vs stage, lens distortion), so we model, jointly over all array tiles:

    u + D(u) + T_k = O + i*a + j*b

  u      pad centre in tile k's own pixels (y, x)
  D(u)   lens distortion shared by every tile and channel (2nd+3rd order polynomial; no linear part)
  T_k    position of tile k (one 2-vector per tile; reference tile pinned to its nominal position)
  O,a,b  electrode lattice in that common frame; (i, j) the electrode index

Channel offsets (DAPI vs BF, CY5 vs DAPI) are measured per tile on tile pairs, since each channel was
a separate scan.
"""
from __future__ import annotations

import glob
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

TILE_H, TILE_W = 2656, 3040
PITCH_UM = 17.5
# How the scan is turned relative to the chip: the array's long axis is put along chip x by a 90° or 270°
# rotation, with or without a mirror. The right one for a given setup is "chip_orientation" in the config
# (see README); it makes the chip frame equal MaxWell's electrode coordinates, x = column * 17.5 µm,
# y = row * 17.5 µm. src/orientation.py checks it against recorded activity.
ORIENTATIONS = ("rot90", "rot90_mirror", "rot270", "rot270_mirror")


def chip_orientation() -> str:
    """The configured chip orientation, read lazily so that importing this module never needs the config."""
    import align
    return align.chip_orientation()


# ------------------------------------------------------------------ tiles on disk
def tile_index(channel_tiff: Path) -> dict[tuple[int, int], Path]:
    out = {}
    for f in glob.glob(str(channel_tiff.parent / "fovs" / "*.tiff")):
        m = re.search(r"_(\d{4})_(\d{4})_\d+\.tiff$", f)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = Path(f)
    return out


def nominal_positions(channel_tiff: Path) -> dict[tuple[int, int], np.ndarray]:
    fp = json.load(open(channel_tiff.parent / "info.json"))["fovs_pos"]
    return {(r, c): np.array(fp[r][c], float) for r in range(len(fp)) for c in range(len(fp[r]))}


def poly_terms(u: np.ndarray) -> np.ndarray:
    """Distortion basis on tile coords u (n, 2) as (y, x); centred, in thousands of px."""
    y = (u[:, 0] - TILE_H / 2) / 1000.0
    x = (u[:, 1] - TILE_W / 2) / 1000.0
    return np.stack([x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3], 1)


# ------------------------------------------------------------------ pad detection in one tile
def detect_pads_tile(img: np.ndarray, template: np.ndarray, min_dist: int = 71) -> np.ndarray:
    im = img.astype(np.float32)
    im -= ndi.gaussian_filter(im, 30)
    t = template - template.mean()
    t /= np.linalg.norm(t) + 1e-9
    resp = fftconvolve(im, t[::-1, ::-1], mode="same")
    mx = ndi.maximum_filter(resp, size=min_dist)
    ys, xs = np.nonzero((resp == mx))
    keep = resp[ys, xs] > np.percentile(resp[ys, xs], 40)
    ys, xs = ys[keep], xs[keep]
    h, w = resp.shape
    ok = (ys > 0) & (ys < h - 1) & (xs > 0) & (xs < w - 1)
    ys, xs = ys[ok], xs[ok]
    c = resp[ys, xs]
    dy = 0.5 * (resp[ys - 1, xs] - resp[ys + 1, xs]) / (resp[ys - 1, xs] - 2 * c + resp[ys + 1, xs] + 1e-9)
    dx = 0.5 * (resp[ys, xs - 1] - resp[ys, xs + 1]) / (resp[ys, xs - 1] - 2 * c + resp[ys, xs + 1] + 1e-9)
    return np.c_[ys + np.clip(dy, -1, 1), xs + np.clip(dx, -1, 1), c]


# ------------------------------------------------------------------ the joint fit
def fit(obs_k: np.ndarray, obs_u: np.ndarray, obs_ij: np.ndarray, tiles: list, ref: int,
        T_ref: np.ndarray, n_iter: int = 4, log=print) -> dict:
    """Least squares for distortion, lattice and tile positions; iterative outlier rejection."""
    K = len(tiles)
    free = [k for k in range(K) if k != ref]
    col_T = {k: 20 + 2 * n for n, k in enumerate(free)}
    P = 20 + 2 * len(free)
    keep = np.ones(len(obs_u), bool)
    for it in range(n_iter):
        n = keep.sum()
        k_, u_, ij_ = obs_k[keep], obs_u[keep], obs_ij[keep]
        N = poly_terms(u_)
        A = np.zeros((2 * n, P))
        rhs = np.zeros(2 * n)
        ry, rx = np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)
        # O + i a + j b - T_k - N c = u
        A[ry, 0:7] = -N; A[rx, 7:14] = -N
        A[ry, 14] = 1; A[rx, 15] = 1
        A[ry, 16] = ij_[:, 0]; A[rx, 17] = ij_[:, 0]
        A[ry, 18] = ij_[:, 1]; A[rx, 19] = ij_[:, 1]
        rhs[ry], rhs[rx] = u_[:, 0], u_[:, 1]
        for m, k in enumerate(k_):
            if k == ref:
                rhs[2 * m] += T_ref[0]; rhs[2 * m + 1] += T_ref[1]
            else:
                A[2 * m, col_T[k]] = -1; A[2 * m + 1, col_T[k] + 1] = -1
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        res_all = residuals(sol, obs_k, obs_u, obs_ij, col_T, ref, T_ref)
        mag = np.hypot(*res_all.T)
        med = np.median(mag[keep])
        keep = mag < max(4 * med, 1.0)
        log(f"    iter {it}: {n} pads, residual median {np.median(mag[keep]):.3f} px")
    T = {}
    for k in range(K):
        T[k] = T_ref.copy() if k == ref else sol[col_T[k]:col_T[k] + 2].copy()
    return {"cy": sol[0:7], "cx": sol[7:14], "O": sol[14:16], "a": sol[16:18], "b": sol[18:20],
            "T": T, "keep": keep, "resid": residuals(sol, obs_k, obs_u, obs_ij, col_T, ref, T_ref)}


def residuals(sol, obs_k, obs_u, obs_ij, col_T, ref, T_ref):
    N = poly_terms(obs_u)
    stage = obs_u + np.c_[N @ sol[0:7], N @ sol[7:14]]
    T = np.array([T_ref if k == ref else sol[col_T[k]:col_T[k] + 2] for k in obs_k])
    pred = sol[14:16] + obs_ij[:, :1] * sol[16:18] + obs_ij[:, 1:] * sol[18:20]
    return stage + T - pred


# ------------------------------------------------------------------ the model used for rendering
GRID_PARAMS = {"dx_um": 0.0, "dy_um": 0.0, "rot_deg": 0.0, "scale_x": 1.0, "scale_y": 1.0, "shear": 0.0}


def empty_overrides() -> dict:
    return {"version": 0, "global": {}, "tiles": {}}


def _affine(p: dict):
    th = np.radians(p.get("rot_deg", 0.0))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    S = np.array([[p.get("scale_x", 1.0), p.get("shear", 0.0)], [0.0, p.get("scale_y", 1.0)]])
    return R @ S, np.array([p.get("dx_um", 0.0), p.get("dy_um", 0.0)])


def apply_params(x, y, p: dict, centre):
    """q' = R(rot) S(scale, shear) (q - centre) + centre + (dx, dy); chip µm, (x, y)."""
    A, d = _affine(p)
    cx, cy = centre
    qx, qy = x - cx, y - cy
    return A[0, 0] * qx + A[0, 1] * qy + cx + d[0], A[1, 0] * qx + A[1, 1] * qy + cy + d[1]


def invert_params(x, y, p: dict, centre):
    A, d = _affine(p)
    Ai = np.linalg.inv(A)
    cx, cy = centre
    qx, qy = x - cx - d[0], y - cy - d[1]
    return Ai[0, 0] * qx + Ai[0, 1] * qy + cx, Ai[1, 0] * qx + Ai[1, 1] * qy + cy


class TileModel:
    def __init__(self, model_json: Path, channels: dict[str, Path], adjust_json: Path | None = None,
                 overrides_json: Path | None = None):
        m = json.load(open(model_json))
        self.m = m
        self.channels = channels
        self.cy, self.cx = np.array(m["cy"]), np.array(m["cx"])
        self.O, self.a, self.b = np.array(m["O"]), np.array(m["a"]), np.array(m["b"])
        self.n_i, self.n_j = m["n_i"], m["n_j"]
        self.um_per_px = m["um_per_px"]
        self.tiles = [tuple(t) for t in m["tiles"]]
        self.T = np.array(m["T"])                       # (K, 2) stage position of each tile
        self.offsets = {ch: np.array(v) for ch, v in m["channel_offsets"].items()}  # (K, 2) per channel
        self.paths = {ch: tile_index(p) for ch, p in channels.items()}
        self.tree = cKDTree(self.T + np.array([TILE_H / 2, TILE_W / 2]))
        self.adjust = {}
        self.orientation = m.get("orientation") or chip_orientation()
        if adjust_json is not None and Path(adjust_json).exists():
            adj = json.load(open(adjust_json))
            self.adjust = adj.get("channels", {})
            self.orientation = adj.get("orientation", self.orientation)
        self.overrides = empty_overrides()
        if overrides_json is not None and Path(overrides_json).exists():
            self.overrides = json.load(open(overrides_json))
        self.overrides_version = self.overrides.get("version", 0)
        # tiles with too few visible electrodes to fit (culture edge); placed at nominal + median offset,
        # uncertain by ~5-14 µm unless tweaked by eye in the grid tool
        self.weak_tiles = [tuple(t) for t in m.get("weak_tiles", [])]
        self.weak_k = [self.tiles.index(t) for t in self.weak_tiles if t in self.tiles]

    # ------------------------------------------------ electrode-grid overrides (manual, from the grid tool)
    def array_centre(self):
        return (self.n_j - 1) * PITCH_UM / 2, (self.n_i - 1) * PITCH_UM / 2

    def tile_centre_chip(self, k):
        c = self.T[k] + np.array([TILE_H / 2, TILE_W / 2])
        i, j = self.stage_to_index(np.array([c[0]]), np.array([c[1]]))
        x, y = self.index_to_chip(i, j)
        return float(x[0]), float(y[0])

    def auto_owner(self, x, y):
        """Tile that supplies the automatic image at chip point (x, y): nearest fitted tile centre."""
        i, j = self.chip_to_index(np.ravel(x), np.ravel(y))
        py, px = self.index_to_stage(i, j)
        return self.tree.query(np.c_[py, px])[1]

    def grid_forward(self, x, y, ov=None):
        """Electrode-frame chip point -> automatic chip frame (where that point sits on the image).
        G = G_tile o G_global; identity when there are no overrides."""
        ov = self.overrides if ov is None else ov
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        g = ov.get("global") or {}
        x0, y0 = apply_params(x, y, g, self.array_centre()) if g else (x, y)
        tiles = ov.get("tiles") or {}
        if not tiles:
            return x0, y0
        k = self.auto_owner(x0, y0)
        xo, yo = x0.copy(), y0.copy()
        for key, p in tiles.items():
            kk = self.tiles.index(tuple(int(v) for v in key.split(",")))
            sel = k == kk
            if sel.any():
                xo[sel], yo[sel] = apply_params(x0[sel], y0[sel], p, self.tile_centre_chip(kk))
        return xo, yo

    def grid_inverse(self, x, y, ov=None):
        """Automatic chip frame -> electrode frame (inverse of grid_forward)."""
        ov = self.overrides if ov is None else ov
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        tiles = ov.get("tiles") or {}
        x0, y0 = x.copy(), y.copy()
        if tiles:
            k = self.auto_owner(x, y)
            for key, p in tiles.items():
                kk = self.tiles.index(tuple(int(v) for v in key.split(",")))
                sel = k == kk
                if sel.any():
                    x0[sel], y0[sel] = invert_params(x[sel], y[sel], p, self.tile_centre_chip(kk))
        g = ov.get("global") or {}
        return invert_params(x0, y0, g, self.array_centre()) if g else (x0, y0)

    # chip (µm) <-> electrode index
    def chip_to_index(self, x_um, y_um, orientation=None):
        o = orientation or self.orientation
        j = x_um / PITCH_UM                     # long axis is chip x in every option
        yi = y_um / PITCH_UM
        if o in ("rot90", "rot270_mirror"):
            i = (self.n_i - 1) - yi
        else:
            i = yi
        if o in ("rot270", "rot270_mirror"):
            j = (self.n_j - 1) - j
        return i, j

    def index_to_chip(self, i, j, orientation=None):
        """Inverse of chip_to_index."""
        o = orientation or self.orientation
        jj = (self.n_j - 1) - j if o in ("rot270", "rot270_mirror") else j
        yi = (self.n_i - 1) - i if o in ("rot90", "rot270_mirror") else i
        return jj * PITCH_UM, yi * PITCH_UM

    def stage_to_index(self, py, px):
        M = np.stack([self.a, self.b], 1)
        ij = np.linalg.solve(M, np.vstack([np.ravel(py) - self.O[0], np.ravel(px) - self.O[1]]))
        return ij[0].reshape(np.shape(py)), ij[1].reshape(np.shape(py))

    def tile_to_stage(self, uy, ux, k):
        N = poly_terms(np.c_[np.ravel(uy), np.ravel(ux)])
        return (np.ravel(uy) + N @ self.cy + self.T[k, 0], np.ravel(ux) + N @ self.cx + self.T[k, 1])

    def index_to_stage(self, i, j):
        return (self.O[0] + i * self.a[0] + j * self.b[0], self.O[1] + i * self.a[1] + j * self.b[1])

    def stage_to_tile(self, py, px, k):
        uy, ux = py - self.T[k, 0], px - self.T[k, 1]
        for _ in range(5):  # invert u + D(u) = p - T_k
            N = poly_terms(np.c_[uy, ux])
            uy = py - self.T[k, 0] - N @ self.cy
            ux = px - self.T[k, 1] - N @ self.cx
        return uy, ux

    @staticmethod
    def adjust_points(X, Y, adj: dict | None):
        """Display point -> source point for a manual rigid tweak: image appears shifted by (dx, dy)
        and rotated by rot_deg about pivot."""
        if not adj:
            return X, Y
        th = np.radians(adj.get("rot_deg", 0.0))
        px, py = adj.get("pivot_um", [0.0, 0.0])
        dx, dy = adj.get("dx_um", 0.0), adj.get("dy_um", 0.0)
        qx, qy = X - px - dx, Y - py - dy
        c, s = np.cos(-th), np.sin(-th)
        return c * qx - s * qy + px, s * qx + c * qy + py

    @lru_cache(maxsize=48)
    def tile_image(self, ch: str, k: int) -> np.ndarray:
        return tifffile.imread(self.paths[ch][self.tiles[k]])

    def render(self, ch: str, X: np.ndarray, Y: np.ndarray, use_offsets: bool = True,
               adjust: dict | None = None, orientation: str | None = None, use_grid: bool = True,
               grid_ov: dict | None = None) -> np.ndarray:
        """Image at chip points (X, Y) µm. With use_grid, the electrode-grid overrides are applied, so the
        chip frame stays the electrode frame; use_grid=False gives the automatic registration only."""
        adj = self.adjust.get(ch) if adjust is None else adjust
        Xs, Ys = self.adjust_points(np.asarray(X, float), np.asarray(Y, float), adj)
        Xs, Ys = Xs.ravel(), Ys.ravel()
        if use_grid:
            Xs, Ys = self.grid_forward(Xs, Ys, grid_ov)
        i, j = self.chip_to_index(Xs, Ys, orientation)
        py, px = self.index_to_stage(i, j)
        _, kk = self.tree.query(np.c_[py, px])
        out = np.zeros(py.shape, np.float32)
        for k in np.unique(kk):
            sel = kk == k
            uy, ux = self.stage_to_tile(py[sel], px[sel], k)
            if use_offsets and ch != "bf":
                uy, ux = uy + self.offsets[ch][k, 0], ux + self.offsets[ch][k, 1]
            out[sel] = ndi.map_coordinates(self.tile_image(ch, k), [uy, ux], order=1, mode="constant", cval=0)
        return out.reshape(np.shape(X))
