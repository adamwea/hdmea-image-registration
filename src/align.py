"""Register tile scans of a MaxOne chip (brightfield + fluorescence channels) to its electrode grid.

Imaging inputs only. Paths and two per-dataset constants (array_bbox_px, chip_orientation) come from a local
config file (see config.example.json).

Stages (each cached under outputs/cache):
  1. crop      - load each stitched channel, crop the array region (+margin)
  2. lattice   - detect electrode pads in brightfield, fit the electrode lattice
                 (index -> stitched pixel), report the fit residuals
  3. offsets   - measure DAPI->BF and CY5->DAPI shifts on a grid of patches
  4. resample  - render all channels in chip coordinates (µm), write a Fiji stack
  5. figures   - example panels (PNG)

Run:  python src/align.py [stage ...]     (default: all stages)
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

# ---------------------------------------------------------------- config
# Input paths and the per-dataset constants (array_bbox_px, chip_orientation) live in a local, untracked JSON file
# (see config.example.json), so importing this module never needs it; only a stage that reads the images
# (or orientation.py, for the recording) does.
class ConfigError(RuntimeError):
    """The local config file is missing or incomplete."""


def config_path() -> Path:
    """Path in env var HDMEA_REG_CONFIG if set, else <repo>/config.json."""
    env = os.environ.get("HDMEA_REG_CONFIG")
    return Path(env).expanduser() if env else REPO / "config.json"


def load_config() -> dict:
    path = config_path()
    try:
        with open(path) as f:
            cfg = json.load(f)
    except FileNotFoundError:
        raise ConfigError(f"No config file at {path}. Copy config.example.json to config.json "
                          f"(or point HDMEA_REG_CONFIG at one) and fill in your paths.") from None
    except json.JSONDecodeError as e:
        raise ConfigError(f"Config file {path} is not valid JSON ({e}). See config.example.json.") from None
    if not isinstance(cfg, dict):
        raise ConfigError(f"Config file {path} must hold a JSON object. See config.example.json.")
    return cfg


def _require(cfg: dict, key: str):
    if not cfg.get(key):
        raise ConfigError(f'Config file {config_path()} has no "{key}". See config.example.json.')
    return cfg[key]


def image_dir() -> Path:
    """Folder of the scanner export."""
    return Path(_require(load_config(), "image_dir")).expanduser()


def channel_paths() -> dict[str, Path]:
    """Stitched TIFF per channel (bf, dapi, cy5); relative paths are taken from image_dir()."""
    cfg = load_config()
    root = Path(_require(cfg, "image_dir")).expanduser()
    channels = _require(cfg, "channels")
    missing = [ch for ch in ("bf", "dapi", "cy5") if ch not in channels]
    if missing:
        raise ConfigError(f'Config file {config_path()}: "channels" lacks {missing}. See config.example.json.')
    return {ch: root / Path(channels[ch]).expanduser() for ch in ("bf", "dapi", "cy5")}


def recording_path() -> Path:
    """The AxonTracking data.raw.h5 that orientation.py reads."""
    return Path(_require(load_config(), "recording")).expanduser()


def array_bbox_px() -> tuple[int, int, int, int]:
    """Rough bounding box of the electrode array in the stitched brightfield image, (y0, y1, x0, x1) px."""
    path = config_path()
    box = _require(load_config(), "array_bbox_px")
    try:
        y0, y1, x0, x1 = (int(v) for v in box)
    except (TypeError, ValueError):
        raise ConfigError(f'Config file {path}: "array_bbox_px" must be four numbers [y0, y1, x0, x1]. '
                          f"See config.example.json.") from None
    if not (y0 < y1 and x0 < x1):
        raise ConfigError(f'Config file {path}: "array_bbox_px" must have y0 < y1 and x0 < x1.')
    return y0, y1, x0, x1


def chip_orientation() -> str:
    """How the scan is turned relative to the chip's electrode coordinates (one of tilemodel.ORIENTATIONS)."""
    import tilemodel
    value = _require(load_config(), "chip_orientation")
    if value not in tilemodel.ORIENTATIONS:
        raise ConfigError(f'Config file {config_path()}: "chip_orientation" is {value!r}; '
                          f"use one of {list(tilemodel.ORIENTATIONS)}. See config.example.json.")
    return value


class _LazyChannels(Mapping):
    """CHANNELS: channel -> stitched TIFF path, read from the config on first use (not at import)."""

    def __getitem__(self, ch): return channel_paths()[ch]
    def __iter__(self): return iter(channel_paths())
    def __len__(self): return len(channel_paths())


CHANNELS = _LazyChannels()  # DAPI + BF share a scan session, CY5 was scanned separately


def __getattr__(name):  # IMG_ROOT kept as a lazily resolved module attribute
    if name == "IMG_ROOT":
        return image_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs"
CACHE = OUT / "cache"
FIG = OUT / "figures"

CROP_MARGIN = 1200         # px added around array_bbox_px (from the config) when cropping

PITCH_UM = 17.5            # MaxOne electrode pitch
N_SHORT, N_LONG = 120, 220  # electrodes along the array's short / long axis
OUT_UM_PER_PX = 0.5        # resolution of the chip-frame renders
OUT_MARGIN_UM = 40.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 1. crop
def crop_box() -> tuple[int, int, int, int]:
    y0, y1, x0, x1 = array_bbox_px()
    return y0 - CROP_MARGIN, y1 + CROP_MARGIN, x0 - CROP_MARGIN, x1 + CROP_MARGIN


def stage_crop() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    y0, y1, x0, x1 = crop_box()
    for ch, path in CHANNELS.items():
        dst = CACHE / f"crop_{ch}.npy"
        if dst.exists():
            log(f"crop {ch}: cached")
            continue
        log(f"crop {ch}: reading {path.name} ...")
        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            log(f"  {page.shape} {page.dtype} compression={page.compression}")
            img = page.asarray()
        np.save(dst, np.ascontiguousarray(img[y0:y1, x0:x1]))
        del img
    json.dump({"crop_box_yyxx": [y0, y1, x0, x1]}, open(CACHE / "crop.json", "w"))


def load_crop(ch: str) -> np.ndarray:
    return np.load(CACHE / f"crop_{ch}.npy", mmap_mode="r")


# ---------------------------------------------------------------- 2. lattice
def fft_lattice_vectors(patch: np.ndarray, pmin: float = 80, pmax: float = 130) -> np.ndarray:
    """Return the two real-space lattice vectors (rows: a, b; each (dy, dx) in px) from a BF patch."""
    p = patch.astype(np.float32)
    p = p - ndi.gaussian_filter(p, 40)
    win = np.hanning(p.shape[0])[:, None] * np.hanning(p.shape[1])[None, :]
    P = np.abs(np.fft.fftshift(np.fft.fft2(p * win))) ** 2
    h, w = P.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[:h, :w]
    fy, fx = (yy - cy) / h, (xx - cx) / w
    r = np.hypot(fy, fx)
    ann = (r > 1 / pmax) & (r < 1 / pmin) & ((fy > 0) | ((fy == 0) & (fx > 0)))  # half-plane
    Pm = np.where(ann, P, 0)
    peaks = []
    for _ in range(2):
        iy, ix = np.unravel_index(np.argmax(Pm), Pm.shape)
        # centroid refine in a 5x5 window
        sl = (slice(iy - 2, iy + 3), slice(ix - 2, ix + 3))
        wgt = P[sl]
        ky = (wgt * fy[sl]).sum() / wgt.sum()
        kx = (wgt * fx[sl]).sum() / wgt.sum()
        peaks.append((ky, kx))
        # suppress this peak and anything nearly collinear with it
        ang = np.arctan2(fy, fx) - np.arctan2(ky, kx)
        ang = np.abs(np.angle(np.exp(1j * ang)))
        Pm = np.where((ang < np.radians(30)) | (ang > np.radians(150)), 0, Pm)
    K = np.array(peaks)            # reciprocal vectors (cycles/px), rows
    A = np.linalg.inv(K).T         # real-space vectors: A @ K.T = I
    return A                        # rows are lattice vectors (dy, dx)


def detect_pads(bf: np.ndarray, template: np.ndarray | None = None) -> np.ndarray:
    """Matched-filter response for electrode pads (higher = more pad-like)."""
    img = bf.astype(np.float32)
    img = img - ndi.gaussian_filter(img, 30)
    if template is None:  # generic bright ~55 px square on a darker surround (zero-mean after centring)
        template = np.zeros((85, 85), np.float32)
        template[15:70, 15:70] = 1.0
    t = template - template.mean()
    t /= np.linalg.norm(t) + 1e-9
    return fftconvolve(img, t[::-1, ::-1], mode="same")


def stage_lattice() -> None:
    bf = np.asarray(load_crop("bf"))
    H, W = bf.shape
    log(f"lattice: BF crop {bf.shape}")
    c0 = (H // 2, W // 2)
    A = fft_lattice_vectors(bf[c0[0] - 2048:c0[0] + 2048, c0[1] - 2048:c0[1] + 2048])
    # order: a = more horizontal (image x), b = more vertical (image y); make both point +x / +y
    if abs(A[0, 1]) < abs(A[1, 1]):
        A = A[::-1]
    if A[0, 1] < 0: A[0] *= -1
    if A[1, 0] < 0: A[1] *= -1
    log(f"  FFT lattice a={A[0].round(2)} |a|={np.linalg.norm(A[0]):.2f}  b={A[1].round(2)} |b|={np.linalg.norm(A[1]):.2f}")

    resp = detect_pads(bf)
    # peaks: local maxima on a ~0.7-pitch neighbourhood
    mx = ndi.maximum_filter(resp, size=71)
    thr = np.percentile(resp, 90)
    ys, xs = np.nonzero((resp == mx) & (resp > thr))
    pts = np.stack([ys, xs], 1).astype(np.float64)
    log(f"  candidate pad peaks: {len(pts)}")

    # grow an affine lattice fit outward from the centre: p = O + i*a + j*b
    seed = pts[np.argmin(np.hypot(*(pts - np.array(c0)).T))]
    O, a, b = seed.copy(), A[0].copy(), A[1].copy()
    for radius in [1500, 3000, 6000, 10000, 16000, 30000]:
        near = np.hypot(*(pts - seed).T) < radius
        M = np.stack([a, b], 1)                       # 2x2, columns a, b
        ij = np.linalg.solve(M, (pts[near] - O).T).T  # fractional indices
        rij = np.round(ij)
        good = np.abs(ij - rij).max(1) < 0.25
        X = np.c_[np.ones(good.sum()), rij[good]]     # [1, i, j]
        coef, *_ = np.linalg.lstsq(X, pts[near][good], rcond=None)
        O, a, b = coef[0], coef[1], coef[2]
        log(f"  r<{radius:>5}: {good.sum():6d} inliers  |a|={np.linalg.norm(a):.3f} |b|={np.linalg.norm(b):.3f}")

    # refine: mean pad template from detections near the centre (certainly on the array)
    near = np.hypot(*(pts - seed).T) < 3000
    M = np.stack([a, b], 1)
    ij = np.linalg.solve(M, (pts[near] - O).T).T
    good = np.abs(ij - np.round(ij)).max(1) < 0.2
    half = 45
    patches = [bf[int(y) - half:int(y) + half + 1, int(x) - half:int(x) + half + 1].astype(np.float32)
               for y, x in pts[near][good] if half <= y < H - half and half <= x < W - half]
    template = np.mean(patches, 0)
    np.save(CACHE / "pad_template.npy", template)
    resp = detect_pads(bf, template)

    def peaks_at(grid_ij, O_, s=15):
        pred = O_ + grid_ij[:, :1] * a + grid_ij[:, 1:] * b
        found, score = np.full_like(pred, np.nan), np.full(len(pred), np.nan)
        for k, (py, px) in enumerate(pred):
            y, x = int(round(py)), int(round(px))
            if not (s + 1 <= y < H - s - 1 and s + 1 <= x < W - s - 1):
                continue
            win = resp[y - s:y + s + 1, x - s:x + s + 1]
            wy, wx = np.unravel_index(np.argmax(win), win.shape)
            if 0 < wy < 2 * s and 0 < wx < 2 * s:  # parabolic sub-pixel
                c = win[wy, wx]
                dy = 0.5 * (win[wy - 1, wx] - win[wy + 1, wx]) / (win[wy - 1, wx] - 2 * c + win[wy + 1, wx] + 1e-9)
                dx = 0.5 * (win[wy, wx - 1] - win[wy, wx + 1]) / (win[wy, wx - 1] - 2 * c + win[wy, wx + 1] + 1e-9)
                found[k] = (y - s + wy + dy, x - s + wx + dx)
                score[k] = c
        return found, score

    # array extent from template strength per row/column (the chip surface outside the array has
    # faint features on the same pitch, so detection counts alone over-extend the array)
    span_i = np.arange(-200, 200)
    span_j = np.arange(-300, 300)
    ii, jj = np.meshgrid(span_i, span_j, indexing="ij")
    grid = np.c_[ii.ravel(), jj.ravel()]
    _, sc = peaks_at(grid, O)
    S = sc.reshape(ii.shape)

    np.savez(CACHE / "extent_scores.npz", S=S, span_i=span_i, span_j=span_j)

    def best_window(profile, idx, n):
        """Index range of length n with the largest summed pad score (array size is known)."""
        p = np.nan_to_num(profile, nan=np.nanmin(profile))
        sums = np.convolve(p, np.ones(n), mode="valid")
        k = int(np.argmax(sums))
        lo, hi = int(idx[k]), int(idx[k + n - 1])
        inside_edge = (p[k], p[k + n - 1])
        outside_edge = (p[k - 1] if k > 0 else np.nan, p[k + n] if k + n < len(p) else np.nan)
        return lo, hi, inside_edge, outside_edge
    with np.errstate(all="ignore"):
        i0, i1, ie, oe = best_window(np.nanmedian(S, 1), span_i, N_SHORT)
        log(f"  i window {i0}..{i1}: edge score inside {np.round(ie, 1)} vs outside {np.round(oe, 1)}")
        rows = S[(span_i >= i0) & (span_i <= i1)]
        j0, j1, je, oje = best_window(np.nanmedian(rows, 0), span_j, N_LONG)
        log(f"  j window {j0}..{j1}: edge score inside {np.round(je, 1)} vs outside {np.round(oje, 1)}")
    log(f"  array extent: {i1 - i0 + 1} along image x, {j1 - j0 + 1} along image y (array size imposed: {N_SHORT} x {N_LONG})")
    O = O + i0 * a + j0 * b
    ii, jj = np.meshgrid(np.arange(i1 - i0 + 1), np.arange(j1 - j0 + 1), indexing="ij")
    grid_ij = np.c_[ii.ravel(), jj.ravel()]
    found, score = peaks_at(grid_ij, O)
    pred = O + grid_ij[:, :1] * a + grid_ij[:, 1:] * b
    ok = np.isfinite(score) & (score > np.nanpercentile(score, 20))  # drop pads hidden under cells
    ok &= np.hypot(*(found - pred).T) < 12
    # final global fit: affine + quadratic terms (stitching/lens distortion check)
    gi, gj = grid_ij[ok, 0].astype(float), grid_ij[ok, 1].astype(float)
    X_aff = np.c_[np.ones_like(gi), gi, gj]
    coef_aff, *_ = np.linalg.lstsq(X_aff, found[ok], rcond=None)
    res_aff = found[ok] - X_aff @ coef_aff
    rms = lambda r: float(np.sqrt((r ** 2).sum(1).mean()))
    um_per_px = PITCH_UM / np.mean([np.linalg.norm(coef_aff[1]), np.linalg.norm(coef_aff[2])])
    log(f"  refined pads used: {ok.sum()} / {len(pred)}; affine residual RMS {rms(res_aff):.2f} px"
        f" = {rms(res_aff) * um_per_px:.2f} µm; pixel size {um_per_px:.4f} µm/px")
    y0, _, x0, _ = json.load(open(CACHE / "crop.json"))["crop_box_yyxx"]
    lat = {
        "note": "p_crop(i, j) = O + i*a + j*b ; (dy, dx) in BF crop pixels. i along image x (short axis), j along image y (long axis).",
        "O": coef_aff[0].tolist(), "a": coef_aff[1].tolist(), "b": coef_aff[2].tolist(),
        "n_i": int(i1 - i0 + 1), "n_j": int(j1 - j0 + 1),
        "um_per_px": float(um_per_px),
        "affine_residual_rms_px": rms(res_aff), "affine_residual_rms_um": rms(res_aff) * um_per_px,
        "pads_used": int(ok.sum()),
        "crop_origin_stitched_yx": [y0, x0],
    }
    json.dump(lat, open(CACHE / "lattice.json", "w"), indent=1)
    np.savez(CACHE / "lattice_points.npz", ij=grid_ij[ok], found=found[ok], resid=res_aff)


# ---------------------------------------------------------------- 3. offsets
def bandpass(img: np.ndarray, s1: float, s2: float) -> np.ndarray:
    img = img.astype(np.float32)
    d = ndi.gaussian_filter(img, s1) - ndi.gaussian_filter(img, s2)
    return (d - d.mean()) / (d.std() + 1e-9)


def notch_lattice(img: np.ndarray, a: np.ndarray, b: np.ndarray, order: int = 4, rad: float = 3) -> np.ndarray:
    """Remove the electrode-lattice frequencies (and harmonics) so cells, not pads, drive correlation."""
    h, w = img.shape
    K = np.linalg.inv(np.stack([a, b], 0).T)  # rows: reciprocal vectors (cycles/px), (ky, kx)
    F = np.fft.fft2(img)
    fy = np.fft.fftfreq(h)[:, None] * h
    fx = np.fft.fftfreq(w)[None, :] * w
    mask = np.ones((h, w), bool)
    for n in range(-order, order + 1):
        for m in range(-order, order + 1):
            if n == 0 and m == 0:
                continue
            ky, kx = n * K[0] + m * K[1]
            mask &= np.hypot(fy - ky * h, fx - kx * w) > rad
    return np.fft.ifft2(F * mask).real


def measure_shift(ref: np.ndarray, mov: np.ndarray, maxs: int = 80) -> tuple[float, float, float]:
    """Shift t (dy, dx) such that ref(p) ~= mov(p + t). Returns (dy, dx, peak z-score)."""
    F = np.fft.fft2(ref) * np.conj(np.fft.fft2(mov))
    c = np.fft.fftshift(np.fft.ifft2(F).real) / ref.size
    h, w = c.shape
    cy, cx = h // 2, w // 2
    sub = c[cy - maxs:cy + maxs + 1, cx - maxs:cx + maxs + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    z = (sub[iy, ix] - sub.mean()) / (sub.std() + 1e-12)
    y, x = float(iy), float(ix)
    if 0 < iy < sub.shape[0] - 1 and 0 < ix < sub.shape[1] - 1:  # parabolic sub-pixel
        c0 = sub[iy, ix]
        y += 0.5 * (sub[iy - 1, ix] - sub[iy + 1, ix]) / (sub[iy - 1, ix] - 2 * c0 + sub[iy + 1, ix] + 1e-12)
        x += 0.5 * (sub[iy, ix - 1] - sub[iy, ix + 1]) / (sub[iy, ix - 1] - 2 * c0 + sub[iy, ix + 1] + 1e-12)
    # ref * conj(mov) peaks at -t when ref(p) = mov(p + t); the self-test pins the sign
    return -(y - maxs), -(x - maxs), float(z)


def _selftest_shift() -> None:
    rng = np.random.default_rng(0)
    ref = ndi.gaussian_filter(rng.standard_normal((512, 512)), 3)
    mov = np.roll(ref, (7, -4), (0, 1))  # mov(p) = ref(p - (7,-4))  ->  ref(p) = mov(p + (7,-4))
    dy, dx, _ = measure_shift(ref, mov)
    assert abs(dy - 7) < 0.3 and abs(dx + 4) < 0.3, (dy, dx)


def stage_offsets() -> None:
    _selftest_shift()
    lat = json.load(open(CACHE / "lattice.json"))
    a, b, O = np.array(lat["a"]), np.array(lat["b"]), np.array(lat["O"])
    bf, dapi, cy5 = (load_crop(c) for c in ("bf", "dapi", "cy5"))
    n_i, n_j = lat["n_i"], lat["n_j"]
    P = 2048
    rows = []
    for fi in np.linspace(0.15, 0.85, 3):
        for fj in np.linspace(0.1, 0.9, 6):
            cy_, cx_ = O + fi * (n_i - 1) * a + fj * (n_j - 1) * b
            y, x = int(cy_) - P // 2, int(cx_) - P // 2
            sl = (slice(y, y + P), slice(x, x + P))
            D = bandpass(dapi[sl][::2, ::2], 3, 10)
            C = bandpass(cy5[sl][::2, ::2], 3, 10)
            Bn = notch_lattice(-np.asarray(bf[sl], np.float32), a, b)[::2, ::2]
            Bn = bandpass(Bn, 3, 10)
            t_cd = np.array(measure_shift(D, C, 40))   # DAPI(p) = CY5(p + t)
            t_db = np.array(measure_shift(Bn, D, 40))  # BF(p)   = DAPI(p + t)
            rows.append([cy_, cx_, *(t_cd[:2] * 2), t_cd[2], *(t_db[:2] * 2), t_db[2]])
    R = np.array(rows)
    um = lat["um_per_px"]
    hdr = "patch_cy patch_cx cy5_to_dapi_dy cy5_to_dapi_dx z dapi_to_bf_dy dapi_to_bf_dx z"
    np.savetxt(CACHE / "offsets.tsv", R, header=hdr, fmt="%.2f")

    def summarize(cols, zcol, name):
        good = R[:, zcol] > 5
        t = np.median(R[good][:, cols], 0)
        spread = R[good][:, cols] - t
        # a constant shift across the array means no rotation/scale between scans
        log(f"  {name}: median shift (dy, dx) = {t.round(1)} px = {(t * um).round(2)} µm"
            f" | {good.sum()}/{len(R)} patches | patch-to-patch MAD {np.median(np.abs(spread), 0).round(1)} px")
        return t, int(good.sum())
    t_cd, n_cd = summarize([2, 3], 4, "CY5 -> DAPI")
    t_db, n_db = summarize([5, 6], 7, "DAPI -> BF ")
    off = {"note": "sample channel at p_bf + t to align it onto BF (stitched/crop px, (dy, dx))",
           "dapi": t_db.tolist(), "cy5": (t_db + t_cd).tolist(),
           "cy5_to_dapi": t_cd.tolist(), "n_patches": {"cy5_to_dapi": n_cd, "dapi_to_bf": n_db}}
    json.dump(off, open(CACHE / "offsets.json", "w"), indent=1)


# ---------------------------------------------------------------- 4. resample
def chip_to_crop(x_um: np.ndarray, y_um: np.ndarray, lat: dict) -> tuple[np.ndarray, np.ndarray]:
    """Chip frame (first-pass orientation) -> BF crop pixel coords.

    First-pass orientation: the image is rotated 90° so the array's long axis runs along chip x.
      chip x = PITCH * j          (j: index along image y / long axis)
      chip y = PITCH * (n_i-1-i)  (i: index along image x / short axis)
    A rotation, not a mirror. Only the per-tile model uses the configured chip_orientation.
    """
    a, b, O = np.array(lat["a"]), np.array(lat["b"]), np.array(lat["O"])
    j = x_um / PITCH_UM
    i = (lat["n_i"] - 1) - y_um / PITCH_UM
    py = O[0] + i * a[0] + j * b[0]
    px = O[1] + i * a[1] + j * b[1]
    return py, px


def render(ch: str, lat: dict, off: dict | None, x_um: np.ndarray, y_um: np.ndarray,
           shift: bool = True) -> np.ndarray:
    py, px = chip_to_crop(x_um, y_um, lat)
    if off is not None and ch != "bf" and shift:
        t = off[ch]
        py, px = py + t[0], px + t[1]
    img = load_crop(ch)
    return ndi.map_coordinates(img, [py, px], order=1, mode="constant", cval=0).astype(np.float32)


def chip_grid(x0, x1, y0, y1, step):
    xs = np.arange(x0, x1, step)
    ys = np.arange(y0, y1, step)
    X, Y = np.meshgrid(xs, ys)
    return X, Y


def stage_resample() -> None:
    lat = json.load(open(CACHE / "lattice.json"))
    off = json.load(open(CACHE / "offsets.json"))
    m = OUT_MARGIN_UM
    X, Y = chip_grid(-m, (lat["n_j"] - 1) * PITCH_UM + m, -m, (lat["n_i"] - 1) * PITCH_UM + m, OUT_UM_PER_PX)
    stack = []
    for ch in ("bf", "dapi", "cy5"):
        log(f"resample {ch} -> chip frame {X.shape} at {OUT_UM_PER_PX} µm/px")
        im = render(ch, lat, off, X, Y)
        stack.append(np.clip(im, 0, 255).astype(np.uint8))
    stack = np.stack(stack)
    np.save(CACHE / "chip_stack.npy", stack)
    OUT.mkdir(exist_ok=True)
    tif = OUT / "chip_frame_bf_dapi_cy5.tif"
    tifffile.imwrite(tif, stack, imagej=True, resolution=(1 / OUT_UM_PER_PX, 1 / OUT_UM_PER_PX),
                     metadata={"axes": "CYX", "unit": "um", "Labels": ["BF", "DAPI", "CY5"]})
    json.dump({"um_per_px": OUT_UM_PER_PX, "origin_um": [-m, -m],
               "note": "pixel (u, v) -> chip (x, y) µm = (u*s - margin, v*s - margin); electrode (0,0) at chip (0,0)."
                       " First-pass orientation (see chip_to_crop)."},
              open(OUT / "chip_frame.json", "w"), indent=1)
    log(f"  wrote {tif} {stack.shape}")


# ---------------------------------------------------------------- 5. figures
def stage_figures() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    lat = json.load(open(CACHE / "lattice.json"))
    off = json.load(open(CACHE / "offsets.json"))
    stack = np.load(CACHE / "chip_stack.npy")
    s, m = OUT_UM_PER_PX, OUT_MARGIN_UM
    ext = [-m, -m + stack.shape[2] * s, -m + stack.shape[1] * s, -m]

    def norm(im, lo=1, hi=99.7):
        a_, b_ = np.percentile(im[im > 0] if (im > 0).any() else im, [lo, hi])
        return np.clip((im - a_) / (b_ - a_ + 1e-9), 0, 1)

    def merge(dapi, cy5):
        return np.dstack([norm(cy5), norm(cy5) * 0.15 + norm(dapi) * 0.6, norm(dapi)])  # magenta-ish CY5, blue/cyan DAPI

    # 1. overview: whole array in chip frame
    ds = 8
    fig, ax = plt.subplots(2, 1, figsize=(12, 7.6), dpi=150)
    ax[0].imshow(norm(stack[0][::ds, ::ds].astype(float)), cmap="gray", extent=ext)
    ax[1].imshow(merge(stack[1][::ds, ::ds].astype(float), stack[2][::ds, ::ds].astype(float)), extent=ext)
    for a_ in ax:
        a_.add_patch(plt.Rectangle((0, 0), (lat["n_j"] - 1) * PITCH_UM, (lat["n_i"] - 1) * PITCH_UM,
                                   fill=False, ec="yellow", lw=0.8))
        a_.set_xlabel("chip x (µm)"); a_.set_ylabel("chip y (µm)")
    ax[0].set_title("Brightfield", fontsize=9)
    ax[1].set_title("DAPI (cyan) + CY5 (magenta), CY5 shift-corrected", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "01_overview_chip_frame.png"); plt.close(fig)

    # 2. zoom with electrode centres: three channels side by side
    zx, zy, zw = 0.45 * (lat["n_j"] - 1) * PITCH_UM, 0.5 * (lat["n_i"] - 1) * PITCH_UM, 160
    X, Y = chip_grid(zx, zx + zw, zy, zy + zw, 0.2)
    bf = render("bf", lat, off, X, Y); dp = render("dapi", lat, off, X, Y); c5 = render("cy5", lat, off, X, Y)
    ex = np.arange(np.ceil(zx / PITCH_UM), np.floor((zx + zw) / PITCH_UM) + 1) * PITCH_UM
    ey = np.arange(np.ceil(zy / PITCH_UM), np.floor((zy + zw) / PITCH_UM) + 1) * PITCH_UM
    EX, EY = np.meshgrid(ex, ey)
    zext = [zx, zx + zw, zy + zw, zy]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4), dpi=150)
    ax[0].imshow(norm(bf), cmap="gray", extent=zext); ax[0].set_title("Brightfield + electrode centres", fontsize=9)
    ax[1].imshow(norm(c5), cmap="gray", extent=zext); ax[1].set_title("CY5 + electrode centres", fontsize=9)
    ax[2].imshow(merge(dp, c5), extent=zext); ax[2].set_title("DAPI + CY5 + electrode centres", fontsize=9)
    for a_ in ax:
        a_.plot(EX.ravel(), EY.ravel(), "+", color="red", ms=4, mew=0.6)
        a_.set_xlabel("chip x (µm)")
    ax[0].set_ylabel("chip y (µm)")
    fig.tight_layout(); fig.savefig(FIG / "02_zoom_electrodes_three_channels.png"); plt.close(fig)

    # 3. CY5 shift: before vs after, DAPI outlines on CY5
    zw2 = 70
    X, Y = chip_grid(zx, zx + zw2, zy, zy + zw2, 0.2)
    dp = render("dapi", lat, off, X, Y)
    c_raw = render("cy5", lat, off, X, Y, shift=False)
    c_cor = render("cy5", lat, off, X, Y, shift=True)
    dp_raw = render("dapi", lat, off, X, Y, shift=False)
    lvl = np.percentile(dp, 97)
    zext = [zx, zx + zw2, zy + zw2, zy]
    t = np.array(off["cy5_to_dapi"]) * lat["um_per_px"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.6), dpi=150)
    ax[0].imshow(norm(c_raw), cmap="magma", extent=zext); ax[0].contour(X, Y, dp_raw, [np.percentile(dp_raw, 97)], colors="cyan", linewidths=0.6)
    ax[0].set_title("CY5 as scanned, DAPI outlined", fontsize=9)
    ax[1].imshow(norm(c_cor), cmap="magma", extent=zext); ax[1].contour(X, Y, dp, [lvl], colors="cyan", linewidths=0.6)
    ax[1].set_title(f"CY5 shifted {np.hypot(*t):.1f} µm onto DAPI", fontsize=9)
    for a_ in ax: a_.set_xlabel("chip x (µm)")
    fig.tight_layout(); fig.savefig(FIG / "03_cy5_shift_before_after.png"); plt.close(fig)

    # 4. registration error map: per-electrode residual of the affine lattice fit
    d = np.load(CACHE / "lattice_points.npz")
    ij, res = d["ij"], d["resid"] * lat["um_per_px"]
    xs = ij[:, 1] * PITCH_UM
    ys = (lat["n_i"] - 1 - ij[:, 0]) * PITCH_UM
    mag = np.hypot(*res.T)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), dpi=150, gridspec_kw={"width_ratios": [3, 1]})
    sc = ax[0].scatter(xs, ys, c=mag, s=1, cmap="viridis", vmin=0, vmax=np.percentile(mag, 99))
    ax[0].invert_yaxis(); ax[0].set_aspect("equal")
    ax[0].set_xlabel("chip x (µm)"); ax[0].set_ylabel("chip y (µm)")
    ax[0].set_title("Lattice-fit residual per electrode (µm)", fontsize=9)
    fig.colorbar(sc, ax=ax[0], fraction=0.02)
    ax[1].hist(mag, bins=80, color="0.3"); ax[1].set_xlabel("residual (µm)")
    ax[1].set_title(f"median {np.median(mag):.2f} µm, 95th {np.percentile(mag, 95):.2f} µm", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "04_registration_residuals.png"); plt.close(fig)
    log(f"figures -> {FIG}")


# ---------------------------------------------------------------- 6. per-tile model (supersedes the stitched fit)
MODEL_JSON = CACHE / "tile_model.json"
ADJUST_JSON = OUT / "manual_adjust.json"   # written by notebooks/manual_alignment.ipynb (channel vs channel)
OVERRIDES_JSON = OUT / "electrode_overrides.json"   # written by notebooks/electrode_grid_tweak.ipynb (grid vs brightfield)
OVERRIDES_HISTORY = OUT / "electrode_overrides_history"


def electrode_centre_offset(template: np.ndarray) -> np.ndarray:
    """Offset (dy, dx, tile px) from the detector's centre to the electrode's centre of symmetry.

    The detector matches a mean electrode image whose oblique lighting casts a shadow along two sides, so
    its peak is not the electrode's middle. The electrode outline is symmetric under a 180° turn: correlate
    the template's edge map with itself rotated 180°; the peak sits at twice the symmetry centre."""
    g = ndi.gaussian_filter(template.astype(float), 1)
    e = np.hypot(ndi.sobel(g, 0), ndi.sobel(g, 1))
    e -= e.mean()
    c = fftconvolve(e, e, mode="same")
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    dy = 0.5 * (c[iy - 1, ix] - c[iy + 1, ix]) / (c[iy - 1, ix] - 2 * c[iy, ix] + c[iy + 1, ix])
    dx = 0.5 * (c[iy, ix - 1] - c[iy, ix + 1]) / (c[iy, ix - 1] - 2 * c[iy, ix] + c[iy, ix + 1])
    h = np.array(template.shape) // 2
    return (np.array([iy + dy, ix + dx]) - h) / 2


def stage_tilefit() -> None:
    import tilemodel as tm
    _selftest_shift()
    lat = json.load(open(CACHE / "lattice.json"))
    O, a, b = (np.array(lat[k]) for k in ("O", "a", "b"))
    y0, x0 = lat["crop_origin_stitched_yx"]
    O_st = O + np.array([y0, x0])                       # stitched-frame lattice (first guess)
    M = np.stack([a, b], 1)
    template = np.load(CACHE / "pad_template.npy")
    centre_off = electrode_centre_offset(template)
    log(f"  electrode centre correction (detector bias): {centre_off.round(2)} tile px")
    tiles_bf = tm.tile_index(CHANNELS["bf"])
    nominal = tm.nominal_positions(CHANNELS["bf"])
    # tiles whose footprint touches the array
    corners = np.array([O_st + i * a + j * b for i in (0, lat["n_i"] - 1) for j in (0, lat["n_j"] - 1)])
    lo, hi = corners.min(0) - 300, corners.max(0) + 300
    tiles = [k for k, p in nominal.items()
             if p[0] < hi[0] and p[0] + tm.TILE_H > lo[0] and p[1] < hi[1] and p[1] + tm.TILE_W > lo[1]]
    tiles.sort()
    log(f"tilefit: {len(tiles)} tiles touch the array")
    obs_k, obs_u, obs_ij = [], [], []
    for k, rc in enumerate(tiles):
        img = tifffile.imread(tiles_bf[rc])
        pads = tm.detect_pads_tile(img, template)
        pads[:, :2] += centre_off
        p_st = pads[:, :2] + nominal[rc]
        f = np.linalg.solve(M, (p_st - O_st).T).T
        r = np.round(f)
        ok = (np.abs(f - r).max(1) < 0.3) & (r[:, 0] >= 0) & (r[:, 0] < lat["n_i"]) & (r[:, 1] >= 0) & (r[:, 1] < lat["n_j"])
        obs_k += [k] * int(ok.sum()); obs_u.append(pads[ok, :2]); obs_ij.append(r[ok])
    obs_k = np.array(obs_k); obs_u = np.concatenate(obs_u); obs_ij = np.concatenate(obs_ij)
    log(f"  {len(obs_u)} pad observations (overlaps counted per tile)")
    counts = np.bincount(obs_k, minlength=len(tiles))
    ref = int(np.argmax(counts))
    res = tm.fit(obs_k, obs_u, obs_ij, tiles, ref, nominal[tiles[ref]], log=log)
    um = PITCH_UM / np.mean([np.linalg.norm(res["a"]), np.linalg.norm(res["b"])])
    mag = np.hypot(*res["resid"][res["keep"]].T) * um
    log(f"  per-tile model: residual median {np.median(mag):.3f} µm, 95th {np.percentile(mag, 95):.3f} µm,"
        f" {res['keep'].sum()} pads kept; pixel {um:.4f} µm/px")
    weak = [tiles[k] for k in range(len(tiles)) if counts[k] < 30]
    # tiles with too few pads (under the culture edge) take their nominal step from the fit's mean step
    T = np.array([res["T"][k] for k in range(len(tiles))])
    if weak:
        good = np.array([counts[k] >= 30 for k in range(len(tiles))])
        nom = np.array([nominal[t] for t in tiles])
        d = np.median((T - nom)[good], 0)
        for k in np.nonzero(~good)[0]:
            T[k] = nom[k] + d
        log(f"  {len(weak)} tiles with <30 pads placed at nominal + median offset: {weak}")

    # per-tile channel offsets on tile pairs
    paths = {ch: tm.tile_index(p) for ch, p in CHANNELS.items()}
    offs = {"dapi": [], "cy5": []}
    zs = {"dapi": [], "cy5": []}
    for k, rc in enumerate(tiles):
        B_ = notch_lattice(-tifffile.imread(paths["bf"][rc]).astype(np.float32), res["a"], res["b"])[::2, ::2]
        D_ = tifffile.imread(paths["dapi"][rc])[::2, ::2]
        C_ = tifffile.imread(paths["cy5"][rc])[::2, ::2]
        Bn, Dn, Cn = bandpass(B_, 3, 10), bandpass(D_, 3, 10), bandpass(C_, 3, 10)
        t_db = np.array(measure_shift(Bn, Dn, 40)); t_cd = np.array(measure_shift(Dn, Cn, 40))
        offs["dapi"].append(t_db[:2] * 2); zs["dapi"].append(t_db[2])
        offs["cy5"].append(t_cd[:2] * 2); zs["cy5"].append(t_cd[2])   # CY5 -> DAPI for now
    final = {}
    for ch in ("dapi", "cy5"):
        o, z = np.array(offs[ch]), np.array(zs[ch])
        good = z > 5
        med = np.median(o[good], 0)
        good &= np.hypot(*(o - med).T) < 3
        o[~good] = med
        final[ch] = o
        log(f"  {ch} per-tile offset: median {med.round(2)} px, used per-tile on {good.sum()}/{len(o)} tiles,"
            f" spread (MAD) {np.median(np.abs(o[good] - med), 0).round(2)} px")
    final["cy5"] = final["cy5"] + final["dapi"]          # chain: CY5 -> DAPI -> BF
    model = {"cy": res["cy"].tolist(), "cx": res["cx"].tolist(), "O": res["O"].tolist(),
             "a": res["a"].tolist(), "b": res["b"].tolist(), "n_i": lat["n_i"], "n_j": lat["n_j"],
             "um_per_px": float(um), "tiles": [list(t) for t in tiles], "T": T.tolist(),
             "channel_offsets": {ch: v.tolist() for ch, v in final.items()}, "orientation": chip_orientation(),
             "residual_median_um": float(np.median(mag)), "residual_p95_um": float(np.percentile(mag, 95)),
             "electrode_centre_offset_px": centre_off.tolist(),
             "weak_tiles": [list(t) for t in weak]}
    json.dump(model, open(MODEL_JSON, "w"))
    np.savez(CACHE / "tile_points.npz", k=obs_k, u=obs_u, ij=obs_ij, resid=res["resid"], keep=res["keep"])


def electrode_observations(tm):
    """One automatic electrode-centre detection per electrode, from the tile that supplies its pixels.
    Returns electrode-frame position (xe, ye), detected position in the automatic chip frame (xo, yo),
    and the supplying tile index."""
    d = np.load(CACHE / "tile_points.npz")
    keep = d["keep"]
    k, u, ij = d["k"][keep], d["u"][keep], d["ij"][keep]
    xo, yo = np.empty(len(k)), np.empty(len(k))
    for kk in np.unique(k):
        sel = k == kk
        py, px = tm.tile_to_stage(u[sel, 0], u[sel, 1], kk)
        i, j = tm.stage_to_index(py, px)
        xo[sel], yo[sel] = tm.index_to_chip(i, j)
    xe, ye = tm.index_to_chip(ij[:, 0].astype(float), ij[:, 1].astype(float))
    el = np.round(ye / PITCH_UM).astype(int) * 220 + np.round(xe / PITCH_UM).astype(int)
    owner = tm.auto_owner(xe, ye)
    order = np.lexsort([(k != owner).astype(int), el])      # per electrode, prefer its supplying tile
    first = order[np.r_[True, np.diff(el[order]) != 0]]
    return {"xe": xe[first], "ye": ye[first], "xo": xo[first], "yo": yo[first], "tile": owner[first],
            "el": el[first]}


def load_model():
    import tilemodel as tm
    return tm.TileModel(MODEL_JSON, channel_paths(), ADJUST_JSON, OVERRIDES_JSON)


def stage_resample_tiles() -> None:
    tmod = load_model()
    m = OUT_MARGIN_UM
    X, Y = chip_grid(-m, (tmod.n_j - 1) * PITCH_UM + m, -m, (tmod.n_i - 1) * PITCH_UM + m, OUT_UM_PER_PX)
    stack = []
    for ch in ("bf", "dapi", "cy5"):
        log(f"resample (per-tile model) {ch} -> chip frame {X.shape} at {OUT_UM_PER_PX} µm/px")
        stack.append(np.clip(tmod.render(ch, X, Y), 0, 255).astype(np.uint8))
        tmod.tile_image.cache_clear()
    stack = np.stack(stack)
    np.save(CACHE / "chip_stack.npy", stack)
    tif = OUT / "chip_frame_bf_dapi_cy5.tif"
    tifffile.imwrite(tif, stack, imagej=True, resolution=(1 / OUT_UM_PER_PX, 1 / OUT_UM_PER_PX),
                     metadata={"axes": "CYX", "unit": "um", "Labels": ["BF", "DAPI", "CY5"]})
    json.dump({"um_per_px": OUT_UM_PER_PX, "origin_um": [-m, -m], "model": "per-tile",
               "orientation": tmod.orientation, "manual_adjust": tmod.adjust,
               "note": "pixel (u, v) -> chip (x, y) µm = (u*s - margin, v*s - margin); electrode (0,0) at chip (0,0)."},
              open(OUT / "chip_frame.json", "w"), indent=1)
    log(f"  wrote {tif} {stack.shape}")


def stage_figures_tiles() -> None:
    """Same panels as stage_figures, rendered through the per-tile model, plus before/after residuals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tmod = load_model()
    FIG.mkdir(parents=True, exist_ok=True)

    def norm(im, lo=1, hi=99.7):
        a_, b_ = np.percentile(im[im > 0] if (im > 0).any() else im, [lo, hi])
        return np.clip((im - a_) / (b_ - a_ + 1e-9), 0, 1)

    def merge(dapi, cy5):
        return np.dstack([norm(cy5), norm(cy5) * 0.15 + norm(dapi) * 0.6, norm(dapi)])

    stack = np.load(CACHE / "chip_stack.npy")
    s, m = OUT_UM_PER_PX, OUT_MARGIN_UM
    ext = [-m, -m + stack.shape[2] * s, -m + stack.shape[1] * s, -m]
    ds = 8
    fig, ax = plt.subplots(2, 1, figsize=(12, 7.6), dpi=150)
    ax[0].imshow(norm(stack[0][::ds, ::ds].astype(float)), cmap="gray", extent=ext)
    ax[1].imshow(merge(stack[1][::ds, ::ds].astype(float), stack[2][::ds, ::ds].astype(float)), extent=ext)
    for a_ in ax:
        a_.add_patch(plt.Rectangle((0, 0), (tmod.n_j - 1) * PITCH_UM, (tmod.n_i - 1) * PITCH_UM, fill=False, ec="yellow", lw=0.8))
        a_.set_xlabel("chip x (µm)"); a_.set_ylabel("chip y (µm)")
    ax[0].set_title("Brightfield", fontsize=9)
    ax[1].set_title("DAPI (cyan) + CY5 (magenta)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "01_overview_chip_frame.png"); plt.close(fig)

    zx, zy, zw = 0.45 * (tmod.n_j - 1) * PITCH_UM, 0.5 * (tmod.n_i - 1) * PITCH_UM, 160
    X, Y = chip_grid(zx, zx + zw, zy, zy + zw, 0.2)
    bf, dp, c5 = (tmod.render(c, X, Y) for c in ("bf", "dapi", "cy5"))
    ex = np.arange(np.ceil(zx / PITCH_UM), np.floor((zx + zw) / PITCH_UM) + 1) * PITCH_UM
    ey = np.arange(np.ceil(zy / PITCH_UM), np.floor((zy + zw) / PITCH_UM) + 1) * PITCH_UM
    EX, EY = np.meshgrid(ex, ey)
    zext = [zx, zx + zw, zy + zw, zy]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4), dpi=150)
    ax[0].imshow(norm(bf), cmap="gray", extent=zext); ax[0].set_title("Brightfield + electrode centres", fontsize=9)
    ax[1].imshow(norm(c5), cmap="gray", extent=zext); ax[1].set_title("CY5 + electrode centres", fontsize=9)
    ax[2].imshow(merge(dp, c5), extent=zext); ax[2].set_title("DAPI + CY5 + electrode centres", fontsize=9)
    for a_ in ax:
        a_.plot(EX.ravel(), EY.ravel(), "+", color="red", ms=4, mew=0.6); a_.set_xlabel("chip x (µm)")
    ax[0].set_ylabel("chip y (µm)")
    fig.tight_layout(); fig.savefig(FIG / "02_zoom_electrodes_three_channels.png"); plt.close(fig)

    zw2 = 70
    X, Y = chip_grid(zx, zx + zw2, zy, zy + zw2, 0.2)
    dp_raw = tmod.render("dapi", X, Y, use_offsets=False, adjust={})
    c_raw = tmod.render("cy5", X, Y, use_offsets=False, adjust={})
    dp = tmod.render("dapi", X, Y); c_cor = tmod.render("cy5", X, Y)
    zext = [zx, zx + zw2, zy + zw2, zy]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.6), dpi=150)
    ax[0].imshow(norm(c_raw), cmap="magma", extent=zext)
    ax[0].contour(X, Y, dp_raw, [np.percentile(dp_raw, 97)], colors="cyan", linewidths=0.6)
    ax[0].set_title("CY5 and DAPI as scanned (no channel offsets)", fontsize=9)
    ax[1].imshow(norm(c_cor), cmap="magma", extent=zext)
    ax[1].contour(X, Y, dp, [np.percentile(dp, 97)], colors="cyan", linewidths=0.6)
    ax[1].set_title("CY5 and DAPI with per-tile offsets", fontsize=9)
    for a_ in ax: a_.set_xlabel("chip x (µm)")
    fig.tight_layout(); fig.savefig(FIG / "03_cy5_shift_before_after.png"); plt.close(fig)

    old = np.load(CACHE / "lattice_points.npz")
    lat = json.load(open(CACHE / "lattice.json"))
    old_mag = np.hypot(*old["resid"].T) * lat["um_per_px"]
    ob = electrode_observations(tmod)       # one detection per electrode (its supplying tile)
    gx, gy = tmod.grid_forward(ob["xe"], ob["ye"])
    new_mag = np.hypot(ob["xo"] - gx, ob["yo"] - gy)
    xs, ys = ob["xe"], ob["ye"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), dpi=150, gridspec_kw={"width_ratios": [3, 1]})
    sc = ax[0].scatter(xs, ys, c=new_mag, s=1, cmap="viridis", vmin=0, vmax=2.0)
    ax[0].invert_yaxis(); ax[0].set_aspect("equal"); fig.colorbar(sc, ax=ax[0], fraction=0.02)
    ax[0].set_xlabel("chip x (µm)"); ax[0].set_ylabel("chip y (µm)")
    ax[0].set_title(f"Residual per electrode (µm), each electrode once (n={len(new_mag)})", fontsize=9)
    bins = np.linspace(0, 2.5, 80)
    ax[1].hist(old_mag, bins=bins, color="0.7", label=f"first pass, stitched image (median {np.median(old_mag):.2f})")
    ax[1].hist(new_mag, bins=bins, color="C0", alpha=0.8, label=f"per-tile model (median {np.median(new_mag):.2f})")
    ax[1].set_xlabel("residual (µm)"); ax[1].legend(fontsize=7)
    ax[1].set_title(f"per-tile 95th pct {np.percentile(new_mag, 95):.2f} µm", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "04_registration_residuals.png"); plt.close(fig)
    log(f"figures -> {FIG}")


STAGES = {"crop": stage_crop, "lattice": stage_lattice, "offsets": stage_offsets,
          "tilefit": stage_tilefit, "resample": stage_resample_tiles, "figures": stage_figures_tiles,
          # the first-pass stitched-image versions, kept for comparison
          "resample_stitched": stage_resample, "figures_stitched": stage_figures}
DEFAULT_STAGES = ["crop", "lattice", "offsets", "tilefit", "resample", "figures"]

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    todo = sys.argv[1:] or DEFAULT_STAGES
    for name in todo:
        log(f"== stage {name}")
        STAGES[name]()
