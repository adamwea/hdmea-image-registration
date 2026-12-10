"""Orientation check: which flip maps MaxWell electrode coordinates onto the image's chip frame?

Use it to confirm the "chip_orientation" set in the config: with the right value the winner is "identity".

Activity side (a recording of the same chip): the spikes MaxLab detected during an AxonTracking scan, read
from its data.raw.h5. Per electrode: spike rate and spike amplitude, via each configuration's channel ->
electrode mapping. MaxWell coordinates: x = column * 17.5 µm (220 columns), y = row * 17.5 µm (120 rows).

Image side: Hoechst (DAPI) and βIII-tubulin (CY5) density in the chip-frame stack.

The 220 x 120 grid fixes which axis is long, so the candidates are: identity, flip x, flip y, rotate 180.
Each candidate places every electrode on the image; we score how well activity tracks the culture.

Run:  python src/orientation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr, mannwhitneyu

sys.path.insert(0, str(Path(__file__).parent))
import align  # noqa: E402

N_COL, N_ROW, PITCH = 220, 120, 17.5
X_MAX, Y_MAX = (N_COL - 1) * PITCH, (N_ROW - 1) * PITCH
CANDIDATES = {
    "identity": lambda x, y: (x, y),
    "flip x": lambda x, y: (X_MAX - x, y),
    "flip y": lambda x, y: (x, Y_MAX - y),
    "rotate 180": lambda x, y: (X_MAX - x, Y_MAX - y),
}
ACT_CSV = align.CACHE / "electrode_activity.csv"


def electrode_activity() -> np.ndarray:
    """Per electrode: [electrode, x, y, rate_hz, amp_median, n_configs]; cached."""
    if ACT_CSV.exists():
        return np.loadtxt(ACT_CSV, delimiter=",", skiprows=1)
    raw = align.recording_path()   # "recording" in the local config (see config.example.json)
    import h5py
    n_el = N_COL * N_ROW
    count = np.zeros(n_el); dur = np.zeros(n_el); amps = [[] for _ in range(n_el)]
    with h5py.File(raw, "r") as f:
        for name in sorted(f["data_store"]):
            g = f["data_store"][name]
            mp = g["settings/mapping"][:]
            fs = float(g["settings/sampling"][0])
            n_frames = g["groups/routed/frame_nos"].shape[0]
            T = n_frames / fs
            sp = g["spikes"][:]
            ch2el = {int(c): int(e) for c, e in zip(mp["channel"], mp["electrode"]) if e >= 0}
            els = np.array(list(ch2el.values()))
            dur[els] += T
            c_el = np.array([ch2el.get(int(c), -1) for c in sp["channel"]])
            ok = c_el >= 0
            np.add.at(count, c_el[ok], 1)
            for e, a in zip(c_el[ok], np.abs(sp["amplitude"][ok])):
                amps[e].append(a)
            align.log(f"  {name}: {len(els)} electrodes, {T:.1f} s, {ok.sum()} spikes")
    rec = dur > 0
    el = np.nonzero(rec)[0]
    out = np.c_[el, (el % N_COL) * PITCH, (el // N_COL) * PITCH, count[el] / dur[el],
                [np.median(amps[e]) if amps[e] else 0.0 for e in el], np.round(dur[el] / dur[el].min())]
    np.savetxt(ACT_CSV, out, delimiter=",", header="electrode,x_um,y_um,rate_hz,amp_median,n_configs", comments="", fmt="%.4f")
    return out


def density_maps(sigma_um: float = 15.0) -> dict[str, np.ndarray]:
    """Smoothed Hoechst / βIII-tubulin / brightfield-darkness in the chip-frame stack (current frame)."""
    st = np.load(align.CACHE / "chip_stack.npy").astype(np.float32)
    s = align.OUT_UM_PER_PX
    sig = sigma_um / s
    dapi = ndi.gaussian_filter(st[1], sig)
    cy5 = ndi.gaussian_filter(st[2], sig)
    return {"Hoechst": dapi, "bIII-tubulin": cy5}


def sample(img: np.ndarray, x_um: np.ndarray, y_um: np.ndarray) -> np.ndarray:
    s, m = align.OUT_UM_PER_PX, align.OUT_MARGIN_UM
    return ndi.map_coordinates(img, [(y_um + m) / s, (x_um + m) / s], order=1)


def score(act: np.ndarray, maps: dict) -> dict:
    x, y, rate, amp = act[:, 1], act[:, 2], act[:, 3], act[:, 4]
    active = rate > 0.5            # electrodes with a detected unit-like signal
    res = {}
    for name, f in CANDIDATES.items():
        xc, yc = f(x, y)
        r = {}
        for mname, img in maps.items():
            d = sample(img, xc, yc)
            rho = spearmanr(np.log10(rate + 0.01), d).correlation
            # AUC: do active electrodes sit on denser culture than silent ones?
            u = mannwhitneyu(d[active], d[~active]).statistic / (active.sum() * (~active).sum())
            r[mname] = {"spearman_rate": float(rho), "auc_active": float(u)}
        # cell-free zone (lowest-decile Hoechst): share of total spikes there
        dmap = sample(maps["Hoechst"], xc, yc)
        empty = dmap < np.percentile(sample(maps["Hoechst"], x, y), 10)
        r["spike_share_in_emptiest_decile"] = float(rate[empty].sum() / rate.sum())
        res[name] = r
    return res


def figure(act: np.ndarray, maps: dict, res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y, rate = act[:, 1], act[:, 2], act[:, 3]
    st = np.load(align.CACHE / "chip_stack.npy")
    s, m = align.OUT_UM_PER_PX, align.OUT_MARGIN_UM
    dapi = maps["Hoechst"][::8, ::8]
    ext = [-m, -m + st.shape[2] * s, -m + st.shape[1] * s, -m]
    fig, axs = plt.subplots(2, 2, figsize=(14, 8.4), dpi=130)
    lo, hi = np.percentile(dapi, [2, 99.5])
    for ax, (name, f) in zip(axs.flat, CANDIDATES.items()):
        ax.imshow(np.clip((dapi - lo) / (hi - lo), 0, 1), cmap="gray", extent=ext)
        xc, yc = f(x, y)
        sel = rate > 0.5
        sc = ax.scatter(xc[sel], yc[sel], c=np.log10(rate[sel]), s=2, cmap="autumn", vmin=-0.3, vmax=1.5)
        r = res[name]
        ax.set_title(f"{name}: ρ Hoechst {r['Hoechst']['spearman_rate']:+.2f}, AUC {r['Hoechst']['auc_active']:.2f};"
                     f" spikes in emptiest decile {100 * r['spike_share_in_emptiest_decile']:.1f}%", fontsize=9)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_xlabel("chip x (µm)"); ax.set_ylabel("chip y (µm)")
    fig.colorbar(sc, ax=axs, fraction=0.015, label="log10 spike rate (Hz)")
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    align.log("orientation: per-electrode activity")
    act = electrode_activity()
    align.log(f"  {len(act)} electrodes recorded; {int((act[:, 3] > 0.5).sum())} with rate > 0.5 Hz")
    maps = density_maps()
    res = score(act, maps)
    for name, r in res.items():
        align.log(f"  {name:11s} Hoechst ρ {r['Hoechst']['spearman_rate']:+.3f} AUC {r['Hoechst']['auc_active']:.3f} |"
                  f" βIII ρ {r['bIII-tubulin']['spearman_rate']:+.3f} AUC {r['bIII-tubulin']['auc_active']:.3f} |"
                  f" spikes in emptiest decile {100 * r['spike_share_in_emptiest_decile']:.1f}%")
    json.dump(res, open(align.CACHE / "orientation_scores.json", "w"), indent=1)
    figure(act, maps, res, align.FIG / "05_orientation_check.png")


if __name__ == "__main__":
    main()
