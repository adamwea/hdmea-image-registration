"""Round trips and a real-data check for src/electrode_map.py (needs outputs/cache from align.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import electrode_map as em  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    e = rng.integers(0, 26400, 400)
    x, y = em.electrode_to_xy(e)
    assert np.array_equal(em.xy_to_electrode(x, y)[0], e)
    assert em.electrode_to_xy(7350) == (1575.0, 577.5)  # electrode 7350 sits at (1575, 577.5) µm in a recording's mapping

    m = em.ElectrodeImageMap()
    r, c = m.xy_to_stack_px(x, y)
    xb, yb = m.stack_px_to_xy(r, c)
    assert np.allclose(xb, x) and np.allclose(yb, y)

    for ch in ("bf", "dapi", "cy5"):
        img = m.xy_to_image(x, y, ch)
        xs, ys = m.stitched_to_xy(img["stitched_px"][:, 0], img["stitched_px"][:, 1], ch)
        err = np.hypot(xs - x, ys - y)
        # Exact outside tile overlaps. In overlaps the scanner BLENDS two tiles (no tile owns the pixel), so the
        # stitched image is ghosted there by the inter-tile mismatch; the round trip shows that mismatch.
        bad = err > 0.01
        print(f"{ch}: stitched round trip exact for {100 * (1 - bad.mean()):.0f}% of points;"
              f" in overlaps median {np.median(err[bad]) if bad.any() else 0:.2f} µm, max {err.max():.2f} µm")
        assert np.median(err) < 0.01

    # real data: electrode centres found in brightfield tiles must land on their electrode centres
    tp = np.load(em.align.CACHE / "tile_points.npz")
    keep = tp["keep"]
    tm = m.tm
    d = []
    for k in np.unique(tp["k"][keep]):
        if k in tm.weak_k:      # placed without a fit; checked separately (uncertain flag)
            continue
        sel = keep & (tp["k"] == k)
        py, px = tm.tile_to_stage(tp["u"][sel, 0], tp["u"][sel, 1], k)
        i, j = tm.stage_to_index(py, px)
        xx, yy = tm.index_to_chip(i, j)
        el, dist = em.xy_to_electrode(xx, yy)
        xi, yi = tm.index_to_chip(tp["ij"][sel, 0], tp["ij"][sel, 1])
        assert np.array_equal(el, em.xy_to_electrode(xi, yi)[0])
        d.append(dist)
    d = np.concatenate(d)
    print(f"electrode centres found -> electrode: {len(d)} detections, distance median {np.median(d):.3f} µm, 95th {np.percentile(d, 95):.3f} µm")
    assert np.median(d) < 0.6
    print("electrode_map ok")


if __name__ == "__main__":
    main()
