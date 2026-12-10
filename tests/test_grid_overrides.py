"""Electrode-grid overrides: forward/inverse consistency, effect on renders and on electrode_map."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import align  # noqa: E402
import tilemodel  # noqa: E402


def main():
    tm = align.load_model()
    assert tm.overrides_version == 0 or align.OVERRIDES_JSON.exists()
    ov = {"global": {"dx_um": 2.0, "dy_um": -1.5, "rot_deg": 0.05, "scale_x": 1.001, "scale_y": 0.999, "shear": 0.0005},
          "tiles": {",".join(map(str, tm.tiles[30])): {"dx_um": -0.8, "rot_deg": -0.1, "scale_y": 1.002}}}
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 3832.5, 3000), rng.uniform(0, 2082.5, 3000)
    gx, gy = tm.grid_forward(x, y, ov)
    bx, by = tm.grid_inverse(gx, gy, ov)
    err = np.hypot(bx - x, by - y)
    # exact except right at a tile-ownership boundary moved by the tile tweak
    assert np.median(err) < 1e-9 and (err > 1e-6).mean() < 0.01, (np.median(err), (err > 1e-6).mean())
    # identity overrides change nothing
    ix, iy = tm.grid_forward(x, y, tilemodel.empty_overrides())
    assert np.allclose(ix, x) and np.allclose(iy, y)
    # a +3 µm x shift of the electrodes moves the electrode-frame render's content by -3 µm
    X, Y = np.meshgrid(np.arange(1800, 1900, 0.25), np.arange(1000, 1100, 0.25))
    a = tm.render("bf", X, Y, use_grid=False)
    b = tm.render("bf", X, Y, grid_ov={"global": {"dx_um": 3.0}})
    b_expected = tm.render("bf", X + 3.0, Y, use_grid=False)
    assert np.allclose(b, b_expected, atol=1e-3)
    assert not np.allclose(a, b)
    print("grid overrides ok; inverse exact on", f"{100 * (err <= 1e-6).mean():.1f}% of points")


if __name__ == "__main__":
    main()
