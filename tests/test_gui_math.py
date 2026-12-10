import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
import manual_gui as mg  # noqa: E402
import tilemodel as tm  # noqa: E402

# pinning the pivot must not change the transform
X, Y = np.meshgrid(np.linspace(0, 3000, 7), np.linspace(0, 2000, 5))
a = {"dx_um": 3.2, "dy_um": -1.7, "rot_deg": 0.8, "pivot_um": [1000.0, 500.0]}
p, p2 = np.array(a["pivot_um"]), np.array([2500.0, 1500.0])
d = np.array([a["dx_um"], a["dy_um"]])
d2 = p + d - p2 - mg._rot(a["rot_deg"], p - p2)
b = {"dx_um": d2[0], "dy_um": d2[1], "rot_deg": 0.8, "pivot_um": p2.tolist()}
s1, s2 = tm.TileModel.adjust_points(X, Y, a), tm.TileModel.adjust_points(X, Y, b)
err = max(np.abs(s1[0] - s2[0]).max(), np.abs(s1[1] - s2[1]).max())
assert err < 1e-9, err
# +dx shift: the display at x samples the source at x - dx (the image moves +x)
sx, sy = tm.TileModel.adjust_points(np.array([100.0]), np.array([50.0]),
                                    {"dx_um": 5, "dy_um": 0, "rot_deg": 0, "pivot_um": [0, 0]})
assert abs(sx[0] - 95) < 1e-9 and abs(sy[0] - 50) < 1e-9
# rotation keeps the pivot fixed
px_, py_ = tm.TileModel.adjust_points(np.array([1000.0]), np.array([500.0]), {"rot_deg": 1.5, "pivot_um": [1000, 500]})
assert abs(px_[0] - 1000) < 1e-9 and abs(py_[0] - 500) < 1e-9
print("gui math ok")
