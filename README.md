# hdmea-image-registration

Registers microscope tile scans of a MaxWell MaxOne high-density microelectrode array (HD-MEA) chip to the chip's electrode coordinates. Input: one brightfield scan, where the electrode pads are visible, and one or two fluorescence scans (for example Hoechst and βIII-tubulin) of the same culture. Output: all channels resampled into chip coordinates in µm (electrode e sits at x = (e % 220) × 17.5 µm, y = (e // 220) × 17.5 µm, the same as the (x, y) in a recording's mapping), a Fiji-readable stack, and functions to move between electrode numbers, chip µm and image pixels. That lets you overlay recorded activity, such as axon reconstructions, on the stained culture at micrometre accuracy. It was tested on tile scans from a STOmics scanner.

**Origin.** Built to support an analysis comparing axon reconstructions from HD-MEA recordings with immunostained images of the same culture.

![Whole chip in chip coordinates: brightfield on top, DAPI and CY5 below](docs/images/overview.png)

*Whole chip in chip coordinates. Top: brightfield. Bottom: DAPI (cyan) and CY5 (magenta). The yellow box is the 120 × 220 electrode array.*

## How it works

The registration uses imaging inputs only. Each stage is cached under `outputs/cache`.

| Stage | What |
|---|---|
| crop | Crops the array region (from `array_bbox_px` in the config, plus a margin) from each stitched channel, for the first-pass lattice |
| lattice | Finds the electrode grid in brightfield, the only channel where electrodes are visible: electrode-lattice fit on the brightfield pads. Array size (120 × 220) is imposed and the edges checked by electrode-template contrast. |
| offsets | First-pass channel shifts on the stitched image (kept for comparison) |
| tilefit | **Per-tile registration, fit on the raw scanner tiles.** Each electrode's detected centre is corrected for the detector's bias first: the mean electrode image has an oblique-light shadow on two sides, so the matched peak sits ≈(+4.5, −4.25) tile px (~1.1 µm) off the electrode's centre of symmetry, which is measured from the template and applied to every detection. The scanner's stitched TIFF is just tiles pasted at nominal stage steps, so its seam errors are systematic. The fit is joint over all array tiles: one lens-distortion polynomial shared by every tile, one position per tile, and the electrode lattice. Channel-to-channel offsets (DAPI→BF, CY5→DAPI) are measured per tile from nuclei vs cell bodies. |
| resample | Renders BF, DAPI and CY5 in chip µm at 0.5 µm/px and writes a Fiji stack, `outputs/chip_frame_bf_dapi_cy5.tif` (applies `manual_adjust.json` if present) |
| figures | `outputs/figures/01..04_*.png` |
| `src/orientation.py` | Orientation check: spikes MaxLab detected during an AxonTracking scan of the same chip, per electrode, vs Hoechst/βIII-tubulin density, under identity / flip x / flip y / rotate 180 (figure 05). See "Chip orientation". |
| `src/electrode_map.py` | Electrode number or recording (x, y) µm ↔ chip-frame stack px ↔ raw tile px ↔ stitched px, and back to the nearest electrode |

`src/tilemodel.py` holds the model and the renderer (`TileModel.render(channel, X_um, Y_um)`), which the figures and the GUI share.

## Inputs expected

- One stitched TIFF per channel: brightfield (`bf`), and two fluorescence channels (`dapi`, `cy5`; the keys are fixed, the stains can be anything).
- Beside each stitched TIFF, the scanner's raw tiles in `fovs/` (named `..._<row>_<col>_<n>.tiff`, 2656 × 3040 px) and `info.json` with the nominal tile positions (`fovs_pos`).
- Brightfield and DAPI may come from one scan session and CY5 from a separate one; channel offsets are measured per tile, so each channel can be a separate scan.
- Optional, for the orientation check: the `data.raw.h5` of an AxonTracking scan of the same chip.

## Setup

```bash
conda env create -f environment.yml   # once
conda activate hdmea-image-registration
```

Input paths and two per-dataset constants are not in the code. Copy `config.example.json` to `config.json` (untracked, listed in `.gitignore`) and fill it in:

- `image_dir`: the folder of the scanner export.
- `channels`: the stitched TIFF of each channel (`bf`, `dapi`, `cy5`), relative to `image_dir` (absolute paths also work).
- `array_bbox_px`: `[y0, y1, x0, x1]`, a rough box around the electrode array in stitched brightfield pixels (see below).
- `chip_orientation`: one of `rot90`, `rot90_mirror`, `rot270`, `rot270_mirror` (see below).
- `recording` (optional): the AxonTracking `data.raw.h5` that `src/orientation.py` reads.

To keep the file elsewhere, set the environment variable `HDMEA_REG_CONFIG` to its path. Importing the code never needs the file; a stage that needs a key stops with an error naming it and `config.example.json`.

**Estimating `array_bbox_px`.** Make a small thumbnail of the stitched brightfield TIFF (for example, downscale it to about 1000 px wide with PIL or Fiji) and open it. Read off the left, right, top and bottom edges of the electrode array in thumbnail pixels, multiply each by the scale factor (stitched width ÷ thumbnail width), and write them as `[top, bottom, left, right]` = `[y0, y1, x0, x1]`. It only needs to be rough: the crop adds a 1200 px margin, and the lattice fit finds the exact edges. Pilot scan, for scale: thumbnail 1024 × 613 px, array at x 405–655 and y 95–555, about 51 stitched px per thumbnail px, giving `[4858, 28382, 20680, 33445]`. The array's long axis runs along image y in that scan.

**Chip orientation.** The scan is turned relative to the chip. The 120 × 220 grid fixes which axis is long, so the options are a 90° or 270° rotation putting the long axis along chip x, each with or without a mirror. The right option makes the chip frame equal MaxWell's electrode coordinates. `tilefit` records the value in `outputs/cache/tile_model.json`, and the dropdown in the channel-alignment notebook can override it for a trial (stored in `outputs/manual_adjust.json`); `electrode_map` stops if the value in use differs from the config's. To confirm a choice, run `python src/orientation.py` on a recording of the same chip: the right one makes the "identity" candidate win (see below). The pilot scan used `rot270`.

## Run

```bash
python src/align.py                    # crop lattice offsets tilefit resample figures
python src/align.py resample figures   # re-render only (e.g. after a manual tweak)
python src/orientation.py              # optional: orientation check against a recording
```

## Manual tweak GUI

```bash
jupyter lab notebooks/manual_alignment.ipynb
```

Run the cell. You get sliders to pan and zoom, plus shift x/y and rotate for one channel against another. The reference shows magenta, the moving channel green, and aligned structure white. Electrode centres are optional. There are preset landmarks (array centre and corners).

Workflow:

1. Fix a landmark with the shift sliders.
2. Click **pin pivot at view centre**.
3. Go to a far landmark and fix it with rotate.
4. Click **save**, which writes `outputs/manual_adjust.json`.
5. Run `python src/align.py resample figures` to apply the tweak everywhere.

Leave **chip orientation** at your config's `chip_orientation`; the other options are kept only to show the alternatives.

## Electrode-grid tweak tool

```bash
jupyter lab notebooks/electrode_grid_tweak.ipynb
```

Use this tool to move where the **electrodes** sit on the **brightfield** image.

- **What you see:** the brightfield image stays fixed. Crosses mark the electrode centres; yellow crosses belong to the tile being tweaked. Cyan dots are the automatic electrode detections.
- **Scope:** the whole array, or one microscope tile. A tile tweak applies on top of the whole-array tweak.
- **Parameters:** shift x/y (µm), rotation (°), scale x/y (electrode pitch) and shear, about the scope's centre.
- **Live table:** distance from the crosses to the automatic detections (median / 95th percentile, each electrode counted once), automatic vs tweaked, for the array, the tile and the view, plus the worst tiles.
- **save** writes `outputs/electrode_overrides.json` (version + 1; a copy is kept in `outputs/electrode_overrides_history/`). Then run `python src/align.py resample figures`. The chip-frame stack, the figures and `electrode_map` all apply the saved overrides (`ElectrodeImageMap().overrides_version` says which version).
- **reset this scope** / **reset all** clear tweaks; save to keep the reset.
- **Two different tools:** `manual_alignment.ipynb` moves one fluorescence channel against another. This tool moves the electrode grid against brightfield.

## Outputs

All under `outputs/` (not tracked):

- `chip_frame_bf_dapi_cy5.tif`: Fiji stack (axes CYX; labels BF, DAPI, CY5) at 0.5 µm/px; `chip_frame.json` gives the origin (pixel (u, v) → chip (x, y) µm = (u × 0.5 − 40, v × 0.5 − 40)).
- `figures/01..05_*.png`: overview, zoom with electrodes, channel shift before/after, registration residuals, orientation check.
- `cache/`: stage results (`lattice.json`, `tile_model.json`, ...).

![Zoom: brightfield, CY5 and DAPI + CY5 with electrode centres](docs/images/electrodes-three-channels.png)

*Zoom on a 160 µm square of the chip in three channels, with the electrode centres (red +) from the registration. In brightfield each + sits in the middle of its electrode pad.*

## Electrode ↔ image transform

```python
import sys; sys.path.insert(0, "src")
import electrode_map as em
em.electrode_to_xy(7350)                 # -> (1575.0, 577.5) µm, same as the recording's mapping
m = em.ElectrodeImageMap()
m.xy_to_stack_px(1575.0, 577.5)          # -> (row, col) px in outputs/chip_frame_bf_dapi_cy5.tif
m.electrode_to_image(7350, "dapi")       # -> tile (row, col), tile px, stitched px, stack px
em.xy_to_electrode(x_um, y_um)           # -> nearest electrode, distance (µm)
m.stitched_to_xy(sy, sx, "cy5")          # stitched px -> chip µm
```

**Use the raw tiles or the chip-frame stack, not the scanner's stitched TIFF.** Where tiles overlap (~10% at each tile edge), the scanner blends two slightly misaligned tiles. On the pilot scan the stitched image is ghosted there by a median ~4.3 µm, up to ~8 µm (2–4% of points in the round-trip test).

## Tests

```bash
python -m pytest tests/test_config.py tests/test_gui_math.py
python tests/test_electrode_map.py     # round trips; detected electrode centres land on their electrodes (needs outputs/cache)
python tests/test_grid_overrides.py    # grid overrides: forward/inverse, effect on renders (needs outputs/cache)
```

`tests/test_config.py` and `tests/test_gui_math.py` (channel GUI maths) need no data.

## Results on the pilot scan

The pilot was one MaxOne Plus chip scanned in brightfield, Hoechst (the DAPI channel) and βIII-tubulin (the CY5 channel).

- **Grid:** 120 × 220 electrodes; **0.1736 µm/px**.
- **Registration residual (detected electrode centre vs fitted grid):**

  | | Median | 95th percentile |
  |---|---|---|
  | Stitched-image affine (first pass) | 1.16 µm | 1.95 µm |
  | **Per-tile model** (per detection) | **0.41 µm** | **1.24 µm** |

  18.7k electrode detections (an electrode seen in two overlapping tiles counts twice); the residual figure counts each electrode once, from the tile that supplies its pixels. The tile seams are gone.
- **CY5 → DAPI:** about (26.1, −19.9) px = **(4.5, −3.5) µm**, per tile. It is set from each tile's own measurement on 50 of 60 tiles; tile-to-tile spread about 0.1 µm.
- **DAPI → BF:** about (8.1, −4.5) px = **(1.4, −0.8) µm** (38 of 60 tiles measured; the rest use the median).
- **Independent check, the culture-edge curve:** visible in all channels. After correction it agrees across channels to about 0.5–1 µm, about as well as a broad, blurry edge can show. No gross error or rotation.
- **Errors by channel:** brightfield 0.41 µm median / 1.24 µm 95th percentile. This is the in-sample residual of detected electrode centres; they map back onto their electrodes by the same numbers (`tests/test_electrode_map.py`). Hoechst and βIII-tubulin are registered to brightfield to ~1 µm.

![Registration residual per electrode and its distribution](docs/images/registration-residuals.png)

*Residual of each electrode's detected centre against the fitted grid (left, in µm) and its distribution for the first-pass and per-tile fits (right).*

### Orientation check

- **Test:** where do electrodes with spikes sit relative to the culture? 13,377 electrodes recorded, 3,162 above 0.5 Hz.

  | Candidate | Hoechst ρ | Hoechst AUC | βIII-tubulin ρ | βIII-tubulin AUC | Spikes in emptiest 10% |
  |---|---|---|---|---|---|
  | **winner** (now "identity") | **+0.34** | **0.71** | **+0.29** | **0.68** | **1.9%** |
  | flip x | +0.04 | 0.52 | −0.03 | 0.49 | 9.3% |
  | flip y | +0.07 | 0.54 | +0.02 | 0.51 | 8.2% |
  | rotate 180 | −0.02 | 0.49 | −0.09 | 0.44 | 9.2% |

- **The winner holds against a null of randomly shifted placements:** z = 8.2 / 7.0 / 4.3 at 8 / 15 / 40 µm smoothing.
- **The 220 × 120 grid fixes the long axis**, so 90° candidates are impossible.
- **Independent check of the absolute registration:** a ±40 µm shift scan of the spike-vs-Hoechst match peaks at (0, +2.5) µm, one scan step. The peak is broad (smoothing and the 17.5 µm pitch), so this confirms the registration to a few µm; it is not a precision figure.
- **Scan coverage:** the recorded electrodes only cover chip x ≈ 900–2900 µm, so the culture edge is outside the scan and the test relies on the culture's density pattern.

![Orientation check: electrodes with spikes drawn on smoothed Hoechst under each candidate orientation](docs/images/orientation-check.png)

*Electrodes with spikes (> 0.5 Hz) placed on smoothed Hoechst under each candidate orientation. Only the correct one ("identity") puts the active electrodes on the culture.*

### Caveats

1. **Electrodes under the culture edge** (chip x > ~3200 µm on the pilot scan) are partly hidden. Two tiles there (rows 2–3, column 12) have too few detected electrodes and are placed at nominal + the median offset.
2. **One chip, one scan per channel.** Cells may have moved between the recording and the imaging; not assessed beyond the shift scan above.
