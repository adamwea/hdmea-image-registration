"""Input paths and per-dataset constants come from a local config file (see config.example.json), not from the source."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import align  # noqa: E402


def _write(path: Path, cfg: dict) -> Path:
    path.write_text(json.dumps(cfg))
    return path


def test_import_without_config_does_not_raise(tmp_path):
    """A fresh interpreter importing align (and orientation) with a missing config must not fail."""
    env = dict(os.environ, HDMEA_REG_CONFIG=str(tmp_path / "missing.json"))
    code = f"import sys; sys.path.insert(0, {str(SRC)!r}); import align, orientation"
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_channel_paths_resolve_relative_to_image_dir(tmp_path, monkeypatch):
    img = tmp_path / "export"
    cfg = _write(tmp_path / "cfg.json", {
        "image_dir": str(img),
        "channels": {"bf": "a/bf.tiff", "dapi": "b/dapi.tiff", "cy5": str(tmp_path / "abs" / "cy5.tiff")},
    })
    monkeypatch.setenv("HDMEA_REG_CONFIG", str(cfg))
    assert align.CHANNELS["bf"] == img / "a" / "bf.tiff"
    assert align.CHANNELS["dapi"] == img / "b" / "dapi.tiff"
    assert align.CHANNELS["cy5"] == tmp_path / "abs" / "cy5.tiff"  # absolute paths are kept
    assert dict(align.CHANNELS) == align.channel_paths()
    assert align.image_dir() == img


def test_stage_needing_images_without_config_names_the_example(tmp_path, monkeypatch):
    monkeypatch.setenv("HDMEA_REG_CONFIG", str(tmp_path / "missing.json"))
    monkeypatch.setattr(align, "CACHE", tmp_path / "cache")
    with pytest.raises(Exception) as e:
        align.stage_crop()
    assert "config.example.json" in str(e.value)


def test_orientation_recording_from_config(tmp_path, monkeypatch):
    import orientation
    rec = tmp_path / "rec" / "data.raw.h5"
    cfg = _write(tmp_path / "cfg.json", {"image_dir": str(tmp_path), "channels": {}, "recording": str(rec)})
    monkeypatch.setenv("HDMEA_REG_CONFIG", str(cfg))
    assert align.recording_path() == rec
    # without a "recording" key the spike table cannot be built: clear error, no traceback into h5py
    _write(cfg, {"image_dir": str(tmp_path), "channels": {}})
    monkeypatch.setattr(orientation, "ACT_CSV", tmp_path / "no_cache.csv")
    with pytest.raises(Exception) as e:
        orientation.electrode_activity()
    assert "config.example.json" in str(e.value)


def test_missing_array_bbox_fails_only_when_the_crop_stage_needs_it(tmp_path, monkeypatch):
    """Importing never needs the box; the crop stage does, and the error names the key."""
    cfg = _write(tmp_path / "cfg.json", {
        "image_dir": str(tmp_path), "channels": {"bf": "a.tiff", "dapi": "b.tiff", "cy5": "c.tiff"},
        "chip_orientation": "rot270"})
    monkeypatch.setenv("HDMEA_REG_CONFIG", str(cfg))
    assert align.channel_paths()["bf"] == tmp_path / "a.tiff"   # other keys still resolve
    monkeypatch.setattr(align, "CACHE", tmp_path / "cache")
    with pytest.raises(align.ConfigError) as e:
        align.stage_crop()
    assert "array_bbox_px" in str(e.value) and "config.example.json" in str(e.value)
    # a fresh interpreter still imports without touching the file
    code = f"import sys; sys.path.insert(0, {str(SRC)!r}); import align, tilemodel, electrode_map"
    r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, HDMEA_REG_CONFIG=str(cfg)),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_array_bbox_and_orientation_values(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg.json"
    monkeypatch.setenv("HDMEA_REG_CONFIG", str(cfg))
    _write(cfg, {"array_bbox_px": [10, 200, 30, 400], "chip_orientation": "rot90_mirror"})
    assert align.array_bbox_px() == (10, 200, 30, 400)
    assert align.crop_box() == (10 - align.CROP_MARGIN, 200 + align.CROP_MARGIN,
                                30 - align.CROP_MARGIN, 400 + align.CROP_MARGIN)
    assert align.chip_orientation() == "rot90_mirror"
    _write(cfg, {"array_bbox_px": [10, 200, 30], "chip_orientation": "sideways"})
    with pytest.raises(align.ConfigError):
        align.array_bbox_px()
    with pytest.raises(align.ConfigError):
        align.chip_orientation()
    _write(cfg, {})
    with pytest.raises(align.ConfigError):
        align.chip_orientation()
