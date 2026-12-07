"""Tests of the evidence-table restriction and of the shipped evidence table."""

import csv
from pathlib import Path

import numpy as np
import pytest
from vayu_tables import restrict_evidence

DATA = Path(__file__).resolve().parents[1] / "data"


def test_restrict_evidence_drops_only_bare_rock_without_spectrum(tmp_path):
    """A bare-rock row without a spectrum goes; other rows stay byte for byte."""
    src = tmp_path / "in.csv"
    lines = [
        "surface,atmosphere,logZ\n",
        "pyrite,bare_rock,-9.123456789012345\n",
        "ultramafic,bare_rock,-11.5\n",
        "ultramafic,CO2,-20.0\n",
    ]
    src.write_text("".join(lines), encoding="utf-8")
    dst = tmp_path / "out.csv"
    dropped = restrict_evidence(src, dst, ["pyrite"])
    assert dropped == ["ultramafic"]
    assert dst.read_text(encoding="utf-8") == lines[0] + lines[1] + lines[3]


def test_restrict_evidence_keeps_crlf_and_skips_blank_lines(tmp_path):
    """CRLF line endings survive, a byte-order mark and blank lines do not."""
    src = tmp_path / "in.csv"
    src.write_bytes(
        b"\xef\xbb\xbfsurface,atmosphere\r\npyrite,bare_rock\r\n\r\n"
        b"gabbro,bare_rock\r\nx,CO2\r\n"
    )
    dst = tmp_path / "out.csv"
    dropped = restrict_evidence(src, dst, ["pyrite"])
    assert dropped == ["gabbro"]
    assert dst.read_bytes() == b"surface,atmosphere\r\npyrite,bare_rock\r\nx,CO2\r\n"


@pytest.mark.parametrize(
    ("text", "names", "message"),
    [
        ("", ["pyrite"], "empty"),
        ("name,atmosphere\npyrite,bare_rock\n", ["pyrite"], "surface"),
        ("surface,atmosphere\npyrite,bare_rock\n", ["pyrite", "gabbro"], "gabbro"),
    ],
)
def test_restrict_evidence_refuses_bad_input(tmp_path, text, names, message):
    """An empty table, a missing column or a spectrum without evidence raises."""
    src = tmp_path / "in.csv"
    src.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        restrict_evidence(src, tmp_path / "out.csv", names)


def test_evidence_table_matches_spectra():
    """Every bare-rock surface of the evidence table has a spectrum, and back."""
    names = {str(n) for n in np.load(DATA / "vayu_surface_spectra.npz")["names"]}
    with open(DATA / "bayes_model_comparison.csv", encoding="utf-8") as f:
        bare = {
            r["surface"] for r in csv.DictReader(f) if r["atmosphere"] == "bare_rock"
        }
    assert bare == names


def test_extract_main_restricts_evidence_to_spectra(tmp_path, monkeypatch):
    """The extractor drops the evidence rows of surfaces it wrote no spectrum for."""
    import importlib
    import sys
    import types

    stubs = {
        "plot_emission_miri_surfaces": {},
        "plot_contrast": dict.fromkeys(
            (
                "CONFIG",
                "get_planet_data",
                "get_star_spectrum_path",
                "load_contrast_data",
                "load_model_contrasts",
                "r_earth",
                "r_sun",
            )
        ),
        "src": {"constants": None},
        "src.surface_labels": {"surface_labels": {}},
        "src.utils": dict.fromkeys(
            ("compute_dayside_brightness_temperature", "contrast_ppm", "planck")
        ),
    }
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    # The import edits sys.path and binds the stubs; both are undone at teardown.
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "extract_vayu_obs", None)
    monkeypatch.delitem(sys.modules, "extract_vayu_obs")
    ext = importlib.import_module("extract_vayu_obs")
    src = tmp_path / "out" / ext.PLANET / "bayes_model_comparison.csv"
    src.parent.mkdir(parents=True)
    src.write_text("surface,atmosphere\npyrite,bare_rock\nultramafic,bare_rock\n")
    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ext, "OUT", tmp_path)
    monkeypatch.setattr(ext, "spectra", lambda: ["pyrite"])
    monkeypatch.setattr(ext, "photometry", lambda: calls.append("photometry"))
    ext.main()
    out = (tmp_path / "bayes_model_comparison.csv").read_text()
    assert out == "surface,atmosphere\npyrite,bare_rock\n"
    assert calls == ["photometry"]
