"""Smoke tests: each figure script writes its PDF into a folder that does not exist yet."""

import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")


def test_fig01_main_writes_into_a_new_folder(tmp_path, monkeypatch):
    import plot_fig01_mineralogy as fig01

    out = tmp_path / "new" / "fig01.pdf"
    monkeypatch.setattr(sys, "argv", ["plot_fig01_mineralogy.py", "--out", str(out)])
    fig01.main()
    assert out.stat().st_size > 0


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([(0.0, 300.0, "Harzburgite"), (0.1, 300.0, "Dunite")], "unknown rock types"),
        ([(0.0, 300.0, "Harzburgite"), (0.1, 400.0, "Norite")], "misses"),
    ],
)
def test_fig01_refuses_a_broken_grid(rows, message):
    import plot_fig01_mineralogy as fig01

    df = pd.DataFrame(rows, columns=["f_bas", "T", "Rock type"])
    df["Olivine"] = 50.0
    with pytest.raises(ValueError, match=message):
        fig01.build_figure(df)


def test_fig02_main_writes_into_a_new_folder(tmp_path):
    import plot_fig02_annulus as fig02

    out = tmp_path / "new" / "fig02.pdf"
    fig02.main("light", out)
    assert out.stat().st_size > 0


def test_fig12_main_writes_into_a_new_folder(tmp_path):
    import plot_fig12_redistribution as fig12

    out = tmp_path / "new" / "fig12.pdf"
    fig12.main(out)
    assert out.stat().st_size > 0


def test_overview_save_writes_into_a_new_folder(tmp_path):
    import matplotlib.pyplot as plt
    import plot_overview_figures as pof

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    out = tmp_path / "new" / "fig.pdf"
    pof.save(fig, out)
    assert out.stat().st_size > 0


def test_flux_figure_labels_use_negative_exponent(tmp_path, monkeypatch):
    """The heat flux axes of Fig. 5 give the unit as mW m^-2."""
    import plot_overview_figures as pof

    labels = []
    save = pof.save

    def keep_labels(fig, out, dpi=None):
        labels.extend(ax.get_ylabel() for ax in fig.axes if ax.get_ylabel())
        save(fig, out, dpi=dpi)

    monkeypatch.setattr(pof, "save", keep_labels)
    pof.flux_figure(tmp_path / "fig_flux.pdf")
    assert (tmp_path / "fig_flux.pdf").stat().st_size > 0
    flux = [s for s in labels if "heat flux" in s]
    assert flux == [
        "Dayside heat flux (mW m$^{-2}$)",
        "Nightside heat flux (mW m$^{-2}$)",
    ]


@pytest.mark.parametrize(
    ("module", "prefix"),
    [("plot_obs_figures", "fig_obs_"), ("plot_overview_figures", "fig_")],
)
def test_cli_without_names_draws_every_figure(module, prefix, tmp_path, monkeypatch):
    """With no figure name the command line draws all figures; a name draws one."""
    import importlib

    mod = importlib.import_module(module)
    drawn = []
    fake = {name: (lambda out: drawn.append(out.name)) for name in mod.FIGURES}
    monkeypatch.setattr(mod, "FIGURES", fake)
    mod.cli(["--out-dir", str(tmp_path)])
    assert drawn == [f"{prefix}{name}.pdf" for name in sorted(fake)]
    drawn.clear()
    first = sorted(fake)[0]
    mod.cli([first, "--out-dir", str(tmp_path)])
    assert drawn == [f"{prefix}{first}.pdf"]


@pytest.fixture
def saved_figures(monkeypatch):
    """Record every figure saved through Figure.savefig, after its layout is final."""
    from matplotlib.figure import Figure

    figures = []
    savefig = Figure.savefig

    def keep(fig, *args, **kwargs):
        figures.append(fig)
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", keep)
    return figures


def _axes_with_text(fig, text):
    return [ax for ax in fig.axes if any(t.get_text() == text for t in ax.texts)]


def test_fig02_marks_the_cold_start_row(tmp_path, saved_figures):
    """The cold-start heading sits between the last paired row and the cold-start row."""
    import plot_fig02_annulus as fig02

    fig02.main("light", tmp_path / "fig02.pdf")
    (fig,) = saved_figures
    (heading,) = _axes_with_text(fig, "Cold starts")
    box = heading.get_position()
    below = [
        fig02.MODEL_NAMES[r]
        for r, (row, _) in fig02.SLOTS.items()
        if row == fig02.COLD_ROW
    ]
    assert sorted(below) == ["CN+", "CN-thick"]
    for name in below:
        assert all(
            ax.get_position().y1 <= box.y0 + 1e-6 for ax in _axes_with_text(fig, name)
        )
    for name in ("HL+", "CL+"):
        assert all(
            ax.get_position().y0 >= box.y1 - 1e-6 for ax in _axes_with_text(fig, name)
        )
    bars = sorted(
        (ax for ax in fig.axes if getattr(ax, "_colorbar", None)),
        key=lambda a: a.get_position().x0,
    )
    assert [ax._colorbar.extend for ax in bars] == ["max", "neither", "neither"]


def test_fig02_temperature_exceeds_the_colour_limit():
    """The extend arrow is needed: one plotted run is hotter than the colour scale."""
    import plot_fig02_annulus as fig02

    data = np.load(fig02.DATA_DIR / "stagyy_fig02_annulus.npz")
    t_max = {r: float(data[f"run{r}_T"].max()) for r in fig02.SLOTS}
    assert max(t_max.values()) > fig02.PANELS[0][3].vmax
    assert max(t_max, key=t_max.get) == 4


def test_fig09_tick_labels_per_column(tmp_path, saved_figures):
    """Panel c shows pressures only; panel d adds the Koll f values; the top row shows none."""
    import plot_obs_figures as obs
    from plot_fig12_redistribution import PRESSURE_LABELS

    obs.photometry_figure(tmp_path / "fig.pdf")
    (fig,) = saved_figures
    fig.canvas.draw()
    a, b, c, d = fig.axes[:4]
    texts = lambda ax: [t.get_text() for t in ax.get_xticklabels() if t.get_visible()]  # noqa: E731
    assert texts(c) == list(PRESSURE_LABELS)
    assert texts(d) == ["0.01\n2/3", "0.1\n2/3", "1\n9/16", "10\n17/48", "100\n1/4"]
    assert not any(t.get_visible() and t.get_text() for t in a.get_xticklabels())
    assert [float(s) for s in PRESSURE_LABELS] == [v for _, v, _ in obs.KOLL]


def test_fig07_uses_american_sulfate(tmp_path, saved_figures):
    """The surface labels say sulfate, and every label override names a known surface."""
    import plot_obs_figures as obs

    names = {str(n) for n in np.load(obs.DATA / "vayu_surface_spectra.npz")["names"]}
    assert set(obs.SURFACE_LABELS) <= names
    obs.surfaces_figure(tmp_path / "fig.pdf")
    (fig,) = saved_figures
    labels = [t.get_text() for ax in fig.axes for t in ax.get_yticklabels()]
    assert "Magnesium sulfate" in labels
    assert not any("sulphate" in s for s in labels)


def test_fluxes_energy_check_ratios(capsys):
    """The energy check prints a lost/supplied ratio of about 390 (HL) and 50 (CE)."""
    import re

    import manuscript_numbers as mn

    mn.fluxes()
    ratios = dict(
        re.findall(
            r"(\w+): time-weighted F_top .*lost/supplied (\d+)", capsys.readouterr().out
        )
    )
    assert ratios.keys() == {"HL", "CE"}
    assert 350 < int(ratios["HL"]) < 430
    assert 40 < int(ratios["CE"]) < 60
