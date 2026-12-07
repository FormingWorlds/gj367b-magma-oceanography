"""Restrict the VAYU evidence table to the surfaces that have a spectrum."""

import csv
from pathlib import Path


def restrict_evidence(src, dst, names):
    """Copy the evidence table, keeping only the bare-rock rows in ``names``.

    Rows of other atmospheres are kept unchanged. Lines are copied verbatim, so
    the numbers keep the precision of the source table.

    Parameters
    ----------
    src : path-like
        VAYU evidence table (``bayes_model_comparison.csv``).
    dst : path-like
        Output table.
    names : iterable of str
        Surface names with a spectrum in ``vayu_surface_spectra.npz``.

    Returns
    -------
    list of str
        Bare-rock surfaces that were dropped.
    """
    names = set(names)
    lines = Path(src).read_text(encoding="utf-8").splitlines(keepends=True)
    header = next(csv.reader(lines[:1]))
    i_surf, i_atm = header.index("surface"), header.index("atmosphere")
    kept, dropped = lines[:1], []
    for line in lines[1:]:
        row = next(csv.reader([line]))
        if row[i_atm] == "bare_rock" and row[i_surf] not in names:
            dropped.append(row[i_surf])
            continue
        kept.append(line)
    Path(dst).write_text("".join(kept), encoding="utf-8")
    return dropped
