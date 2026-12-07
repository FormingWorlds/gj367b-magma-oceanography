"""Restrict the VAYU evidence table to the surfaces that have a spectrum."""

import csv


def restrict_evidence(src, dst, names):
    """Copy the evidence table, keeping only the bare-rock rows in ``names``.

    Rows of other atmospheres are kept unchanged and blank lines are left out.
    Lines are copied verbatim, line endings included, so the numbers keep the
    precision of the source table.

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

    Raises
    ------
    ValueError
        If the table is empty, lacks the ``surface`` or ``atmosphere`` column,
        or has no bare-rock row for one of ``names``.
    """
    names = set(names)
    with open(src, encoding="utf-8-sig", newline="") as f:
        lines = f.readlines()
    if not lines:
        raise ValueError(f"{src} is empty")
    header = next(csv.reader(lines[:1]))
    i_surf, i_atm = header.index("surface"), header.index("atmosphere")
    kept, dropped, found = lines[:1], [], set()
    for line in lines[1:]:
        row = next(csv.reader([line]), [])
        if not row:
            continue
        if row[i_atm] == "bare_rock":
            if row[i_surf] not in names:
                dropped.append(row[i_surf])
                continue
            found.add(row[i_surf])
        kept.append(line)
    if names - found:
        raise ValueError(f"no evidence row for the spectra {sorted(names - found)}")
    with open(dst, "w", encoding="utf-8", newline="") as f:
        f.write("".join(kept))
    return dropped
