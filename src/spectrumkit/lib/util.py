# Copyright (c) 2025 Authors and contributors
# (see the AUTHORS.rst file for the full list of names)
#
# Released under the GNU Public Licence, v3 or any higher version
# SPDX-License-Identifier: GPL-3.0-or-later
"""Small helper and utilities functions that don't fit anywhere else."""

import numpy as np
from maicos.core import AnalysisBase

_COMPONENTS = ("x", "y", "z")


def save_timeseries(
    analysis: AnalysisBase,
    fname: str,
    t: np.ndarray,
    data: np.ndarray,
    volume: np.ndarray,
    label: str,
    unit: str,
) -> None:
    """Save a per-frame vector or tensor time series with ``analysis.savetxt``.

    The file holds one row per frame, with the columns time, the components of
    ``data`` and volume, below the standard MAICoS header.

    Parameters
    ----------
    analysis : maicos.core.AnalysisBase
        Analysis whose :meth:`~maicos.core.AnalysisBase.savetxt` writes the file.
    fname : str
        Output file name. A ``.dat`` extension is appended if missing.
    t : numpy.ndarray
        Time of each frame in ps, shape ``(n_frames,)``.
    data : numpy.ndarray
        Time series of shape ``(n_frames, 3)`` (vector) or ``(n_frames, 3, 3)``
        (tensor). Tensors are flattened row-major to ``xx, xy, ..., zz``.
    volume : numpy.ndarray
        Volume of each frame in Å³, shape ``(n_frames,)``.
    label : str
        Symbol of the quantity, used in the column names.
    unit : str
        Unit of the quantity, used in the column names.
    """
    n_frames = len(data)
    if data.shape[1:] == (3,):
        names = list(_COMPONENTS)
    elif data.shape[1:] == (3, 3):
        names = [a + b for a in _COMPONENTS for b in _COMPONENTS]
    else:
        raise ValueError(f"Cannot save data of shape {data.shape}.")
    if len(t) != n_frames or len(volume) != n_frames:
        raise ValueError(
            f"t ({len(t)}), data ({n_frames}) and volume ({len(volume)}) must have "
            "the same number of frames."
        )

    columns = ["t [ps]"]
    columns += [f"{label}_{name} [{unit}]" for name in names]
    columns.append("V [Å³]")

    outdata = np.hstack(
        [
            np.asarray(t)[:, np.newaxis],
            data.reshape(n_frames, -1),
            np.asarray(volume)[:, np.newaxis],
        ]
    )
    analysis.savetxt(fname, outdata, columns=columns)


def bin(a: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Average array values in bins for easier plotting.

    Parameters
    ----------
    a : numpy.ndarray
        The input array to be averaged.
    bins : numpy.ndarray
        The array containing the indices where each bin begins.

    Returns
    -------
    numpy.ndarray
        The averaged array values.

    Notes
    -----
    The "bins" array should contain the INDEX (integer) where each bin begins.

    """
    if np.iscomplexobj(a):
        avg = np.zeros(len(bins), dtype=complex)  # average of data
    else:
        avg = np.zeros(len(bins))

    count = np.zeros(len(bins), dtype=int)
    ic = -1

    for i in range(len(a)):
        if i in bins:
            ic += 1  # index for new average
        avg[ic] += a[i]
        count[ic] += 1

    return avg / count
