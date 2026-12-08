# Copyright (c) 2025 Authors and contributors
# (see the AUTHORS.rst file for the full list of names)
#
# Released under the GNU Public Licence, v3 or any higher version
# SPDX-License-Identifier: GPL-3.0-or-later
"""MDAnalysis auxiliary readers for per-atom data.

:class:`~spectrumkit.currents.APTCurrent` and
:class:`~spectrumkit.currents.PolarizabilityCurrent` read per-atom tensors (atomic
polar tensors, Raman tensors) from the trajectory's auxiliary data.
:class:`PerAtomArrayReader` attaches such tensors from a NumPy array::

    u.trajectory.add_auxiliary("APT", PerAtomArrayReader(Z, dt=0.5e-3))
"""

import numpy as np
from MDAnalysis.auxiliary.base import AuxReader, AuxStep


class PerAtomArrayStep(AuxStep):
    """AuxStep whose data is an array of arbitrary shape, e.g. ``(n_atoms, 3, 3)``."""

    def _select_time(self, key):  # noqa: ARG002 (AuxStep interface)
        raise ValueError("PerAtomArrayReader has no time column; use dt/initial_time.")

    def _select_data(self, key):
        if key is None:
            return self._data
        return self._data[key]

    def _empty_data(self):
        return np.full(self._data.shape, np.nan, dtype=np.float64)


class _ArrayHandle:
    """Truthy wrapper: MDAnalysis evaluates ``not auxdata`` when re-creating readers."""

    def __init__(self, array):
        self.array = array


class PerAtomArrayReader(AuxReader):
    """In-memory auxiliary reader for per-atom data with constant time step.

    Parameters
    ----------
    auxdata : numpy.ndarray or _ArrayHandle
        Array of shape ``(n_steps, n_atoms, ...)``. Step ``k`` has time
        ``initial_time + k * dt``.
    dt, initial_time : float
        Time step and time of the first step in ps.
    **kwargs
        Passed to :class:`~MDAnalysis.auxiliary.base.AuxReader`.
    """

    format = "PERATOMARRAY"
    _Auxstep = PerAtomArrayStep

    def __init__(self, auxdata, **kwargs):
        if isinstance(auxdata, _ArrayHandle):
            auxdata = auxdata.array
        auxdata = np.asarray(auxdata, dtype=np.float64)
        if auxdata.ndim < 2:
            raise ValueError("auxdata must have shape (n_steps, n_atoms, ...).")
        if kwargs.get("time_selector") is not None:
            raise ValueError("PerAtomArrayReader does not support time_selector.")
        self._values = auxdata
        self._auxdata = _ArrayHandle(auxdata)  # used by get_description()
        self._n_steps = len(auxdata)
        super().__init__(**kwargs)

    def _memory_usage(self):
        return self._values.nbytes

    def _read_next_step(self):
        new_step = self.step + 1
        if new_step < self.n_steps:
            self.auxstep._data = self._values[new_step]
            self.auxstep.step = new_step
            return self.auxstep
        self.rewind()
        raise StopIteration

    def _go_to_step(self, i):
        if not 0 <= i < self.n_steps:
            raise ValueError(f"Step index {i} not valid (n_steps {self.n_steps}).")
        self.auxstep.step = i - 1
        self.next()
        return self.auxstep
