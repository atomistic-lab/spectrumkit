# Copyright (c) 2025 Authors and contributors
# (see the AUTHORS.rst file for the full list of names)
#
# Released under the GNU Public Licence, v3 or any higher version
# SPDX-License-Identifier: GPL-3.0-or-later
"""Module for computing current time series from MD trajectories."""

import MDAnalysis as mda
import numpy as np
from maicos.core import AnalysisBase
from maicos.lib.util import get_compound, render_docs

@render_docs
class ChargeCurrent(AnalysisBase):
    r"""Charge current time series from md trajectory.

    This module, given a molecular dynamics trajectory, produces a time series of the
    current of the atomgroup and the whole system.

    :math:`\mathbf{\dot{P}} = \sum_i q_i \mathbf{v}_i`, where :math:`q_i` and
    :math:`\mathbf{v}_i` are the charge and velocity of atom :math:`i`, respectively.

    Please read and cite Rinne paper...

    Parameters
    ----------
    ${ATOMGROUP_PARAMETER}
    ${BASE_CLASS_PARAMETERS}
    ${TEMPERATURE_PARAMETER}
    ${OUTPUT_PREFIX_PARAMETER}

    Attributes
    ----------
    results

    References
    ----------
    .. footbibliography::

    """

    def __init__(
        self,
        atomgroup: mda.AtomGroup,
        unwrap: bool = False,
        pack: bool = False,
        concfreq: int = 0,
        jitter: float = 0.0,
        output_prefix: str = "",
    ) -> None:
        self._locals = locals()
        wrap_compound = get_compound(atomgroup)
        super().__init__(
            atomgroup,
            unwrap=unwrap,
            pack=pack,
            refgroup=None,
            concfreq=concfreq,
            wrap_compound=wrap_compound,
            jitter=jitter,
        )
        self.output_prefix = output_prefix

    def _prepare(self) -> None:
        if len(self.output_prefix) > 0:
            self.output_prefix += "_"

        self.dt = self._trajectory.dt * self.step
        # TODO(@hejamu): Abstract this away
        self.P_dot = np.zeros((self.n_frames, 3))
        self.P_dot_total = np.zeros((self.n_frames, 3))
        self.V = np.zeros(self.n_frames)

    def _single_frame(self) -> None:
        self._obs.V = self._ts.volume
        self.P_dot[self._frame_index, :] = np.dot(
            self.atomgroup.charges, self.atomgroup.velocities
        )
        self.P_dot_total[self._frame_index, :] = np.dot(
            self._universe.atoms.charges, self._universe.atoms.velocities
        )
        self.V[self._frame_index] = self._ts.volume

    def _conclude(self) -> None:
        self.results.V = self.means.V
        self.results.P_dot = self.P_dot
        self.results.P_dot_total = self.P_dot_total

    @render_docs
    def save(self) -> None:
        """${SAVE_METHOD_DESCRIPTION}"""  # noqa: D415
        np.save(self.output_prefix + "P_dot_tseries.npy", self.results.P_dot)
        np.save(self.output_prefix + "P_dot_total_tseries.npy", self.results.P_dot_total)

@render_docs
class APTCurrent(AnalysisBase):
    r"""Current time series from md trajectory.

    This module, given a molecular dynamics trajectory, produces a time series of the
    current of the atomgroup and the whole system.

    :math:`\mathbf{\dot{P}} = \sum_i Z_i \mathbf{v}_i`, where :math:`Z_i` and
    :math:`\mathbf{v}_i` are the atomic polar tensor and velocity of atom :math:`i`, respectively.

    The APTs must be attached to the trajectory as MDAnalysis auxiliary data named
    ``"APT"`` (``u.trajectory.add_auxiliary("APT", reader)``), whose representative
    value per frame is an array of shape ``(n_atoms, 3, 3)`` over all atoms of the
    universe, with ``Z[i, a, b]`` = :math:`\partial \mu_a / \partial r_{i,b}`.

    Please read and cite Rinne paper...

    Parameters
    ----------
    ${ATOMGROUP_PARAMETER}
    ${BASE_CLASS_PARAMETERS}
    ${TEMPERATURE_PARAMETER}
    ${OUTPUT_PREFIX_PARAMETER}

    Attributes
    ----------
    results

    References
    ----------
    .. footbibliography::

    """

    def __init__(
        self,
        atomgroup: mda.AtomGroup,
        unwrap: bool = False,
        pack: bool = False,
        concfreq: int = 0,
        jitter: float = 0.0,
    ) -> None:
        self._locals = locals()
        wrap_compound = get_compound(atomgroup)
        super().__init__(
            atomgroup,
            unwrap=unwrap,
            pack=pack,
            refgroup=None,
            concfreq=concfreq,
            wrap_compound=wrap_compound,
            jitter=jitter,
        )

    def _prepare(self) -> None:
        if "APT" not in self._trajectory.aux_list:
            raise ValueError(
                "APTCurrent needs the atomic polar tensors as auxiliary data named "
                "'APT' with shape (n_atoms, 3, 3) per frame. Attach them with "
                "`u.trajectory.add_auxiliary('APT', aux_reader)`."
            )
        self.dt = self._trajectory.dt * self.step
        # TODO(@hejamu): Abstract this away
        self.P_dot = np.zeros((self.n_frames, 3))
        self.P_dot_total = np.zeros((self.n_frames, 3))
        self.V = np.zeros(self.n_frames)

    def _single_frame(self) -> None:
        self._obs.V = self._ts.volume
        # APTs of all atoms in the universe, Z[i, a, b] = d mu_a / d r_{i, b}
        apt_all = np.asarray(self._ts.aux.APT)
        apt = apt_all[self.atomgroup.ix]
        self.P_dot[self._frame_index, :] = np.einsum(
            "iab,ib->a", apt, self.atomgroup.velocities
        )
        self.P_dot_total[self._frame_index, :] = np.einsum(
            "iab,ib->a", apt_all, self._universe.atoms.velocities
        )
        self.V[self._frame_index] = self._ts.volume

    def _conclude(self) -> None:
        self.results.V = self.means.V
        self.results.P_dot = self.P_dot
        self.results.P_dot_total = self.P_dot_total

    @render_docs
    def save(self) -> None:
        """${SAVE_METHOD_DESCRIPTION}"""  # noqa: D415

@render_docs
class PolarizabilityCurrent(AnalysisBase):
    r"""Polarizability current time series from md trajectory.

    This module, given a molecular dynamics trajectory, produces a time series of the
    polarizability current of the atomgroup and the whole system.

    :math:`\mathbf{\dot{\alpha_{\alpha, \beta}}} = \sum_i R_{i, \alpha \beta \gamma} \mathbf{v}_{i, \gamma}`, where :math:`R_{i, \alpha \beta \gamma}` and
    :math:`{v}_{i, \gamma}` are the Raman tensor and velocity of atom :math:`i`, respectively.

    The Raman tensors must be attached to the trajectory as MDAnalysis auxiliary data
    named ``"Raman"`` (``u.trajectory.add_auxiliary("Raman", reader)``), whose
    representative value per frame is an array of shape ``(n_atoms, 3, 3, 3)`` over all
    atoms of the universe.

    Please read and cite Rinne paper...

    Parameters
    ----------
    ${ATOMGROUP_PARAMETER}
    ${BASE_CLASS_PARAMETERS}
    ${TEMPERATURE_PARAMETER}
    ${OUTPUT_PREFIX_PARAMETER}

    Attributes
    ----------
    results

    References
    ----------
    .. footbibliography::

    """

    def __init__(
        self,
        atomgroup: mda.AtomGroup,
        unwrap: bool = False,
        pack: bool = False,
        concfreq: int = 0,
        jitter: float = 0.0,
    ) -> None:
        self._locals = locals()
        wrap_compound = get_compound(atomgroup)
        super().__init__(
            atomgroup,
            unwrap=unwrap,
            pack=pack,
            refgroup=None,
            concfreq=concfreq,
            wrap_compound=wrap_compound,
            jitter=jitter,
        )

    def _prepare(self) -> None:
        if "Raman" not in self._trajectory.aux_list:
            raise ValueError(
                "PolarizabilityCurrent needs the Raman tensors as auxiliary data named "
                "'Raman' with shape (n_atoms, 3, 3, 3) per frame. Attach them with "
                "`u.trajectory.add_auxiliary('Raman', aux_reader)`."
            )
        self.dt = self._trajectory.dt * self.step
        # TODO(@hejamu): Abstract this away
        self.alpha_dot = np.zeros((self.n_frames, 3, 3))
        self.alpha_dot_total = np.zeros((self.n_frames, 3, 3))
        self.V = np.zeros(self.n_frames)

    def _single_frame(self) -> None:
        self._obs.V = self._ts.volume
        # Raman tensors of all atoms in the universe, R[i, a, b, g]
        raman_tensor_all = np.asarray(self._ts.aux.Raman)
        raman_tensor = raman_tensor_all[self.atomgroup.ix]
        self.alpha_dot[self._frame_index] = np.einsum(
            "iabg,ig->ab", raman_tensor, self.atomgroup.velocities
        )
        self.alpha_dot_total[self._frame_index] = np.einsum(
            "iabg,ig->ab", raman_tensor_all, self._universe.atoms.velocities
        )
        self.V[self._frame_index] = self._ts.volume

    def _conclude(self) -> None:
        self.results.V = self.means.V
        self.results.alpha_dot = self.alpha_dot
        self.results.alpha_dot_total = self.alpha_dot_total

    @render_docs
    def save(self) -> None:
        """${SAVE_METHOD_DESCRIPTION}"""  # noqa: D415

