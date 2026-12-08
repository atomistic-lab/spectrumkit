# Copyright (c) 2025 Authors and contributors
# (see the AUTHORS.rst file for the full list of names)
#
# Released under the GNU Public Licence, v3 or any higher version
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the current time series analyses."""

import sys
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest
from numpy.testing import assert_allclose

from spectrumkit.currents import APTCurrent, ChargeCurrent, PolarizabilityCurrent
from spectrumkit.dielectricspectrum import Current, Polarization
from spectrumkit.lib.auxiliary import PerAtomArrayReader

sys.path.append(str(Path(__file__).parents[1]))
from data import WATER_TPR_NPT, WATER_TRR_NPT


def _universe_with_aux(name: str, per_frame: np.ndarray) -> mda.Universe:
    """Water universe with ``per_frame`` (shape ``(n_atoms, ...)``) attached as aux."""
    u = mda.Universe(WATER_TPR_NPT, WATER_TRR_NPT)
    n_frames = u.trajectory.n_frames
    aux = np.broadcast_to(per_frame, (n_frames, *per_frame.shape))
    u.trajectory.add_auxiliary(
        name,
        PerAtomArrayReader(aux, dt=u.trajectory.dt, initial_time=u.trajectory[0].time),
    )
    return u


def _check_file(path: Path, analysis, data: np.ndarray, module_name: str) -> None:
    """Check ``path`` holds t, the flattened ``data`` and V below a maicos header."""
    assert path.exists()
    assert module_name in path.read_text(encoding="utf8").split("\n", 1)[0]
    saved = np.loadtxt(path)
    n_frames = len(data)
    assert saved.shape == (n_frames, 2 + data[0].size)
    assert_allclose(saved[:, 0], analysis.results.t)
    assert_allclose(saved[:, 1:-1], data.reshape(n_frames, -1), rtol=1e-12, atol=1e-12)
    assert_allclose(saved[:, -1], analysis.results.V_tseries)


@pytest.mark.parametrize("cls", [APTCurrent, PolarizabilityCurrent])
def test_missing_auxiliary(cls):
    """Running without the tensor auxiliary raises a helpful error."""
    u = mda.Universe(WATER_TPR_NPT, WATER_TRR_NPT)
    with pytest.raises(ValueError, match="add_auxiliary"):
        cls(u.atoms).run()


def test_per_atom_array_reader_alignment():
    """Aux data at a finer time step gives each frame the coinciding step."""
    u = mda.Universe(WATER_TPR_NPT, WATER_TRR_NPT)
    n_frames, stride = u.trajectory.n_frames, 4
    rng = np.random.default_rng(0)
    data = rng.random((stride * (n_frames - 1) + 1, u.atoms.n_atoms, 3, 3))
    u.trajectory.add_auxiliary(
        "APT",
        PerAtomArrayReader(
            data, dt=u.trajectory.dt / stride, initial_time=u.trajectory[0].time
        ),
    )
    for ts in u.trajectory:
        assert_allclose(ts.aux.APT, data[stride * ts.frame])


def test_per_atom_array_reader_rejects_1d():
    """Per-atom data needs at least a step and an atom axis."""
    with pytest.raises(ValueError, match="n_steps, n_atoms"):
        PerAtomArrayReader(np.zeros(5), dt=1.0)


class TestChargeCurrent:
    """Tests for ChargeCurrent.save."""

    @pytest.fixture
    def ag(self):
        """Import MDA universe."""
        return mda.Universe(WATER_TPR_NPT, WATER_TRR_NPT).atoms

    @pytest.mark.parametrize("prefix", [None, "foo"])
    def test_save(self, ag, prefix, monkeypatch, tmp_path):
        """Saved files have the expected names and round-trip."""
        monkeypatch.chdir(tmp_path)
        kwargs = {} if prefix is None else {"output_prefix": prefix}
        cc = ChargeCurrent(ag, **kwargs).run()
        cc.save()

        prefix = prefix or "charge_current"
        assert_allclose(cc.results.t, np.arange(cc.n_frames) * cc.dt)
        _check_file(Path(f"{prefix}_P_dot.dat"), cc, cc.results.P_dot, "ChargeCurrent")
        _check_file(
            Path(f"{prefix}_P_dot_total.dat"),
            cc,
            cc.results.P_dot_total,
            "ChargeCurrent",
        )

    def test_rerun_keeps_prefix(self, ag, monkeypatch, tmp_path):
        """Running twice must not change the output file names."""
        monkeypatch.chdir(tmp_path)
        cc = ChargeCurrent(ag, output_prefix="foo")
        cc.run()
        cc.run()
        cc.save()
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "foo_P_dot.dat",
            "foo_P_dot_total.dat",
        ]


class TestAPTCurrent:
    """Tests for APTCurrent.save."""

    def test_save(self, monkeypatch, tmp_path):
        """APT = q * 1 reproduces ChargeCurrent, and the files round-trip."""
        monkeypatch.chdir(tmp_path)
        u = mda.Universe(WATER_TPR_NPT, WATER_TRR_NPT)
        apt = u.atoms.charges[:, np.newaxis, np.newaxis] * np.eye(3)
        u = _universe_with_aux("APT", apt)

        apt_current = APTCurrent(u.atoms).run()
        apt_current.save()
        cc = ChargeCurrent(u.atoms).run()
        assert_allclose(apt_current.results.P_dot, cc.results.P_dot, atol=1e-10)

        _check_file(
            Path("apt_current_P_dot.dat"),
            apt_current,
            apt_current.results.P_dot,
            "APTCurrent",
        )
        _check_file(
            Path("apt_current_P_dot_total.dat"),
            apt_current,
            apt_current.results.P_dot_total,
            "APTCurrent",
        )


class TestPolarizabilityCurrent:
    """Tests for PolarizabilityCurrent.save."""

    def test_save(self, monkeypatch, tmp_path):
        """The 3x3 tensor time series are saved flattened and round-trip."""
        monkeypatch.chdir(tmp_path)
        n_atoms = mda.Universe(WATER_TPR_NPT, WATER_TRR_NPT).atoms.n_atoms
        raman = np.random.default_rng(42).normal(size=(n_atoms, 3, 3, 3))
        u = _universe_with_aux("Raman", raman)

        pc = PolarizabilityCurrent(u.atoms, output_prefix="pol").run()
        pc.save()

        _check_file(
            Path("pol_alpha_dot.dat"), pc, pc.results.alpha_dot, "PolarizabilityCurrent"
        )
        _check_file(
            Path("pol_alpha_dot_total.dat"),
            pc,
            pc.results.alpha_dot_total,
            "PolarizabilityCurrent",
        )


@pytest.mark.parametrize(
    ("cls", "prefix", "names"),
    [
        (Polarization, "polarization", ("P", "P_total")),
        (Current, "current", ("J", "J_total")),
    ],
)
def test_dielectricspectrum_timeseries_save(cls, prefix, names, monkeypatch, tmp_path):
    """Polarization and Current save their group and total time series."""
    monkeypatch.chdir(tmp_path)
    analysis = cls(mda.Universe(WATER_TPR_NPT, WATER_TRR_NPT).atoms).run()
    analysis.save()
    for name in names:
        _check_file(
            Path(f"{prefix}_{name}.dat"),
            analysis,
            analysis.results[name],
            cls.__name__,
        )
    # atomgroup is the whole system, so group and total must agree
    assert_allclose(analysis.results[names[0]], analysis.results[names[1]])
