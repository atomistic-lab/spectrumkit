# Copyright (c) 2025 Authors and contributors
# (see the AUTHORS.rst file for the full list of names)
#
# Released under the GNU Public Licence, v3 or any higher version
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the DielectricSpectrum class."""

import sys
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest
from numpy.testing import assert_allclose

from spectrumkit import DielectricSpectrum, calculate_spectrum_from_dipole

sys.path.append(str(Path(__file__).parents[1]))
from data import WATER_TPR_NPT, WATER_TRR_NPT


class TestDielectricSpectrum:
    """Tests for the DielectricSpectrum class."""

    @pytest.fixture
    def ag(self):
        """Import MDA universe."""
        u = mda.Universe(WATER_TPR_NPT, WATER_TRR_NPT)
        return u.atoms

    def test_output_name(self, ag, monkeypatch, tmp_path):
        """Test output name."""
        monkeypatch.chdir(tmp_path)

        ds = DielectricSpectrum(ag)
        ds.run()
        ds.save()
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "dielectric_spectrum_P.dat",
            "dielectric_spectrum_susc.dat",
        ]

    def test_output_name_prefix(self, ag, monkeypatch, tmp_path):
        """Test output name with custom prefix; a rerun must not change it."""
        monkeypatch.chdir(tmp_path)

        ds = DielectricSpectrum(ag, output_prefix="foo")
        ds.run()
        ds.run()
        ds.save()
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "foo_P.dat",
            "foo_susc.dat",
        ]

    def test_save_content(self, ag, monkeypatch, tmp_path):
        """Saved files round-trip and carry the MAICoS header."""
        monkeypatch.chdir(tmp_path)

        ds = DielectricSpectrum(ag, output_prefix="foo")
        ds.run()
        ds.save()

        assert "DielectricSpectrum" in Path("foo_P.dat").read_text(encoding="utf8")
        P = np.loadtxt("foo_P.dat")
        assert P.shape == (ds.n_frames, 5)
        assert_allclose(P[:, 0], np.arange(ds.n_frames) * ds.dt)
        assert_allclose(P[:, 1:4], ds.results.P, rtol=1e-12, atol=1e-12)
        assert_allclose(P[:, 4].mean(), ds.results.V)

        susc = np.loadtxt("foo_susc.dat")
        assert_allclose(susc[:, 0], ds.results.nu)
        assert_allclose(susc[:, 1] + 1j * susc[:, 3], ds.results.susc)
        assert_allclose(susc[:, 2] + 1j * susc[:, 4], ds.results.dsusc)

    def test_output_name_binned(self, ag, monkeypatch, tmp_path):
        """Test output name of binned data."""
        """
        The parameters are not meant to be sensible,
        but just to force the binned output.
        """
        monkeypatch.chdir(tmp_path)

        ds = DielectricSpectrum(ag, bins=5, binafter=0, segs=5)
        ds.run()
        ds.save()
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "dielectric_spectrum_P.dat",
            "dielectric_spectrum_susc.dat",
            "dielectric_spectrum_susc_binned.dat",
        ]

    def test_output(self, ag, monkeypatch, tmp_path):
        """Test output values by comparing with magic numbers."""
        monkeypatch.chdir(tmp_path)

        ds = DielectricSpectrum(ag)
        ds.run()

        V = 1559814.4 / ds.n_frames
        nu = [0.0, 0.5, 1.0]
        susc = [2.7 + 0.0j, 4.3 + 5.660148j, 2.7 + 5.6j]
        dsusc = [0.5 + 0.0j, 0.7 + 0.765955j, 0.5 + 0.9j]

        assert_allclose(ds.results.V, V, rtol=1e-1)
        assert_allclose(ds.results.nu, nu, rtol=1)
        assert_allclose(ds.results.susc, susc, rtol=1e-1)
        assert_allclose(ds.results.dsusc, dsusc, rtol=1e-1)


class TestCalculateSpectrumFromDipole:
    """Tests for the standalone calculate_spectrum_from_dipole function."""

    def test_basic_calculation(self):
        """Test basic spectrum calculation from synthetic dipole data."""
        # Create synthetic dipole data
        n_frames = 100
        dipole_moment = np.random.randn(n_frames, 3) * 10
        dt = 2.0  # ps
        volume = 1000.0  # Ų
        temperature = 300.0  # K

        results = calculate_spectrum_from_dipole(
            dipole_moment=dipole_moment,
            dt=dt,
            volume=volume,
            temperature=temperature,
            segs=5,
            nobin=True,
        )

        # Check that results contain expected keys
        assert "nu" in results
        assert "susc" in results
        assert "dsusc" in results
        assert "t" in results

        # Check shapes and types
        assert isinstance(results["nu"], np.ndarray)
        assert isinstance(results["susc"], np.ndarray)
        assert isinstance(results["dsusc"], np.ndarray)
        assert results["susc"].dtype == complex
        assert results["dsusc"].dtype == complex

    def test_binning_without_unbinned_points(self):
        """Test logarithmic binning when no low-frequency points stay unbinned."""
        rng = np.random.default_rng(0)
        results = calculate_spectrum_from_dipole(
            dipole_moment=rng.standard_normal((1000, 3)),
            dt=1.0,
            volume=1000.0,
            temperature=300.0,
            segs=1,
            bins=5,
            binafter=0,
        )

        # the zero frequency stays on its own, the rest is binned logarithmically
        assert results["nu_binned"][0] == results["nu"][0]
        assert 1 < len(results["nu_binned"]) <= 6

    def test_consistency_with_dielectric_spectrum(self, monkeypatch, tmp_path):
        """Test that standalone function gives same results as class method."""
        monkeypatch.chdir(tmp_path)

        # Load test data
        u = mda.Universe(WATER_TPR_NPT, WATER_TRR_NPT)
        ag = u.atoms

        # Run DielectricSpectrum
        ds = DielectricSpectrum(ag, segs=1, nobin=True)
        ds.run()

        # Use standalone function with extracted dipole data
        results = calculate_spectrum_from_dipole(
            dipole_moment=ds.results.P,
            dt=ds.dt,
            volume=ds.results.V,
            temperature=ds.temperature,
            segs=1,
            nobin=True,
        )

        # Results should be very similar
        assert_allclose(ds.results.nu, results["nu"], rtol=1e-10)
        assert_allclose(ds.results.susc, results["susc"], rtol=1e-10)
        assert_allclose(ds.results.dsusc, results["dsusc"], rtol=1e-10)
