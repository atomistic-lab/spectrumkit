"""Test ``APTCurrent`` and ``ChargeCurrent`` on the i-PI water-trimer test data.

The Born effective charges (atomic polar tensors, APTs) are attached to the
trajectory as MDAnalysis auxiliary data through a small in-memory AuxReader for
per-atom arrays, :class:`PerAtomArrayReader`.

Data: ``testdata/spectrumkit_test/data`` (i-PI NVT, 0.5 fs, 80001 steps). Positions are
written every 4th step, velocities and BECs every step. Usage::

    python developer/apt_current_testdata.py [path/to/data]
"""

import sys
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis.auxiliary.base import AuxReader, AuxStep
from MDAnalysis.coordinates.memory import MemoryReader
from scipy import constants
from scipy.signal import find_peaks

from spectrumkit import calculate_spectrum_from_current
from spectrumkit.currents import APTCurrent, ChargeCurrent

L = 24.22382  # i-PI box edge (A); cluster is isolated, V only scales chi
MD_DT = 0.0005  # ps, MD time step (velocities and BECs written every step)
STRIDE = 4  # positions were written every 4th step
DT = MD_DT * STRIDE  # ps between trajectory frames
START = 2500  # frame at 5 ps, discarded as equilibration (as in the notebook)
SEGS = 20
THZ2CM = 1e12 / (constants.c * 100)  # THz -> cm^-1
SPCE = {"O": -0.8476, "H": 0.4238}

# ASE time unit is A * sqrt(amu / eV); ASE velocity unit -> A/ps
ASE_TIME_IN_PS = 1e-10 * np.sqrt(constants.atomic_mass / constants.e) * 1e12
ASE_VEL_TO_A_PER_PS = 1.0 / ASE_TIME_IN_PS


# --------------------------------------------------------------------------------------
# Auxiliary reader for per-atom arrays
# --------------------------------------------------------------------------------------
class PerAtomArrayStep(AuxStep):
    """AuxStep whose data is an array of arbitrary shape, e.g. ``(n_atoms, 3, 3)``."""

    def _select_time(self, key):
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


# --------------------------------------------------------------------------------------
# Reading i-PI extxyz output
# --------------------------------------------------------------------------------------
def read_ipi_extxyz(path: Path, cols=(4, 5, 6)) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(names, data)``; data has shape ``(n_frames, n_atoms, len(cols))``."""
    lines = path.read_text().splitlines()
    n_atoms = int(lines[0])
    block = n_atoms + 2
    if len(lines) % block:
        raise ValueError(f"{path}: {len(lines)} lines is not a multiple of {block}.")
    atom_lines = [ln for i, ln in enumerate(lines) if i % block >= 2]
    names = np.array([ln.split(maxsplit=1)[0] for ln in atom_lines[:n_atoms]])
    data = np.loadtxt(atom_lines, usecols=cols).reshape(-1, n_atoms, len(cols))
    return names, data


def fresh_copy(u: mda.Universe) -> mda.Universe:
    """Same topology, positions, velocities and box, but without auxiliaries."""
    traj = u.trajectory
    return mda.Universe(
        u._topology,
        traj.timeseries(order="fac"),
        format=MemoryReader,
        velocities=traj.velocity_array.copy(),
        dimensions=traj.dimensions_array.copy(),
        dt=traj.dt,
    )


def build_universe(datadir: Path) -> tuple[mda.Universe, np.ndarray, np.ndarray, float]:
    """Universe (stride 4) with velocities and APTs (full resolution) as auxiliary."""
    _, v_full = read_ipi_extxyz(datadir / "ipi.velocities_0.extxyz")
    v_full *= ASE_VEL_TO_A_PER_PS
    # bec{b}, column a -> Z[i, a, b]
    Z_full = np.stack(
        [read_ipi_extxyz(datadir / f"ipi.bec{b}_0.extxyz")[1] for b in "xyz"], axis=-1
    )
    if Z_full.shape[0] != v_full.shape[0]:
        raise ValueError("BEC and velocity files have different numbers of frames.")

    u = mda.Universe(datadir / "ipi.positions_0.extxyz", format="XYZ")
    n_frames = u.trajectory.n_frames
    v = v_full[::STRIDE]
    if len(v) != n_frames:
        raise ValueError(f"{len(v)} velocity frames at stride {STRIDE} vs {n_frames}.")
    u.add_TopologyAttr("charges", [SPCE[n] for n in u.atoms.names])
    u.load_new(
        u.trajectory.timeseries(order="fac"),
        format=MemoryReader,
        velocities=v,
        dimensions=[L, L, L, 90, 90, 90],
        dt=DT,
    )
    # APTs at full MD resolution; MDAnalysis picks the step closest to each frame
    u.trajectory.add_auxiliary(
        "APT", PerAtomArrayReader(Z_full, dt=MD_DT, initial_time=0.0)
    )
    T = np.loadtxt(datadir / "ipi.properties.out", usecols=5)[STRIDE * START :].mean()
    return u, Z_full, v_full, T


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    datadir = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "testdata/spectrumkit_test/data"
    u, Z_full, v_full, T = build_universe(datadir)
    n_frames = u.trajectory.n_frames
    print(f"{u}: {n_frames} frames, dt = {u.trajectory.dt} ps, <T> = {T:.1f} K")
    print(f"APT aux: {len(Z_full)} steps, dt = {MD_DT} ps")

    # 4. aux alignment: each frame gets the BEC of the coinciding MD step
    rng = np.random.default_rng(0)
    for f in [0, 1, n_frames - 1, *rng.integers(0, n_frames, 5)]:
        ts = u.trajectory[f]
        np.testing.assert_array_equal(ts.aux.APT, Z_full[STRIDE * f])
    print("aux alignment OK")

    # 1. APTCurrent on the whole system
    apt = APTCurrent(u.atoms).run()
    J = apt.results.P_dot
    assert J.shape == (n_frames, 3)
    assert np.all(np.isfinite(J))
    np.testing.assert_allclose(J, apt.results.P_dot_total)
    print("APTCurrent shape/finite/total OK")

    # 2. reference: notebook's J = sum_i Z_i . v_i
    # MDAnalysis stores velocities as float32, so the exact reference uses them too
    v32 = v_full[::STRIDE].astype(np.float32).astype(np.float64)
    J_ref = np.einsum("fiab,fib->fa", Z_full[::STRIDE], v32)
    np.testing.assert_allclose(J, J_ref, rtol=1e-10, atol=1e-10)
    J_ref64 = np.einsum("fiab,fib->fa", Z_full[::STRIDE], v_full[::STRIDE])
    print(f"max |J - J_ref(float64 v)| = {np.abs(J - J_ref64).max():.1e} (float32 rounding)")
    print(f"APTCurrent == numpy reference OK (max |J| = {np.abs(J).max():.3f} e A/ps)")

    # 3. per-molecule currents sum to the total
    waters = [u.atoms[i : i + 3] for i in range(0, u.atoms.n_atoms, 3)]  # O H H
    J_mol = [APTCurrent(w).run() for w in waters]
    np.testing.assert_allclose(sum(r.results.P_dot for r in J_mol), J, atol=1e-12)
    for r in J_mol:
        np.testing.assert_allclose(r.results.P_dot_total, J, atol=1e-12)
    print("per-molecule APT currents sum to total OK")

    # 6. ChargeCurrent
    cc = ChargeCurrent(u.atoms).run()
    np.testing.assert_allclose(cc.results.P_dot, cc.results.P_dot_total)
    print("ChargeCurrent OK")

    # 5. APT = q * identity must reproduce ChargeCurrent
    # fresh universe (MDAnalysis 2.10 remove_auxiliary does not unregister the reader)
    u_q = fresh_copy(u)
    Z_q = u.atoms.charges[None, :, None, None] * np.eye(3)
    u_q.trajectory.add_auxiliary(
        "APT", PerAtomArrayReader(np.broadcast_to(Z_q, (n_frames, *Z_q.shape[1:])), dt=DT)
    )
    apt_q = APTCurrent(u_q.atoms).run()
    np.testing.assert_allclose(apt_q.results.P_dot, cc.results.P_dot, atol=1e-12)
    print("APTCurrent with Z = q*1 == ChargeCurrent OK")

    # missing aux gives a clear error
    try:
        APTCurrent(fresh_copy(u).atoms).run()
    except ValueError as err:
        assert "add_auxiliary" in str(err)
        print("missing-aux error OK")
    else:
        raise AssertionError("APTCurrent ran without APT auxiliary")

    # 7. smoke test: IR spectrum from the APT current
    for label, cur in [("APT", J), ("SPC/E charges", cc.results.P_dot)]:
        res = calculate_spectrum_from_current(
            cur[START:], dt=DT, volume=L**3, temperature=T, segs=SEGS, nobin=True
        )
        x, y = res["nu"] * THZ2CM, res["susc"].imag * res["nu"]
        m = (x > 1000) & (x < 4500)
        p, _ = find_peaks(y[m], prominence=0.15 * y[m].max())
        print(f"{label:14s} peaks {np.round(x[m][p]).astype(int).tolist()} cm^-1")

    print("OK")


if __name__ == "__main__":
    main()
