r""".. _howto-apt-current:

APT Current: IR spectrum of a water trimer
------------------------------------------

Compute the polarization current of a water trimer from atomic polar tensors (APTs)
and turn it into an infrared spectrum.

With fixed point charges the current is

.. math::

    \dot{\mathbf{P}} = \sum_i q_i \mathbf{v}_i

(see :ref:`howto-charge-current`). Polarizable models and machine-learned Born
effective charges instead give a tensor :math:`Z_i(t)` for every atom and frame,

.. math::

    Z_{i,ab} = \frac{\partial \mu_a}{\partial r_{i,b}},

where :math:`\boldsymbol{\mu}` is the total dipole moment of the system,
:math:`\mathbf{r}_i` is the position of atom :math:`i`, and
:math:`a, b \in \{x, y, z\}` are Cartesian components. For fixed point charges
:math:`Z_i` reduces to :math:`q_i` times the identity. The current is then

.. math::

    \dot{\mathbf{P}}(t) = \sum_i Z_i(t) \, \mathbf{v}_i(t).

:class:`~spectrumkit.currents.APTCurrent` computes this sum. MDAnalysis trajectories
have no slot for per-atom tensors, so the APTs are attached to the trajectory as
auxiliary data with :class:`~spectrumkit.lib.auxiliary.PerAtomArrayReader`.

.. note::

    The input data (about 400 MB) is not part of the repository. Place the i-PI output
    files listed below in ``examples/ipi_water_trimer/`` and run the tutorial from the
    ``examples`` folder. The documentation shows this page with output only if the
    data was present when the docs were built.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np
from MDAnalysis.coordinates.memory import MemoryReader
from scipy import constants
from scipy.signal import find_peaks

from spectrumkit import calculate_spectrum_from_current
from spectrumkit.currents import APTCurrent, ChargeCurrent
from spectrumkit.lib.auxiliary import PerAtomArrayReader

# %%
#
# The data
# ~~~~~~~~
#
# The trajectory is an i-PI NVT simulation of three water molecules at 300 K
# (40 ps, time step 0.5 fs) with Born effective charges from a machine-learned model.
# ``ipi_water_trimer/`` contains
#
# * ``ipi.positions_0.extxyz``: positions, written every 4th MD step,
# * ``ipi.velocities_0.extxyz``: velocities in ASE units, written every step,
# * ``ipi.bec{x,y,z}_0.extxyz``: Born effective charges, written every step. Column
#   :math:`a` of file ``bec{b}`` holds :math:`Z_{i,ab}`,
# * ``ipi.properties.out``: thermodynamic properties; column 6 is the temperature.
#
# In the velocity and BEC files the data is in columns 5 to 7. The cluster is
# isolated in a cubic box of edge 24.22 Å. The box volume only scales the spectrum,
# so absolute intensities are not physical.

DATA = Path("ipi_water_trimer")

L = 24.22382  # box edge (Å)
MD_DT = 0.0005  # MD time step (ps); velocities and BECs are written every step
STRIDE = 4  # positions are written every 4th step
DT = MD_DT * STRIDE  # time between trajectory frames (ps)

# The ASE time unit is Å sqrt(amu / eV). This converts ASE velocities to Å/ps.
ASE_TIME_IN_PS = 1e-10 * np.sqrt(constants.atomic_mass / constants.e) * 1e12
ASE_VEL_TO_A_PER_PS = 1.0 / ASE_TIME_IN_PS

# %%
#
# i-PI writes extended xyz files. Each frame has a line with the number of atoms, a
# comment line and one line per atom. A small reader returns the atom names and the
# selected columns as an array of shape ``(n_frames, n_atoms, 3)``.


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


_, v_full = read_ipi_extxyz(DATA / "ipi.velocities_0.extxyz")
v_full *= ASE_VEL_TO_A_PER_PS

# Stack bec{b}, column a into Z[step, i, a, b]
Z_full = np.stack(
    [read_ipi_extxyz(DATA / f"ipi.bec{b}_0.extxyz")[1] for b in "xyz"], axis=-1
)
print(f"velocities: {v_full.shape}, APTs: {Z_full.shape}")

# %%
#
# Building the universe
# ~~~~~~~~~~~~~~~~~~~~~
#
# Load the positions and keep every 4th velocity, so that velocities and positions
# belong to the same frames. The trajectory is moved into memory together with the
# velocities and the box. The SPC/E partial charges are added as well, to compare
# with fixed charges later.

u = mda.Universe(DATA / "ipi.positions_0.extxyz", format="XYZ")
u.add_TopologyAttr("charges", [{"O": -0.8476, "H": 0.4238}[n] for n in u.atoms.names])
u.load_new(
    u.trajectory.timeseries(order="fac"),
    format=MemoryReader,
    velocities=v_full[::STRIDE],
    dimensions=[L, L, L, 90, 90, 90],
    dt=DT,
)
print(f"{u}: {u.trajectory.n_frames} frames, dt = {u.trajectory.dt} ps")

# %%
#
# Attaching the APTs
# ~~~~~~~~~~~~~~~~~~
#
# :class:`~spectrumkit.lib.auxiliary.PerAtomArrayReader` wraps an array of shape
# ``(n_steps, n_atoms, 3, 3)`` with a constant time step. The APTs are attached at
# full MD resolution (``dt = 0.5 fs``). For every trajectory frame MDAnalysis picks
# the auxiliary step closest in time, which here is the MD step that the frame was
# written at. :class:`~spectrumkit.currents.APTCurrent` expects the name ``"APT"``.

u.trajectory.add_auxiliary("APT", PerAtomArrayReader(Z_full, dt=MD_DT))

ts = u.trajectory[100]
print(f"frame 100 (t = {ts.time} ps) uses MD step {STRIDE * 100}:")
print(np.array_equal(ts.aux.APT, Z_full[STRIDE * 100]))

# %%
#
# Running APTCurrent
# ~~~~~~~~~~~~~~~~~~
#
# Run the analysis on the whole system. ``P_dot`` has shape ``(n_frames, 3)``.

apt = APTCurrent(u.atoms).run()
J = apt.results.P_dot
print(f"P_dot shape: {J.shape}, max |P_dot| = {np.abs(J).max():.2f} e Å/ps")

# %%
#
# The result equals the direct sum
#
# .. math::
#
#     \sum_i Z_i \mathbf{v}_i
#
# evaluated with NumPy. The small deviation comes from MDAnalysis storing velocities
# in single precision.

J_ref = np.einsum("fiab,fib->fa", Z_full[::STRIDE], v_full[::STRIDE])
print(f"max |J - J_numpy| = {np.abs(J - J_ref).max():.1e} e Å/ps")

# %%
#
# Molecular contributions
# ~~~~~~~~~~~~~~~~~~~~~~~
#
# Running the analysis on a subset of atoms gives the contribution of that subset.
# ``P_dot_total`` always holds the current of the whole system. The atoms are
# ordered O H H per molecule, so the three molecular currents sum to the total.

waters = [u.atoms[i : i + 3] for i in range(0, u.atoms.n_atoms, 3)]
J_mol = [APTCurrent(w).run().results.P_dot for w in waters]
print(f"max |sum of molecules - total| = {np.abs(sum(J_mol) - J).max():.1e} e Å/ps")

# %%
#
# Comparison with fixed charges
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# :class:`~spectrumkit.currents.ChargeCurrent` uses the SPC/E partial charges instead
# of the APTs.

cc = ChargeCurrent(u.atoms).run()
J_q = cc.results.P_dot

# %%
#
# IR spectra
# ~~~~~~~~~~
#
# :func:`~spectrumkit.calculate_spectrum_from_current` turns a current into the
# dielectric susceptibility :math:`\chi(\nu)`. The first 5 ps are discarded as
# equilibration and the temperature is the mean over the remaining run. The IR
# absorption is proportional to :math:`\nu \chi''(\nu)`.

START = int(5 / DT)  # first frame after 5 ps
T = np.loadtxt(DATA / "ipi.properties.out", usecols=5)[STRIDE * START :].mean()
print(f"<T> = {T:.1f} K")

THZ_TO_CM = 1e12 / (constants.c * 100)  # THz -> cm^-1

fig, ax = plt.subplots()
for label, current in [("APT", J), ("SPC/E charges", J_q)]:
    res = calculate_spectrum_from_current(
        current[START:], dt=DT, volume=L**3, temperature=T, segs=20, nobin=True
    )
    wavenumber = res["nu"] * THZ_TO_CM
    absorption = res["susc"].imag * res["nu"]
    mask = (wavenumber > 1000) & (wavenumber < 4500)
    x, y = wavenumber[mask], absorption[mask]
    peaks, _ = find_peaks(y, prominence=0.15 * y.max())
    print(f"{label:14s} peaks at {np.round(x[peaks]).astype(int).tolist()} cm^-1")
    ax.plot(x, y, label=label)

ax.set_xlabel(r"wavenumber (cm$^{-1}$)")
ax.set_ylabel(r"$\nu \chi''(\nu)$ (arb. units)")
ax.legend()
plt.show()

# %%
#
# Both spectra show a band near 1620 cm⁻¹ and bands between 3600 and 3800 cm⁻¹. They
# lie close to the gas-phase fundamentals of the water monomer: the HOH bend at
# 1595 cm⁻¹ and the symmetric and antisymmetric OH stretches at 3657 and 3756 cm⁻¹
# [1]_. The exact positions depend on the potential that generated the trajectory.
#
# Both currents use the same trajectory and therefore the same nuclear motion, so the
# vibrational frequencies are identical. The spectra differ only in intensity: the
# intensity of a mode follows from how the dipole changes along it. Fixed charges
# miss the charge flux, i.e. charge that moves between atoms when bonds stretch and
# angles bend. Models with charge flux are needed to describe the molecular dipole
# surface and vibrational spectra [2]_. Here, the fixed SPC/E charges give a bending
# band stronger than the stretching bands, while the APTs give the opposite. Where
# bands overlap, the different weights also move the apparent peak maximum, e.g.
# 3641 vs. 3660 cm⁻¹.
#
# .. [1] T. Shimanouchi, *Tables of Molecular Vibrational Frequencies Consolidated
#    Volume I*, National Bureau of Standards (1972), 1–160; via the
#    `NIST Chemistry WebBook
#    <https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=800>`_.
# .. [2] C. Liu, J.-P. Piquemal, P. Ren, "Implementation of Geometry Dependent Charge
#    Flux into Polarizable AMOEBA+ Potential", *J. Phys. Chem. Lett.* **11**, 419–426
#    (2020), `doi:10.1021/acs.jpclett.9b03489
#    <https://doi.org/10.1021/acs.jpclett.9b03489>`_.
