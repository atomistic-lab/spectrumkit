r""".. _howto-charge-current:

Charge Current
--------------

Compute the polarization current of a water system from fixed point charges.

:class:`~spectrumkit.currents.ChargeCurrent` calculates the time derivative of the
polarization,

.. math::

    \dot{\mathbf{P}}(t) = \sum_i q_i \mathbf{v}_i(t),

from the partial charges and velocities stored in the trajectory.
"""

import matplotlib.pyplot as plt
import MDAnalysis as mda

from spectrumkit.currents import ChargeCurrent

# %%
#
# Load the water trajectory. It has to contain velocities.
u = mda.Universe("water.tpr", "water.trr")
print(f"frames: {u.trajectory.n_frames}, atoms: {u.atoms.n_atoms}")

# %%
#
# Run the analysis on the whole system. ``P_dot`` is the current of the selected
# atomgroup and ``P_dot_total`` the current of the whole system. They are identical
# here because the atomgroup is the whole system.
cc = ChargeCurrent(u.atoms, output_prefix="water").run()

print(f"P_dot shape: {cc.results.P_dot.shape}")
print(f"mean volume: {cc.results.V:.2f} Å^3")

# %%
#
# Save the time series. This writes ``water_P_dot.dat`` and ``water_P_dot_total.dat``
# with the columns ``t``, ``P_dot_x``, ``P_dot_y``, ``P_dot_z`` and ``V``.
cc.save()

# %%
#
# Plot the three components of the current.
fig, ax = plt.subplots()
for i, label in enumerate("xyz"):
    ax.plot(cc.results.t, cc.results.P_dot[:, i], label=rf"$\dot P_{label}$")
ax.set_xlabel("t (ps)")
ax.set_ylabel(r"$\dot P$ (e Å/ps)")
ax.legend()
plt.show()
