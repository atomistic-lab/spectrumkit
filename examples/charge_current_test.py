"""Quick check of ChargeCurrent on the water example trajectory."""

from pathlib import Path

import MDAnalysis as mda
import numpy as np

from spectrumkit.currents import ChargeCurrent

here = Path(__file__).parent
u = mda.Universe(here / "water.tpr", here / "water.trr")

outdir = here / "output"
outdir.mkdir(exist_ok=True)
# save() writes <output_prefix>_P_dot.dat and <output_prefix>_P_dot_total.dat
# with columns t, P_dot_x, P_dot_y, P_dot_z, V
cc = ChargeCurrent(u.atoms, output_prefix=str(outdir / "water")).run()
cc.save()

P_dot = cc.results.P_dot
P_dot_total = cc.results.P_dot_total

print(f"frames: {u.trajectory.n_frames}, atoms: {u.atoms.n_atoms}")
print(f"P_dot shape: {P_dot.shape}")
print(f"mean volume: {cc.results.V:.2f} A^3")
print(f"first P_dot rows (e A/ps):\n{P_dot[:3]}")

assert P_dot.shape == (cc.n_frames, 3)
assert np.all(np.isfinite(P_dot))
# atomgroup is the whole system, so both currents must agree
np.testing.assert_allclose(P_dot, P_dot_total)

# the saved time series must round-trip
for name, ref in [("P_dot", P_dot), ("P_dot_total", P_dot_total)]:
    path = outdir / f"water_{name}.dat"
    data = np.loadtxt(path)
    np.testing.assert_allclose(data[:, 0], cc.results.t)
    np.testing.assert_allclose(data[:, 1:4], ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(data[:, 4], cc.results.V_tseries)
    print(f"wrote {path}")
print("OK")
