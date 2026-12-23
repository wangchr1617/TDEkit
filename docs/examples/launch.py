"""Kinematics of an impulse on a stationary Si atom. No dynamics."""
from ase import units
from ase.build import bulk
import matplotlib.pyplot as plt
import numpy as np
from tdekit import cartesian_direction

# --8<-- [start:compute]
atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
index = 56  # zero-based ASE row for atom ID 57 in this ordering
u = cartesian_direction([1, 1, 0], atoms.cell)
energy = 1.0  # eV
mass = atoms.get_masses()[index]
velocity = np.sqrt(2 * energy / mass) * u  # ASE units
v_ps = velocity * (1000 * units.fs)  # Å/ps
np.testing.assert_allclose(0.5 * mass * velocity.dot(velocity), energy)
print("Velocity (Å/ps):", v_ps)
# --8<-- [end:compute]

fig, (plan, speed) = plt.subplots(1, 2, figsize=(7.6, 3.7), layout="constrained")
x, y, z = atoms.positions.T
plan.scatter(x, y, c=z, cmap="Blues", edgecolor="#46698a", s=42)
plan.scatter(x[index], y[index], c="#b94814", s=64)
plan.arrow(x[index], y[index], *(u[:2] * 2.0), width=0.08, head_width=0.45, color="#b94814")
plan.set(aspect="equal", xlabel="x (Å)", ylabel="y (Å)", title="Si64  ·  [110] launch")
grid = np.linspace(0, 5, 101)
speed.plot(grid, np.sqrt(2 * grid / mass) * (1000 * units.fs), color="#00786c", lw=2)
speed.scatter(energy, np.linalg.norm(v_ps), s=56, c="#b94814")
speed.set(xlabel="Launch energy (eV)", ylabel="Speed (Å/ps)", title="Stationary Si atom")
for axis in (plan, speed):
    axis.spines[["right", "top"]].set_visible(False)
fig.savefig("launch.png", dpi=200)
