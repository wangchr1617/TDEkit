# --8<-- [start:imports]
import matplotlib.pyplot as plt
import numpy as np
from tdekit.zbl import read_flexible_zbl
# --8<-- [end:imports]


# --8<-- [start:compute]
pairs = read_flexible_zbl("examples/data/potentials/0.txt")
pair = next(key for key in pairs if set(key) == {"Ge", "Te"})
model = pairs[pair]
r = np.linspace(0.8, 2.2, 281)
energy, force = model.evaluate(pair, r)
h = 1e-6
inside = (r > model.inner + h) & (r < model.outer - h)
x = r[inside]
plus, _ = model.evaluate(pair, x + h)
minus, _ = model.evaluate(pair, x - h)
np.testing.assert_allclose(force[inside], (minus - plus) / (2 * h),
                           atol=1e-5, rtol=1e-6)
assert np.all(force[r >= model.outer] == 0)
print(pair, model.inner, model.outer)
# --8<-- [end:compute]

# --8<-- [start:plot]
fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), layout="constrained")
for ax, y, label in zip(axes, [energy, force],
                        ["ZBL energy (eV)", "Radial force (eV/Å)"]):
    ax.axvspan(model.inner, model.outer, color="#d9f1ea")
    ax.axhline(0, color="#819394", lw=0.8)
    ax.plot(r, y, color="#006f68", lw=2)
    ax.set(xlabel="Ge–Te separation (Å)", ylabel=label)
    ax.spines[["right", "top"]].set_visible(False)
fig.savefig("pair_force.png", dpi=200)
# --8<-- [end:plot]
