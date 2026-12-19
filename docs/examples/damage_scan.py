# --8<-- [start:imports]
import matplotlib.pyplot as plt
import numpy as np
from tdekit.occupancy import OccupancyFrame
from tdekit.occupancy_summary import OccupancyTrial, scan_damage_probability
# --8<-- [end:imports]


# --8<-- [start:compute]
trials = []
for energy, damaged in zip(range(10, 46, 5), [0, 1, 3, 5, 7, 9, 10, 11]):
    for i in range(12):
        k = int(i < damaged)
        frame = OccupancyFrame(1, 500, k, k, k, 0, ())
        if energy == 25 and i == 11:
            frame = None
        trials.append(OccupancyTrial(energy, "[110]", str(i), frame))

scan, = scan_damage_probability(
    trials, observation_time_fs=500, threshold_probability=0.5,
    damaged=lambda frame: frame.vacancy_count > 0,
)
assert scan.points[3].n_valid == 11
print(scan.upward_brackets_ev)
# --8<-- [end:compute]

# --8<-- [start:plot]
points = [p for p in scan.points if p.n_valid]
x = [p.energy_ev for p in points]
y = np.array([p.probability for p in points])
lo, hi = np.array([p.wilson_95 for p in points]).T
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
for a, b in scan.upward_brackets_ev:
    ax.axvspan(a, b, color="#f6dfae")
ax.axhline(scan.threshold_probability, ls="--", color="#95501a")
ax.errorbar(x, y, yerr=np.maximum(0, [y - lo, hi - y]), fmt="o",
            color="#006f68", capsize=4, label="Synthetic trials · Wilson 95%")
ax.set(xlabel="Recoil energy (eV)", ylabel="Damage probability",
       xticks=x, ylim=(-0.05, 1.05))
ax.spines[["right", "top"]].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.savefig("damage_scan.png", dpi=200)
# --8<-- [end:plot]
