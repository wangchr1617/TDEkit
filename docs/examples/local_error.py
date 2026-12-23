"""Synthetic forces in eV/Å. Detect an outlier after an atom reorder."""
import matplotlib.pyplot as plt
import numpy as np
from tdekit.local_forces import compare_local_forces

# --8<-- [start:compute]
ids = np.array([11, 12, 13, 14, 15, 16])
reference = np.arange(18).reshape(6, 3) / 10
offset = np.array([0.02, 0.04, 0.05, 0.2, 0.01, 0.03])
comparison = reference + offset[:, None] * np.array([0.6, 0.8, 0.0])
order = [5, 3, 4, 2, 0, 1]
limit = 0.15
result = compare_local_forces(
    reference, comparison[order], reference_ids=ids,
    comparison_ids=ids[order], site_ids=ids,
    component_rmse_limit=0.10, vector_difference_limit=limit,
)
assert result.aggregate_pass and result.accepted_site_ids == (11, 12, 13, 15, 16)
print("Component RMSE (eV/Å):", result.component_rmse)
# --8<-- [end:compute]

fig, ax = plt.subplots(figsize=(6.6, 3.4), layout="constrained")
ax.bar(ids, [site.vector_difference for site in result.sites],
       color=["#00786c" if site.passes else "#ba4219" for site in result.sites])
ax.axhline(limit, ls="--", color="#1b3657", label="Site limit")
ax.set(xticks=ids, xlabel="Source atom ID", ylabel="Vector error (eV/Å)",
       title=f"Synthetic labels  ·  pooled component RMSE = {result.component_rmse:.3f} eV/Å")
ax.legend(frameon=False)
ax.spines[["right", "top"]].set_visible(False)
fig.savefig("local_error.png", dpi=200)
