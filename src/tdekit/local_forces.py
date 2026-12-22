"""Compare local force labels by explicit source atom IDs."""

from dataclasses import dataclass
from operator import index
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class SiteForceComparison:
    site_id: int
    reference_index: int
    comparison_index: int
    difference: Tuple[float, float, float]
    vector_difference: float
    passes: bool


@dataclass(frozen=True)
class LocalForceComparison:
    component_rmse: float
    aggregate_pass: bool
    sites: Tuple[SiteForceComparison, ...]

    @property
    def accepted_site_ids(self) -> Tuple[int, ...]:
        """Return sites meeting the vector limit when the aggregate also passes."""
        return tuple(site.site_id for site in self.sites if site.passes) if self.aggregate_pass else ()


def _indices_by_id(ids, name):
    indices = {}
    for row, value in enumerate(ids):
        try:
            if isinstance(value, (bool, np.bool_)):
                raise TypeError
            atom_id = index(value)
        except TypeError as error:
            raise ValueError(f"{name} must contain integer atom IDs") from error
        if atom_id in indices:
            raise ValueError(f"{name} must contain unique atom IDs: {atom_id}")
        indices[atom_id] = row
    return indices


def _force_array(forces, count, name):
    if np.iscomplexobj(forces):
        raise ValueError(f"{name} must contain real forces")
    values = np.asarray(forces, dtype=float)
    if values.shape != (count, 3) or not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite and have shape ({count}, 3)")
    return values


def compare_local_forces(
    reference_forces, comparison_forces, *, reference_ids, comparison_ids, site_ids,
    component_rmse_limit: float, vector_difference_limit: float,
) -> LocalForceComparison:
    """Compare selected forces in eV/Å in the supplied site order.

    Each input force row belongs to the ID at the same position in its ID
    sequence. Inputs may differ in ordering and atom count. The caller
    verifies the physical correspondence and supplies both inclusive limits.
    The difference is comparison minus reference. Component RMSE pools all
    3N components; the per-site limit applies to each Euclidean norm.
    """
    reference_rows = _indices_by_id(reference_ids, "reference_ids")
    comparison_rows = _indices_by_id(comparison_ids, "comparison_ids")
    reference = _force_array(reference_forces, len(reference_rows), "reference_forces")
    comparison = _force_array(comparison_forces, len(comparison_rows), "comparison_forces")
    targets = _indices_by_id(site_ids, "site_ids")
    if not targets:
        raise ValueError("site_ids must be nonempty")
    missing = set(targets).difference(reference_rows) | set(targets).difference(comparison_rows)
    if missing:
        raise ValueError(f"Selected atom IDs missing from one or both inputs: {sorted(missing)}")

    limits = np.asarray([component_rmse_limit, vector_difference_limit], dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or (limits < 0).any():
        raise ValueError("Both force limits must be finite nonnegative scalars")
    component_limit, vector_limit = limits

    reference_indices = [reference_rows[atom_id] for atom_id in targets]
    comparison_indices = [comparison_rows[atom_id] for atom_id in targets]
    with np.errstate(over="ignore", invalid="ignore"):
        differences = comparison[comparison_indices] - reference[reference_indices]
        norms = np.linalg.norm(differences, axis=1)
        component_rmse = float(np.sqrt(np.mean(np.square(differences))))
    if not np.isfinite(norms).all() or not np.isfinite(component_rmse):
        raise ValueError("Force differences exceed the supported numeric range")

    sites = tuple(
        SiteForceComparison(atom_id, reference_row, comparison_row, tuple(map(float, difference)),
                            float(norm), bool(norm <= vector_limit))
        for atom_id, reference_row, comparison_row, difference, norm
        in zip(targets, reference_indices, comparison_indices, differences, norms)
    )
    return LocalForceComparison(component_rmse, bool(component_rmse <= component_limit), sites)
