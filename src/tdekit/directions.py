"""Oriented recoil vectors and their joint site/direction symmetry orbits."""

from functools import lru_cache
from math import gcd

import numpy as np


def cartesian_direction(vector, cell, *, basis="crystal"):
    """Return a unit vector. Direct [uvw] components multiply ASE cell rows."""
    values = np.asarray(vector)
    if values.shape != (3,) or values.dtype.kind not in "iuf":
        raise ValueError("Expected three numeric direction components")
    if any(isinstance(value, (bool, np.bool_)) for value in vector):
        raise ValueError("Boolean direction component")
    values = values.astype(float)
    if basis == "crystal":
        if not np.isfinite(values).all() or np.any(values != np.rint(values)):
            raise ValueError("Crystallographic directions require integer indices")
        values = values @ np.asarray(cell)
    elif basis != "cartesian":
        raise ValueError("Expected a crystal or cartesian direction")
    norm = np.linalg.norm(values)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Direction must have a finite non-zero norm")
    return values / norm


def _site(atoms, index, fractional):
    return {"atom_id": int(index + 1), "element": atoms[index].symbol,
            "site_fractional": fractional[index].tolist()}


def _operations(atoms, coords, symprec):
    if not all(atoms.pbc):
        raise ValueError("Symmetry reduction requires a fully periodic structure")
    try:
        import spglib
        from scipy.spatial import cKDTree
    except ImportError as error:
        raise RuntimeError("Install TDEkit with the analysis extra for symmetry reduction") from error
    symmetry = spglib.get_symmetry((atoms.cell.array, coords, atoms.numbers), symprec=symprec)
    if symmetry is None:
        raise ValueError("spglib could not determine crystal symmetry")
    rotations = symmetry["rotations"]
    translations = symmetry["translations"]
    tree = cKDTree(coords, boxsize=1.0)

    @lru_cache(maxsize=1)
    def map_site(index):
        target = (rotations @ coords[index] + translations) % 1.0
        _, ids = tree.query(target)
        delta = target - coords[ids]
        errors = np.linalg.norm((delta - np.rint(delta)) @ atoms.cell.array, axis=1)
        if (np.any(errors > symprec * 1.01) or np.any(atoms.numbers[ids] != atoms.numbers[index])
                or np.any(atoms.get_masses()[ids] != atoms.get_masses()[index])):
            raise ValueError("Ambiguous symmetry mapping of PKA sites or masses")
        # One operation per destination and the source-site stabilizer encode
        # the full coset decomposition. Translations never rotate a vector.
        sites, first = np.unique(ids, return_index=True)
        return sites, rotations[first], rotations[ids == index]
    return map_site


def _distinct_images(vectors, tolerance):
    """Unique oriented vectors at one site (at most 48 point operations)."""
    keep = []
    for i, vector in enumerate(vectors):
        if not keep or np.all(np.linalg.norm(vectors[keep] - vector, axis=1) > tolerance):
            keep.append(i)
    return keep


def _units(images, cell):
    cartesian = images @ cell
    return cartesian / np.linalg.norm(cartesian, axis=-1, keepdims=True)


def _image(atoms, index, coords, basis, fractional, unit):
    if basis == "crystal":
        integers = [int(round(value)) for value in fractional]
        factor = gcd(*integers)
        vector = [value // factor for value in integers]
    else:
        vector = unit.tolist()
    return {"pka": _site(atoms, index, coords),
            "direction": {"basis": basis, "vector": vector, "cartesian_unit": unit.tolist()}}


def direction_orbits(atoms, requests, *, reduce_symmetry=False, symprec=1e-5,
                     expand_equivalents=False):
    """Group coupled PKA/site vectors without identifying opposite polarities.

    With reduction, equivalent_count includes every site and oriented vector.
    Only the representative is stored in equivalent_directions by default.
    Request expansion to materialize the complete orbit. Every original
    request remains in requested_directions in either mode.
    """
    if (type(reduce_symmetry) is not bool or type(expand_equivalents) is not bool
            or isinstance(symprec, bool) or not np.isfinite(symprec) or symprec <= 0):
        raise ValueError("Expected boolean symmetry flags and a positive symprec")
    cell = atoms.cell.array
    coords = atoms.get_scaled_positions(wrap=True)
    if reduce_symmetry:
        map_site = _operations(atoms, coords, symprec)
        # Compare Cartesian unit vectors at a characteristic interatomic
        # length. The angular tolerance is invariant under supercell repeats.
        angular_tol = symprec / np.cbrt(atoms.get_volume() / len(atoms))
        if angular_tol >= 1:
            raise ValueError("symprec is too large for oriented directions")

    seen_ids, used, representatives = set(), {}, []
    for request in requests:
        if not isinstance(request, dict) or set(request) != {"direction_id", "pka", "direction"}:
            raise ValueError("Each direction requires direction_id, pka and direction")
        label, pka, direction = request["direction_id"], request["pka"], request["direction"]
        if not isinstance(label, str) or not label.strip() or label in seen_ids:
            raise ValueError("Expected a unique non-empty direction_id")
        seen_ids.add(label)
        if (not isinstance(pka, dict) or set(pka) != {"atom_id", "element"}
                or type(pka["atom_id"]) is not int or not 1 <= pka["atom_id"] <= len(atoms)):
            raise ValueError("Expected a valid 1-based PKA atom_id and element")
        index = pka["atom_id"] - 1
        if pka["element"] != atoms[index].symbol:
            raise ValueError("PKA element differs from the structure site")
        if not isinstance(direction, dict) or set(direction) != {"basis", "vector"}:
            raise ValueError("A direction requires basis and vector")
        basis, vector = direction["basis"], direction["vector"]
        unit = cartesian_direction(vector, cell, basis=basis)
        fractional = (np.asarray(vector, dtype=float) if basis == "crystal"
                      else np.linalg.solve(cell.T, unit))
        representative = _image(atoms, index, coords, basis, fractional, _units(fractional, cell))
        item = {"direction_id": label, "pka": _site(atoms, index, coords),
                "direction": {**direction, "cartesian_unit": unit.tolist()},
                "equivalent_directions": [representative], "requested_directions": [request]}
        if reduce_symmetry:
            sites, to_site, stabilizer = map_site(index)
            images = stabilizer @ fractional
            # Transport to a common site before comparing different PKAs.
            # Integer crystal indices do not acquire a strain uncertainty.
            tolerance = angular_tol if basis == "cartesian" else 1e-12
            canonical = _units(images @ to_site[0].T, cell)
            group = used.setdefault(int(sites[0]), [])
            match = next((other for direction_unit, tol, other in group
                          if np.any(np.linalg.norm(canonical - direction_unit, axis=1)
                                    <= max(tol, tolerance))), None)
            if match is not None:
                match["requested_directions"].append(request)
                continue
            group.append((canonical[0], tolerance, item))
            images = images[_distinct_images(canonical, tolerance)]
            item["equivalent_count"] = len(sites) * len(images)
            if expand_equivalents:
                expanded = []
                for destination, rotation in zip(sites, to_site):
                    transformed = images @ rotation.T
                    vectors = _units(transformed, cell)
                    for i in sorted(range(len(vectors)), key=lambda i: tuple(vectors[i])):
                        expanded.append(_image(atoms, int(destination), coords, basis,
                                               transformed[i], vectors[i]))
                item["equivalent_directions"] = expanded
        representatives.append(item)
    if not representatives:
        raise ValueError("Expected one or more directions")
    return representatives
