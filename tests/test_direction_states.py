import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.build import bulk
from ase.io import write

from tdekit import (TDESearch, cartesian_direction, direction_orbits, generate_direction_table,
                    generate_uniform_direction_table, thermal_fingerprint)
from tdekit.core import dump_xyz
from tdekit.recoil import RecoilEvent, RecoilFrame, run_recoil
from tdekit.states import match_structure, read_state


def direction(name, vector, element="Si", site=1, basis="crystal"):
    return {"direction_id": name, "pka": {"atom_id": site, "element": element},
            "direction": {"basis": basis, "vector": vector}}


class DirectionTests(unittest.TestCase):
    def test_triclinic_direct_indices_and_both_hemispheres(self):
        cell = np.array([[2, 0, 0], [1, 4, 0], [0.5, 1, 7]])
        np.testing.assert_allclose(cartesian_direction([1, 1, 0], cell), [0.6, 0.8, 0])
        np.testing.assert_allclose(cartesian_direction([1, 1, 0], cell, basis="cartesian"),
                                   np.array([1, 1, 0]) / np.sqrt(2))
        table = generate_direction_table(1, cell=cell, mode="full")
        self.assertEqual(len(table), 26)
        self.assertEqual(len(generate_uniform_direction_table(16, mode="full")), 16)
        self.assertAlmostEqual(next(row[4] for row in table if row[:3] == (1, 1, 0)), 53.130102354)
        with self.assertRaises(ValueError):
            cartesian_direction([0, 0, 0], cell)
        with self.assertRaises(ValueError):
            cartesian_direction([1.2, 0, 0], cell)

    def test_site_stabilizer_preserves_opposite_tetrahedral_recoils(self):
        atoms = bulk("Si", "diamond", a=5.43, cubic=True)
        requests = [direction("a", [1, 1, 1]), direction("b", [-1, -1, -1]),
                    direction("a2", [2, 2, 2]), direction("site2", [-1, -1, -1], site=2)]
        forward, reverse = direction_orbits(atoms, requests, reduce_symmetry=True,
                                            expand_equivalents=True)
        self.assertEqual([d["direction_id"] for d in forward["requested_directions"]],
                         ["a", "a2", "site2"])
        self.assertEqual(reverse["direction_id"], "b")
        orbit = forward["equivalent_directions"]
        self.assertEqual(len(orbit), 8 * 4)
        self.assertEqual({d["pka"]["atom_id"] for d in orbit}, set(range(1, 9)))
        self.assertNotIn([-1, -1, -1], [d["direction"]["vector"] for d in orbit
                                        if d["pka"]["atom_id"] == 1])

    def test_noncentrosymmetric_binary_and_cartesian_matching(self):
        atoms = Atoms("GeTe", scaled_positions=[[0, 0, 0], [0.19, 0.23, 0.37]],
                      cell=[[3, 0, 0], [0.3, 5, 0], [0.6, 0.7, 7]], pbc=True)
        requests = [direction("x", [1, 0, 0], "Ge"), direction("m", [-1, 0, 0], "Ge"),
                    direction("te", [1, 0, 0], "Te", 2),
                    direction("c", [3, 0, 0], "Ge", basis="cartesian")]
        result = direction_orbits(atoms, requests, reduce_symmetry=True)
        self.assertEqual([entry["direction_id"] for entry in result], ["x", "m", "te"])
        self.assertEqual(len(result[0]["requested_directions"]), 2)
        self.assertEqual([entry["pka"]["element"] for entry in result], ["Ge", "Ge", "Te"])
        self.assertTrue(all(len(entry["equivalent_directions"]) == 1 for entry in result))
        with self.assertRaisesRegex(ValueError, "PKA element"):
            direction_orbits(atoms, [direction("wrong", [1, 0, 0], "Ge", 2)])

    def test_cartesian_microstrain_respects_symprec_and_oriented_vectors(self):
        atoms = Atoms("Si", positions=[[0, 0, 0]], pbc=True,
                      cell=[[4, 0, 0], [1e-6, 4, 0], [0, 0, 4]])
        requests = [direction("x", [1, 0, 0], basis="cartesian"),
                    direction("y", [0, 1, 0], basis="cartesian"),
                    direction("z", [0, 0, 1], basis="cartesian"),
                    direction("other", [1, 0.01, 0], basis="cartesian")]
        for rows in (requests, requests[::-1]):
            result = direction_orbits(atoms, rows, reduce_symmetry=True, symprec=1e-5,
                                      expand_equivalents=True)
            self.assertEqual(len(result), 2)
            axes = next(item for item in result if item["direction_id"] != "other")
            self.assertEqual(len(axes["requested_directions"]), 3)
            self.assertEqual(len(axes["equivalent_directions"]), 6)
            self.assertEqual(axes["equivalent_count"], 6)
        strict = direction_orbits(atoms, requests[:3], reduce_symmetry=True, symprec=1e-8)
        self.assertGreater(len(strict), 1)

    def test_compact_coupled_orbits_in_512_atom_supercell(self):
        atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((4, 4, 4))
        requests = [direction("a", [1, 1, 1]), direction("b", [-1, -1, -1]),
                    direction("c", [-1, -1, -1], site=2)]
        small = direction_orbits(atoms, requests, reduce_symmetry=True)
        self.assertEqual([entry["equivalent_count"] for entry in small], [2048, 2048])
        self.assertEqual([len(entry["equivalent_directions"]) for entry in small], [1, 1])
        self.assertLess(len(json.dumps(small)), 3000)
        full = direction_orbits(atoms, requests, reduce_symmetry=True, expand_equivalents=True)
        for row, detail in zip(small, full):
            self.assertEqual(row["requested_directions"], detail["requested_directions"])
            self.assertEqual(len(detail["equivalent_directions"]), row["equivalent_count"])
            pairs = {(d["pka"]["atom_id"], tuple(d["direction"]["vector"]))
                     for d in detail["equivalent_directions"]}
            self.assertEqual(len(pairs), 2048)
        with self.assertRaises(ValueError):
            direction_orbits(atoms, requests, reduce_symmetry=True, expand_equivalents=1)

    def test_rhombohedral_polar_gete_has_distinct_sites_and_polarities(self):
        atoms = Atoms("GeTe", scaled_positions=[[0, 0, 0], [0.475]*3],
                      cell=[4.25]*3 + [58.0]*3, pbc=True).repeat((2, 2, 2))
        requests = [direction("Ge+", [1, 1, 1], "Ge"), direction("Ge-", [-1]*3, "Ge"),
                    direction("Te+", [1]*3, "Te", 2), direction("Te-", [-1]*3, "Te", 2),
                    direction("Ge-copy", [2]*3, "Ge", 3)]
        result = direction_orbits(atoms, requests, reduce_symmetry=True)
        self.assertEqual([r["direction_id"] for r in result], ["Ge+", "Ge-", "Te+", "Te-"])
        self.assertEqual([r["equivalent_count"] for r in result], [8]*4)
        self.assertEqual(len(result[0]["requested_directions"]), 2)

    def test_orthorhombic_axes_are_distinct(self):
        atoms = Atoms("Si", positions=[[0, 0, 0]], cell=[3, 4, 5], pbc=True)
        requests = [direction("x", [1, 0, 0]), direction("y", [0, 1, 0]),
                    direction("mx", [-1, 0, 0])]
        result = direction_orbits(atoms, requests, reduce_symmetry=True)
        self.assertEqual([entry["direction_id"] for entry in result], ["x", "y"])
        self.assertEqual(result[0]["equivalent_count"], 2)


class StaticBackend:
    name = "static"
    identity = "explicit_id"

    def run(self, atoms, directory):
        directory.mkdir(parents=True)
        for t in (0.0, 0.5):
            yield RecoilFrame(t, atoms.copy(), np.arange(1, len(atoms) + 1),
                              atoms.info["velocities"].copy())


class StateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.atoms = Atoms("GeTeGe", positions=[[1, 1, 1], [3, 1, 1], [5, 1, 1]],
                           cell=[8, 8, 8], pbc=True)
        self.atoms.info["velocities"] = np.array([[0.001, 0, 0], [-0.001, 0, 0], [0, 0, 0]])

    def test_impulse_replace_and_compensation_exact_energy(self):
        atoms = self.atoms
        initial = atoms.info["velocities"].copy()
        mass = atoms.get_masses()[:, None]
        for mode in ("impulse", "replace"):
            event = RecoilEvent(1, 8.5, [1, 0, 0], mode)
            case = self.root / mode
            result = run_recoil(atoms, event, StaticBackend(), case, sample_times_fs=[0, 0.5])
            final = result.frames[0].velocities_angstrom_fs
            change = 0.5 * mass * (final ** 2 - initial ** 2) / units.fs ** 2
            self.assertAlmostEqual(result.kinetic_energy_change_ev, change.sum(), places=12)
            self.assertAlmostEqual(result.pka_kinetic_energy_change_ev, change[0].sum(), places=12)
            receipt = json.loads((case / "recoil.json").read_text())
            self.assertEqual(receipt["requested_energy_ev"], 8.5)
            self.assertEqual(receipt["mode"], mode)
            if mode == "impulse":
                self.assertAlmostEqual(result.velocity_increment_energy_ev, 8.5, places=12)
                self.assertGreater(result.kinetic_energy_change_ev, 8.5)
                np.testing.assert_array_equal(final[1:], initial[1:])
            else:
                self.assertAlmostEqual(result.final_pka_energy_ev, 8.5, places=12)
                self.assertNotAlmostEqual(result.velocity_increment_energy_ev, 8.5)
                np.testing.assert_allclose((mass * (final - initial)).sum(axis=0), 0, atol=1e-14)
        np.testing.assert_array_equal(initial, atoms.info["velocities"])

    def test_metadata_and_periodic_images_cannot_create_an_independent_state(self):
        a, b = self.root / "a.xyz", self.root / "b.xyz"
        with a.open("w") as stream:
            dump_xyz(stream, self.atoms)
        b.write_text(a.read_text().replace("pbc=", 'source="other" pbc=')
                     .replace("1.00000000e+00", "9.00000000e+00"))
        self.assertNotEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual(thermal_fingerprint(read_state(a, thermal=True)),
                         thermal_fingerprint(read_state(b, thermal=True)))
        search = TDESearch(self.root)
        with self.assertRaisesRegex(ValueError, "distinct"):
            search.get_fp_probability(1, 2, sample_inputs=[a, b])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            search.find_tde(num_samples=1, verification_samples=1, sample_inputs=[a],
                            verification_inputs=[b])
        with self.assertRaisesRegex(ValueError, "Independent"):
            search.get_fp_probability(1, 2, input_file=a)

    def test_same_element_id_permutation_and_cell_mismatch_rejected(self):
        a = self.atoms.copy()
        a.info.clear()
        a.new_array("id", np.array([3, 2, 1]))
        path = self.root / "wrong.xyz"
        write(path, a)
        with self.assertRaisesRegex(ValueError, "atom IDs"):
            read_state(path)
        del a.arrays["id"]
        a.set_cell([7, 8, 8])
        with self.assertRaisesRegex(ValueError, "identity"):
            match_structure(self.atoms, a)

    def test_explicit_reference_finds_existing_defect_at_zero_time(self):
        source, reference = self.root / "thermal.xyz", self.root / "reference.xyz"
        with reference.open("w") as stream:
            dump_xyz(stream, self.atoms)
        self.atoms.positions[2, 0] = 1.2
        with source.open("w") as stream:
            dump_xyz(stream, self.atoms)
        search = TDESearch(self.root, backend=StaticBackend())
        count, label = search.run_cascade_simulation(
            1, input_file=source, reference=reference, sample_times_fs=[0, 0.5], index=0,
            mode="impulse", cluster_cutoff_angstrom=2.5, describe_clusters=True, clean=False)
        self.assertEqual(count, 1)
        case = search.work_dir / label
        frames = json.loads((case / "occupancy.json").read_text())["frames"]
        self.assertEqual([frame["vacancy_count"] for frame in frames], [1, 1])
        self.assertEqual(len(frames[0]["clusters"]), 2)
        self.assertEqual(frames[-1]["sites"][0]["atom_ids"], [1, 3])
        self.assertEqual(frames[-1]["sites"][1]["site_id"], 3)
