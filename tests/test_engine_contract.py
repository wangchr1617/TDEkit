import gzip
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ase import Atoms
from ase.build import bulk

from tdekit._execution import resolve_command
from tdekit._recoil_io import read_lammps_frames
from tdekit.core import dump_xyz, run_gpumd
from tdekit.lammps import run_lammps
from tdekit.occupancy import analyze_occupancy


def dump_frame(step, atoms, types, order):
    data = f"ITEM: TIME\n{step * 0.000125}\nITEM: TIMESTEP\n{step}\n"
    data += f"ITEM: NUMBER OF ATOMS\n{len(atoms)}\nITEM: BOX BOUNDS pp pp pp\n"
    data += "".join(f"0 {length}\n" for length in atoms.cell.lengths())
    data += "ITEM: ATOMS id type x y z vx vy vz\n"
    for i in order:
        x, y, z = atoms.positions[i]
        data += f"{i+1} {types[i]} {x} {y} {z} 0 0 0\n"
    return data


class EngineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.atoms = Atoms("TeGe", positions=[[1, 1, 1], [4, 4, 4]], cell=[8]*3, pbc=True)
        self.atoms.info["velocities"] = np.zeros((2, 3))
        self.source = self.root / "potential file"
        self.source.write_text("test")

    def test_mpi_kokkos_prefix_preserves_literal_arguments_and_never_runs_shell(self):
        prefix = [sys.executable, "-np", "2", "/path with spaces/lmp", "-k", "on", "g",
                  "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half",
                  "$(touch bad)"]
        with patch("subprocess.run") as launch:
            run_lammps(self.atoms, self.root / "lmp", ["run 0"], executable=prefix,
                       extra_files={"my.model": self.source})
            self.assertEqual(launch.call_args.args[0], [*prefix, "-in", "in.lammps"])
            self.assertFalse(launch.call_args.kwargs["shell"])
            self.assertEqual((self.root / "lmp" / "my.model").read_text(), "test")
            run_gpumd(self.atoms, self.root / "gpumd", ["potential nep.txt"], self.source,
                      executable=prefix, extra_files={"aux.dat": self.source})
            self.assertEqual(launch.call_args.args[0], prefix)
            self.assertFalse(launch.call_args.kwargs["shell"])
            self.assertEqual((self.root / "gpumd" / "aux.dat").read_text(), "test")
        self.assertEqual(resolve_command(Path(sys.executable)), [sys.executable])
        for invalid in ([], [""], ["a\nb"], [sys.executable, None]):
            with self.assertRaises(ValueError):
                resolve_command(invalid)

    def test_large_tilt_gete_round_trip_preserves_cell_ids_and_cartesian_velocities(self):
        # Mirror the serialized data into a restricted-triclinic dump. The
        # second cell also exercises yz before xz and several box lengths.
        cells = [[4.25]*3 + [58.0]*3, [[8, 0, 0], [19, 7, 0], [-14, 17, 9]]]
        for i, cell in enumerate(cells):
            atoms = Atoms("TeGe", scaled_positions=[[0.475]*3, [0]*3], cell=cell, pbc=True)
            atoms.rotate(37, [1, 2, 3], rotate_cell=True)
            initial = atoms.copy()
            velocity = np.array([[-0.15, 0.11, 0.08], [0.09, 0.005, -0.1]])
            atoms.info["velocities"] = velocity.copy()
            case = self.root / str(i)
            with patch("subprocess.run"):
                run_lammps(atoms, case, ["run 0"], executable=sys.executable)
            self.assertNotIn("box tilt", (case / "in.lammps").read_text())
            np.testing.assert_array_equal(atoms.cell, initial.cell)
            np.testing.assert_array_equal(atoms.positions, initial.positions)
            lines = (case / "model.data").read_text().splitlines()
            lx, ly, lz = [float(next(line for line in lines if f"{d}lo" in line).split()[1])
                          for d in "xyz"]
            xy, xz, yz = map(float, next(line for line in lines if "xy xz yz" in line).split()[:3])
            self.assertLessEqual(max(abs(xy/lx), abs(xz/lx), abs(yz/ly)), 0.5 + 1e-12)
            self.assertAlmostEqual(lx*ly*lz, atoms.get_volume(), places=9)
            bounds = [(min(0, xy, xz, xy+xz), lx + max(0, xy, xz, xy+xz), xy),
                      (min(0, yz), ly + max(0, yz), xz), (0, lz, yz)]
            path = case / "trajectory.dump"
            pos = next(k for k, line in enumerate(lines) if line.startswith("Atoms")) + 2
            vel = lines.index("Velocities") + 2
            with path.open("w") as stream:
                print("ITEM: UNITS\nmetal\nITEM: TIME\n0\nITEM: TIMESTEP\n0", file=stream)
                print("ITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS xy xz yz pp pp pp", file=stream)
                for row in bounds:
                    print(*row, file=stream)
                print("ITEM: ATOMS id type x y z vx vy vz", file=stream)
                for j in (1, 0):
                    print(lines[pos+j], *lines[vel+j].split()[1:], file=stream)
            frame, = read_lammps_frames(path, atoms)
            np.testing.assert_array_equal(frame.atom_ids, [1, 2])
            np.testing.assert_array_equal(frame.atoms.numbers, atoms.numbers)
            np.testing.assert_allclose(frame.atoms.cell, atoms.cell, atol=1e-11)
            np.testing.assert_allclose(frame.velocities_angstrom_fs, velocity, atol=1e-11)
            delta = (frame.atoms.positions - initial.positions) @ np.linalg.inv(atoms.cell.array)
            np.testing.assert_allclose(delta, np.rint(delta), atol=1e-11)

    def test_staging_rejects_traversal_links_and_input_overwrites_before_launch(self):
        symlink = self.root / "link"
        symlink.symlink_to(self.source)
        hardlink = self.root / "hard"
        hardlink.write_text("copy")
        os.link(hardlink, self.root / "hard2")
        with patch("subprocess.run") as launch:
            for files in ({"../escape": self.source}, {"/escape": self.source},
                          {"sub/escape": self.source}, {"sub\\escape": self.source},
                          {"MoDeL.DaTa": self.source}, {"run.in": self.source},
                          {"nep.txt": self.source}, {"recoil.json": self.source},
                          {"same": self.source, "SAME": self.source}, {"aux": symlink},
                          {"aux": hardlink}):
                with self.subTest(files=files), self.assertRaises(ValueError):
                    run_lammps(self.atoms, self.root / "invalid", [], executable=sys.executable,
                               extra_files=files)
            self.assertFalse((self.root / "invalid").exists())
            with self.assertRaisesRegex(ValueError, "before launch"):
                run_gpumd(self.atoms, self.root / "changed", ["potential nep.txt"],
                          self.source, executable=sys.executable, expected_sha256={"nep.txt": "0"*64})
            launch.assert_not_called()

    def test_metal_physical_clock_216_si_and_explicit_type_map(self):
        atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
        reference, dump = self.root / "ref.xyz", self.root / "traj.dump"
        with reference.open("w") as stream:
            dump_xyz(stream, atoms)
        dump.write_text("ITEM: UNITS\nmetal\n" + "".join(
            dump_frame(step, atoms, [1]*216, range(215, -1, -1)) for step in (0, 4, 8)))
        with self.assertRaisesRegex(ValueError, "type_map"):
            list(analyze_occupancy(dump, reference=reference))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            list(analyze_occupancy(dump, reference=reference, time_unit="fs", type_map=["Si"]))
        frames = list(analyze_occupancy(dump, reference=reference, type_map=["Si"]))
        self.assertEqual([frame.time_fs for frame in frames], [0, 0.5, 1.0])
        self.assertEqual([frame.antisite_count for frame in frames], [0, 0, 0])

    def test_gzip_magic_and_declared_lammps_clock_units(self):
        ref = self.root / "ref.xyz"
        with ref.open("w") as stream:
            dump_xyz(stream, self.atoms)
        for name in ("trajectory.dump.gz", "trajectory.dump"):
            for unit, expected in (("metal", 0.5), ("real", 0.0005), ("lj", None)):
                dump = self.root / name
                text = "ITEM: UNITS\n" + unit + "\n" + "".join(
                    dump_frame(i, self.atoms, [2, 1], [1, 0]) for i in (0, 4))
                dump.write_bytes(gzip.compress(text.encode()))
                with self.subTest(name=name, unit=unit):
                    if expected is None:
                        for override in (None, "fs"):
                            with self.assertRaisesRegex(ValueError, "unit"):
                                list(analyze_occupancy(dump, reference=ref, type_map=["Ge", "Te"],
                                                       time_unit=override))
                        continue
                    frames = list(analyze_occupancy(dump, reference=ref, type_map=["Ge", "Te"]))
                    self.assertEqual([frame.time_fs for frame in frames], [0, expected])
                    self.assertEqual([frame.antisite_count for frame in frames], [0, 0])
                    wrong = "fs" if unit == "metal" else "ps"
                    with self.assertRaisesRegex(ValueError, "conflicts"):
                        list(analyze_occupancy(dump, reference=ref, type_map=["Ge", "Te"],
                                               time_unit=wrong))

    def test_binary_mapping_and_antisite_identity_survive_dump_row_permutation(self):
        reference, dump = self.root / "ref.xyz", self.root / "traj.dump"
        with reference.open("w") as stream:
            dump_xyz(stream, self.atoms)
        exchanged = self.atoms.copy()
        exchanged.positions[:] = self.atoms.positions[::-1]
        dump.write_text("ITEM: UNITS\nmetal\n" + dump_frame(0, self.atoms, [2, 1], [1, 0])
                        + dump_frame(12, exchanged, [2, 1], [0, 1]))
        initial, swapped = analyze_occupancy(dump, reference=reference, type_map=["Ge", "Te"])
        self.assertEqual(initial.antisite_count, 0)
        self.assertEqual((swapped.time_fs, swapped.antisite_count), (1.5, 2))
        self.assertEqual(swapped.sites[0].reference_species, "Te")
        self.assertEqual(swapped.sites[0].species_counts, {"Ge": 1})
        self.assertEqual(swapped.sites[0].atom_ids, (2,))
        self.assertEqual(swapped.sites[1].atom_ids, (1,))
        with self.assertRaisesRegex(ValueError, "type_map"):
            list(analyze_occupancy(dump, reference=reference, type_map=["Te"]))
