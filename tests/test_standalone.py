"""Independent API compatibility and strict analysis boundaries."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ase import Atoms

from tdekit import TDESearch, generate_direction_table, generate_uniform_direction_table
from tdekit.core import dump_xyz
from tdekit.recoil import GPUMDBackend
from tdekit.tde import generate_crystal_directions, generate_uniform_directions


class StandaloneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.atoms = Atoms("Si2", positions=[[1, 1, 1], [3, 3, 3]], cell=[6] * 3, pbc=True)
        self.atoms.info["velocities"] = np.zeros((2, 3))
        self.restart = self.root / "restart.xyz"
        with self.restart.open("w") as stream:
            dump_xyz(stream, self.atoms)
        self.nep = self.root / "input.nep"
        self.nep.write_text("nep4 1 Si\n")

    def test_custom_gpumd_without_dump_preserves_input_and_is_not_validated(self):
        search = TDESearch(self.root)
        for steps in (["run 10"], ["time_step 0.1", "run 8"],
                      ["time_step 0.05 0.01", "dump_restart 5", "run 10"],
                      ["time_step 0.1", "dump_exyz 4", "run 8"]):
            commands = ["potential nep.txt", "ensemble nve", *steps]
            with self.subTest(steps=steps), patch("subprocess.run") as launch:
                count, label = search.run_cascade_simulation(
                    1, input_file=self.restart, index=0, mode="impulse", clean=False,
                    defects_analysis=False, executable=sys.executable, nep_path=self.nep,
                    run_in=commands)
                launch.assert_called_once()
                self.assertFalse(launch.call_args.kwargs["shell"])
                self.assertEqual(count, -1)
                case = search.work_dir / label
                self.assertEqual((case / "run.in").read_text().splitlines(), commands)
                self.assertFalse((case / "recoil.json").exists())
                self.assertFalse((case / "occupancy.json").exists())
                record = json.loads((search.work_dir / f"{label}.json").read_text())
                self.assertIsNone(record["frenkel_pairs"])
                self.assertEqual(record["status"], "engine_only")
                self.assertAlmostEqual(record["velocity_increment_energy_ev"], 1)
                self.assertNotIn("sample_times_fs", record)

    def test_local_nep_staged_before_launch_for_historical_relative_spellings(self):
        from tdekit.core import run_gpumd

        previous = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)
        Path("nep.txt").symlink_to(self.nep)
        search = TDESearch(self.root)

        def check_launch(*args, cwd, **kwargs):
            copy = Path(cwd) / "nep.txt"
            self.assertTrue(copy.is_file())
            self.assertFalse(copy.is_symlink() or copy.samefile(self.nep))
            self.assertEqual(copy.read_bytes(), self.nep.read_bytes())
            self.assertEqual((Path(cwd) / "run.in").read_text().splitlines(), commands)

        for i, name in enumerate(("nep.txt", "./nep.txt", "././nep.txt", ".//./nep.txt", None)):
            commands = ["ensemble nve", "run 2"]
            if name is not None:
                commands.insert(0, f"potential {name} # local")
            with self.subTest(name=name), patch("subprocess.run", side_effect=check_launch) as launch:
                run_gpumd(self.atoms, self.root / f"direct-{i}", commands,
                          executable=sys.executable)
                count, _ = search.run_cascade_simulation(
                    1, input_file=self.restart, index=0, mode="impulse", clean=False,
                    defects_analysis=False, run_in=commands, executable=sys.executable)
                self.assertEqual(count, -1)
                if name is not None:
                    run_gpumd(self.atoms, self.root / f"trusted-{i}", iter(commands),
                              input_policy="trusted", executable=sys.executable)
                self.assertEqual(launch.call_count, 3 if name is not None else 2)

    def test_managed_gpumd_never_discovers_a_potential_from_cwd(self):
        from tdekit.core import run_gpumd

        previous = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)
        Path("nep.txt").write_text("unrelated ambient potential")
        options = {"executable": sys.executable, "input_policy": "managed"}
        with patch("subprocess.run") as launch:
            for i, name in enumerate(("nep.txt", "./nep.txt", "././nep.txt", ".//./nep.txt",
                                      "../nep.txt", str(self.nep))):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "explicit"):
                    run_gpumd(self.atoms, self.root / f"bad-{i}", [f"potential {name}"], **options)
            launch.assert_not_called()
            with self.assertRaisesRegex(ValueError, "explicit"):
                run_gpumd(self.atoms, self.root / "escape", ["potential ../nep.txt"],
                          self.nep, **options)
            run_gpumd(self.atoms, self.root / "empty", ["run 2"], **options)
            self.assertFalse((self.root / "empty" / "nep.txt").exists())
            run_gpumd(self.atoms, self.root / "pinned", ["potential ./nep.txt"],
                      self.nep, **options)
            self.assertEqual((self.root / "pinned" / "nep.txt").read_bytes(), self.nep.read_bytes())
            run_gpumd(self.atoms, self.root / "aux", ["potential ./other.nep"],
                      extra_files={"other.nep": self.nep}, **options)
            self.assertEqual((self.root / "aux" / "other.nep").read_bytes(), self.nep.read_bytes())
            self.assertFalse((self.root / "aux" / "nep.txt").exists())
            self.assertEqual(launch.call_count, 3)

    def test_explicit_gpumd_backend_skips_dump_only_without_analysis(self):
        backend = GPUMDBackend(["potential nep.txt", "run 5"], self.nep, sys.executable)
        search = TDESearch(self.root, backend=backend)
        with patch("subprocess.run") as launch:
            count, label = search.run_cascade_simulation(1, input_file=self.restart,
                                                         defects_analysis=False)
            self.assertEqual(count, -1)
            self.assertFalse((search.work_dir / label).exists())
            with self.assertRaises(ValueError):
                search.run_cascade_simulation(1, input_file=self.restart)
            with self.assertRaises(ValueError):
                search.run_cascade_simulation(1, input_file=self.restart, sample_times_fs=[2, 3])
            launch.assert_called_once()

    def test_historical_defaults_and_explicit_full_sphere(self):
        legacy = generate_direction_table(1)
        self.assertEqual(len(legacy), 13)
        self.assertEqual(legacy, generate_direction_table(1, mode="legacy"))
        self.assertEqual(len(generate_crystal_directions(1)), 13)
        full = generate_direction_table(1, mode="full")
        self.assertEqual(len(full), 26)
        self.assertIn((-1, 0, 0), [row[:3] for row in full])
        self.assertNotIn((-1, 0, 0), [row[:3] for row in legacy])
        hemisphere = generate_uniform_direction_table(100)
        sphere = generate_uniform_direction_table(100, mode="full")
        self.assertEqual(len(hemisphere), 50)
        self.assertEqual(len(generate_uniform_directions(100)), 50)
        self.assertEqual(hemisphere, generate_uniform_direction_table(100, mode="legacy"))
        self.assertEqual(len(sphere), 100)
        self.assertEqual(hemisphere, [row for row in sphere if row[2] >= 0])
        for function in (generate_direction_table, generate_uniform_direction_table):
            with self.assertRaises(ValueError):
                function(1, mode="symmetry")
            with self.assertRaises(ValueError):
                function(1, mode="typo")

    def test_symmetry_requires_the_actual_structure_and_pka_site(self):
        # A polar binary with no inversion at either site retains both signs.
        atoms = Atoms("GeTe", scaled_positions=[[0, 0, 0], [0.19, 0.23, 0.37]],
                      cell=[[3, 0, 0], [0.3, 5, 0], [0.6, 0.7, 7]], pbc=True)
        table = generate_direction_table(1, mode="symmetry", atoms=atoms, atom_id=1)
        self.assertEqual(table, generate_direction_table(1, mode="full", cell=atoms.cell))
        self.assertEqual(len(generate_uniform_direction_table(
            8, mode="symmetry", atoms=atoms, atom_id=2)), 8)
        cubic = Atoms("Si", scaled_positions=[[0, 0, 0]], cell=[5] * 3, pbc=True)
        self.assertEqual(len(generate_direction_table(
            1, mode="symmetry", atoms=cubic, atom_id=1)), 3)
        with self.assertRaises(ValueError):
            generate_direction_table(1, mode="symmetry", atoms=cubic, atom_id=0)

    def test_trusted_snapshot_and_managed_rejection(self):
        from tdekit.core import run_gpumd
        from tdekit.lammps import run_lammps

        for kind in ("soft", "hard"):
            source = self.root / f"{kind}.nep"
            source.write_text("nep4 1 Si\n")
            link = self.root / f"{kind}.link"
            if kind == "soft":
                link.symlink_to(source)
            else:
                os.link(source, link)
            native = self.root / f"{kind}-native"
            auxiliary = self.root / f"{kind}-auxiliary"
            with self.subTest(kind=kind), patch("subprocess.run") as launch:
                run_gpumd(self.atoms, native, ["potential nep.txt"], link,
                          executable=sys.executable)
                run_lammps(self.atoms, auxiliary, [], executable=sys.executable,
                           extra_files={"force.dat": link}, input_policy="trusted")
                self.assertEqual(launch.call_count, 2)
                source.write_text("changed after launch")
                for copy in (native / "nep.txt", auxiliary / "force.dat"):
                    self.assertFalse(copy.is_symlink())
                    self.assertFalse(copy.samefile(source))
                    self.assertEqual(copy.stat().st_nlink, 1)
                    self.assertEqual(copy.read_text(), "nep4 1 Si\n")
                for policy in ("managed", "typo", False):
                    output = self.root / f"{kind}-{policy}"
                    with self.assertRaises(ValueError):
                        run_gpumd(self.atoms, output, ["potential nep.txt"], link,
                                  executable=sys.executable, input_policy=policy)
                    self.assertFalse(output.exists())
                with self.assertRaises(ValueError):
                    run_lammps(self.atoms, self.root / f"{kind}-managed", [],
                               executable=sys.executable, extra_files={"force.dat": link},
                               input_policy="managed")
                self.assertEqual(launch.call_count, 2)

    def test_trusted_inputs_still_reject_non_files_and_overwrites(self):
        from tdekit.core import run_gpumd

        with patch("subprocess.run") as launch:
            for source in (self.root, self.root / "missing"):
                with self.assertRaises((OSError, ValueError)):
                    run_gpumd(self.atoms, self.root / "bad", ["potential nep.txt"], source,
                              executable=sys.executable, input_policy="trusted")
            with self.assertRaises(ValueError):
                run_gpumd(self.atoms, self.root / "bad", [], executable=sys.executable,
                          extra_files={"model.xyz": self.nep}, input_policy="trusted")
            launch.assert_not_called()

    def test_six_argument_recoil_result_and_legacy_callback(self):
        from types import SimpleNamespace

        from tdekit.defects_analyzer import count_defects
        from tdekit.recoil import RecoilResult

        result = RecoilResult(self.root, "user", "explicit_id", (), 1.0, 2.0)
        self.assertIsNone(result.pka_kinetic_energy_change_ev)
        self.assertIsNone(result.final_pka_energy_ev)
        data = SimpleNamespace(attributes={"WignerSeitz.vacancy_count": 2,
                                           "WignerSeitz.interstitial_count": 2})
        self.assertIsNone(count_defects(7, data))
        self.assertEqual(data.attributes["Timestep"], 7)
        self.assertEqual(data.attributes["Frenkel_pairs"], 2)

    def test_external_ovito_uses_a_file_with_no_tdekit_install(self):
        search = TDESearch(self.root, ovito_command=["ovitos", "-I"])
        with patch("subprocess.run") as launch:
            search.run_defects_analyzer(1, self.root, "case")
        command = launch.call_args.args[0]
        self.assertEqual(command[:2], ["ovitos", "-I"])
        script = Path(command[2])
        self.assertTrue(script.is_absolute() and script.is_file())
        self.assertEqual(script.name, "defects_analyzer.py")
        self.assertFalse(launch.call_args.kwargs["shell"])

    def test_snapshot_pins_the_resolved_target_and_checks_for_replacement(self):
        from tdekit._execution import stage_files, validate_extra_files

        link = self.root / "alias"
        link.symlink_to(self.nep)
        pinned = validate_extra_files({"copy": link}, input_policy="trusted")
        link.unlink()
        link.symlink_to(self.restart)
        stage_files(self.root, pinned)
        self.assertEqual((self.root / "copy").read_bytes(), self.nep.read_bytes())
        with self.assertRaises(FileExistsError):
            stage_files(self.root, pinned)
        self.nep.write_text("different bytes")
        with self.assertRaisesRegex(ValueError, "changed"):
            stage_files(self.root, pinned)
        self.assertEqual((self.root / "copy").read_bytes(), b"nep4 1 Si\n")


@unittest.skipUnless(importlib.util.find_spec("ovito"), "requires OVITO")
class ExternalOvitoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.atoms = Atoms("Si2", positions=[[1, 1, 1], [4, 4, 4]], cell=[8] * 3, pbc=True)
        self.damaged = self.atoms.copy()
        self.damaged.positions[1] = [1.2, 1, 1]
        # Simulate an existing ovitos installation outside the TDEkit environment.
        launcher = self.root / "bare.py"
        launcher.write_text(
            "import runpy, sys\n"
            "sys.modules['ase'] = sys.modules['tdekit'] = None\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n")
        self.command = [sys.executable, "-I", "-B", str(launcher)]

    def test_historical_dump_only_summary_and_repeated_analysis(self):
        case = self.root / "case"
        case.mkdir()
        with (case / "dump.xyz").open("w") as stream:
            for atoms in (self.atoms, self.damaged):
                dump_xyz(stream, atoms)
        search = TDESearch(self.root, ovito_command=self.command)
        search.run_defects_analyzer(3.0, self.root, "case", output_dir=case)
        self.assertEqual(search.read_frenkel_pairs(case), 1)
        self.assertFalse((case / "occupancy.json").exists())
        with (case / "model.xyz").open("w") as stream:
            dump_xyz(stream, self.atoms)
        search.run_defects_analyzer(4.0, self.root, "case", output_dir=case)
        self.assertEqual((case / "final_defect_summary.txt").read_text(),
                         "Timestep\tFrenkel_pairs\n1\t1\n")
        self.assertEqual((self.root / "defect_evolution_history.txt").read_text(),
                         "Energy(eV)\tTimestep\tFrenkel_pairs\n3.0000\t1\t1\n4.0000\t1\t1\n")

    def test_external_strict_analysis_uses_the_independent_reference_and_clock(self):
        from tdekit._analysis import analyze_recoil
        from tdekit.recoil import RecoilFrame, RecoilResult

        frames = tuple(RecoilFrame(time, self.damaged, np.arange(1, 3), np.zeros((2, 3)))
                       for time in (0.0, 0.5))
        result = RecoilResult(self.root, "user", "explicit_id", frames, 0.0, 0.0)
        counts = analyze_recoil(result, self.atoms, ovito_command=self.command,
                                cluster_cutoff_angstrom=2.5, describe_clusters=True)
        self.assertEqual([frame.time_fs for frame in counts], [0.0, 0.5])
        self.assertEqual([frame.excess_atom_count for frame in counts], [1, 1])
        self.assertEqual([len(frame.clusters) for frame in counts], [2, 2])
        self.assertTrue((self.root / "occupancy.json").is_file())
        self.assertFalse((self.root / "defect_evolution_history.txt").exists())
