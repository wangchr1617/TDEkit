import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ase import Atoms

from tdekit import TDESearch, inspect_job
from tdekit._job import prepare_job
from tdekit.cli import _exclusive_directory, run_job
from tdekit.core import dump_xyz


# Stand-ins only replace the native engine process. Exercise real shell-free
# launches, native trajectory readers, OVITO, receipts, hashing and recovery.
ENGINE = r'''
from pathlib import Path
import sys
root = Path(__file__).parent
counter = root / "calls"
with counter.open("a") as stream:
    stream.write(str(Path.cwd()) + "\n")
number = len(counter.read_text().splitlines())
if (root / "fail-at").exists() and number == int((root / "fail-at").read_text()):
    raise SystemExit(9)
damaged = ((root / "damage").exists() and
           number in list(map(int, (root / "damage").read_text().split())))
if Path("run.in").exists():
    commands = Path("run.in").read_text().splitlines()
    if any(line.startswith("dump_xyz") for line in commands):
        assert commands.count("ensemble nve") == 2
        assert commands[commands.index("run 1") + 1] == "ensemble nve"
        assert "dump_xyz 4 dump.xyz precision double velocity" in commands
    else:
        assert "dump_exyz 4 1 0" in commands
    assert Path("nep.txt").is_file()
    lines = Path("model.xyz").read_text().splitlines()
    with Path("dump.xyz").open("w") as dump:
        for time in (0, 0.5, 1):
            print(lines[0], file=dump)
            print(lines[1], "Time=" + str(time), "energy=-1.0", file=dump)
            for i, line in enumerate(lines[2:]):
                if damaged and i == 1 and time == 1:
                    fields = line.split()
                    fields[1:4] = ["1.1", "1.0", "1.0"]
                    line = " ".join(fields)
                print(line, file=dump)
    print("Finished running GPUMD.")
else:
    assert sys.argv[-2:] == ["-in", "in.lammps"]
    commands = Path("in.lammps").read_text()
    assert "dump_modify td sort id format float %.17g time yes units yes" in commands
    if "pair_style mliap unified" in commands:
        assert "pair_style mliap unified model-mliap_lammps.pt 0" in commands
        assert "pair_coeff * * Si" in commands
        assert Path("model-mliap_lammps.pt").is_file()
    else:
        assert "pair_coeff * * potential.sw Si" in commands
        assert Path("potential.sw").is_file()
    lines = Path("model.data").read_text().splitlines()
    p = next(i for i, line in enumerate(lines) if line.startswith("Atoms")) + 2
    v = lines.index("Velocities") + 2
    with Path("trajectory.dump").open("w") as dump:
        print("ITEM: UNITS\nmetal", file=dump)
        for step in (0, 4, 8):
            print(f"ITEM: TIME\n{step * 0.000125}\nITEM: TIMESTEP\n{step}", file=dump)
            print("ITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp", file=dump)
            print("0 10\n0 10\n0 10\nITEM: ATOMS id type x y z vx vy vz", file=dump)
            for i in (1, 0):
                print(lines[p+i], *lines[v+i].split()[1:], file=dump)
    print("Total wall time: 0:00:00")
'''


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class JobTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = self.root / "job.json"
        self.work = self.root / "work"
        self.script = self.root / "engine.py"
        self.script.write_text(ENGINE)
        self.atoms = Atoms("Si2", positions=[[1, 1, 1], [6, 6, 6]], cell=[10]*3, pbc=True)
        for name in ("structure.xyz", "reference.xyz"):
            with (self.root / name).open("w") as stream:
                dump_xyz(stream, self.atoms)
        self.potential = self.root / "potential"
        self.potential.write_text("nep4 1 Si\n")
        self.job = {
            "schema_version": 1, "kind": "tde_job", "engine": "gpumd", "mode": "single_direction",
            "command": [sys.executable, "-B", str(self.script)],
            "structure": "structure.xyz", "reference": "reference.xyz",
            "potential": {"style": "nep", "path": "potential", "sha256": digest(self.potential)},
            "sampling": "paired", "thermal_states": {"search": [self.state(1)],
                                                      "verify": [self.state(2)]},
            "directions": [{"direction_id": "Si-x", "pka": {"atom_id": 1, "element": "Si"},
                            "direction": {"basis": "crystal", "vector": [1, 0, 0]}}],
            "reduce_symmetry": False, "recoil_mode": "impulse", "energies_eV": [0.0, 1.0],
            "p_threshold": 0.5, "time_step_fs": 0.125, "dump_interval_steps": 4,
            "steps": 8, "cluster_cutoff_A": 3.0,
        }
        write_json(self.config, self.job)
        env = patch.dict(os.environ, {"TDEKIT_TRUSTED_RECEIPT": "", "TDEKIT_TRUSTED_SHA256": ""})
        env.start()
        self.addCleanup(env.stop)

    def state(self, number):
        source = self.root / f"state-{number}.xyz"
        atoms = self.atoms.copy()
        atoms.info["velocities"] = np.array([[0.00001*number, 0, 0], [0, 0, -0.00001*number]])
        with source.open("w") as stream:
            dump_xyz(stream, atoms)
        return {"repeat_id": f"sample-{number}", "path": source.name, "source": f"seed-{number}"}

    def run_config(self):
        write_json(self.config, self.job)
        return run_job(self.config, self.work)

    def calls(self):
        path = self.root / "calls"
        return len(path.read_text().splitlines()) if path.exists() else 0

    def single(self):
        self.job.update(mode="single_recoil", energies_eV=[1.0])
        self.job["thermal_states"]["verify"] = []

    def test_both_cli_entry_points_and_exact_reuse(self):
        self.single()
        for engine, style in (("gpumd", "nep"), ("lammps", "sw")):
            with self.subTest(engine=engine):
                self.job.update(engine=engine)
                self.job["potential"]["style"] = style
                write_json(self.config, self.job)
                work = self.root / f"work-{engine}"
                cmd = [sys.executable, "-B", "-m", "tdekit.cli", "--config", str(self.config),
                       "--work-dir", str(work)]
                run = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                previous = self.calls()
                summary = run_job(self.config, work)
                self.assertEqual(self.calls(), previous)
                self.assertEqual(summary["sample_times_fs"], [0, 0.5, 1])
                self.assertEqual(summary["n_completed"], 1)
                self.assertEqual(summary["engine"], engine)
                self.assertTrue(summary["exploratory"])
                self.assertFalse(summary["md_validated"])
                self.assertFalse(summary["irradiation_validated"])
                self.assertEqual(summary["directions"][0]["verification"]["status"], "not_requested")
                receipt = summary["records"][0]
                self.assertEqual(receipt["sha256"], digest(work / receipt["path"]))
                self.assertAlmostEqual(receipt["velocity_increment_energy_eV"], 1.0)
                self.assertGreater(receipt["kinetic_energy_change_eV"], 1.0)

    def test_independent_verification_nonmonotone_multiple_crossings(self):
        self.job.update(energies_eV=[0, 1, 3, 8], verify_energies_eV=[1, 8])
        (self.root / "damage").write_text("2 4 6")
        result = self.run_config()
        self.assertEqual((self.calls(), result["n_completed"]), (6, 6))
        row = result["directions"][0]
        self.assertEqual(row["status"], "multiple_crossings")
        self.assertTrue(row["observed_decrease"])
        self.assertEqual(row["upward_brackets_eV"], [[0, 1], [3, 8]])
        self.assertEqual(row["bracket_widths_eV"], [1, 5])
        self.assertIsNone(row["precision_eV"])
        self.assertEqual(row["clusters"][1]["histogram"], {"vacancy": {"1": 1},
                                                            "overoccupied": {"1": 1}})
        self.assertEqual([p["probability"] for p in row["points"]], [0, 1, 0, 1])
        self.assertAlmostEqual(row["points"][0]["wilson_95"][1], 0.7934506856)
        verify = row["verification"]
        self.assertEqual(verify["upward_brackets_eV"], [[1, 8]])
        self.assertEqual(verify["precision_eV"], 7)
        self.assertEqual([p["probability"] for p in verify["points"]], [0, 1])
        self.assertTrue(result["paired_across_points"])

    def test_independent_states_explicitly_assigned_by_direction_energy_and_stage(self):
        self.job.update(mode="direction_scan", sampling="independent")
        self.job["directions"].append({"direction_id": "Si-y", "pka": {"atom_id": 1, "element": "Si"},
                                        "direction": {"basis": "cartesian", "vector": [0, 1, 0]}})
        i = 0
        for phase in ("search", "verify"):
            rows = []
            for direction in ("Si-x", "Si-y"):
                for energy in (0, 1):
                    i += 1
                    rows.append({**self.state(i), "direction_id": direction, "energy_eV": energy})
            self.job["thermal_states"][phase] = rows
        result = self.run_config()
        self.assertEqual(len(result["directions"]), 2)
        self.assertEqual(len({r["thermal_sha256"] for r in result["records"]}), 8)
        self.assertFalse(result["paired_across_points"])
        self.assertEqual(result["directions"][1]["status"], "no_crossing")
        self.job["thermal_states"]["verify"].pop()
        with self.assertRaisesRegex(ValueError, "No verify"):
            self.run_config()

    def test_interrupt_99_of_100_reuses_exactly_98(self):
        # 2 directions x 5 energies x 5 independent repeats x 2 phases.
        self.job.update(mode="direction_scan", energies_eV=list(range(5)))
        self.job["directions"].append({"direction_id": "Si-y", "pka": {"atom_id": 2, "element": "Si"},
                                       "direction": {"basis": "crystal", "vector": [0, 1, 0]}})
        self.job["thermal_states"] = {"search": [self.state(i) for i in range(1, 6)],
                                      "verify": [self.state(i) for i in range(6, 11)]}
        (self.root / "fail-at").write_text("99")
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_config()
        partial = json.loads((self.work / "tde_summary.json").read_text())
        self.assertEqual(self.calls(), 99)
        self.assertEqual((partial["status"], partial["n_completed"]), ("incomplete", 98))
        self.assertEqual(len(list(self.work.rglob("complete-*.json"))), 98)
        missing = partial["directions"][1]["verification"]["points"][-1]
        self.assertEqual(missing["missing_repeats"], ["sample-9", "sample-10"])
        self.assertEqual(missing["n_valid"], 3)
        self.assertEqual(partial["directions"][1]["verification"]["status"], "incomplete")
        mtimes = {r["path"]: (self.work / r["path"]).stat().st_mtime_ns for r in partial["records"]}
        final = self.run_config()
        self.assertEqual(self.calls(), 101)  # 99 initial calls (one failed) and exactly two retries
        self.assertEqual((final["status"], final["n_completed"]), ("complete", 100))
        self.assertEqual(partial["records"], final["records"][:98])
        self.assertEqual(len({(r["direction_id"], r["energy_eV"], r["repeat_id"], r["stage"])
                              for r in final["records"]}), 100)
        for path, mtime in mtimes.items():
            self.assertEqual((self.work / path).stat().st_mtime_ns, mtime)
        self.assertEqual(final, self.run_config())
        self.assertEqual(self.calls(), 101)

    def test_missing_whole_point_is_unknown_not_a_zero_or_bracket(self):
        (self.root / "fail-at").write_text("2")
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_config()
        row = json.loads((self.work / "tde_summary.json").read_text())["directions"][0]
        self.assertEqual(row["status"], "incomplete")
        self.assertEqual(row["upward_brackets_eV"], [])
        self.assertEqual(row["points"][0]["probability"], 0)
        self.assertEqual(row["points"][1]["n_valid"], 0)
        self.assertIsNone(row["points"][1]["probability"])
        self.assertIsNone(row["points"][1]["wilson_95"])

    def test_damaged_or_incomplete_cases_rerun_in_new_attempts(self):
        result = self.run_config()
        old = [self.work / rec["path"] for rec in result["records"]]
        old[0].write_text("broken")
        (old[1].parent / "dump.xyz").unlink()
        (old[2].parent / "occupancy.json").write_text("{}")
        final = self.run_config()
        self.assertEqual(self.calls(), 7)
        self.assertEqual(old[0].read_text(), "broken")
        self.assertEqual((old[2].parent / "occupancy.json").read_text(), "{}")
        self.assertEqual(result["records"][-1], final["records"][-1])
        self.assertEqual(len(list(self.work.rglob("complete-*.json"))), 7)
        self.assertEqual(final, self.run_config())
        self.assertEqual(self.calls(), 7)

    def test_changed_inputs_and_racing_writer_leave_old_results_untouched(self):
        self.single()
        result = self.run_config()
        summary = self.work / "tde_summary.json"
        before = digest(summary)
        with _exclusive_directory(self.work), self.assertRaisesRegex(RuntimeError, "in use"):
            self.run_config()
        for key, new_value in (("p_threshold", 0.3), ("time_step_fs", 0.15),
                               ("energies_eV", [2]), ("recoil_mode", "replace")):
            previous = self.job[key]
            self.job[key] = new_value
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                self.run_config()
            self.job[key] = previous
        for name in ("reference.xyz", "structure.xyz", "state-1.xyz", "potential"):
            path = self.root / name
            old = path.read_bytes()
            path.write_bytes(old + b"\n")
            if name == "potential":
                self.job["potential"]["sha256"] = digest(path)
            with self.assertRaises(ValueError):
                self.run_config()
            path.write_bytes(old)
        self.assertEqual(digest(summary), before)
        self.assertEqual(self.calls(), 1)
        self.assertTrue((self.work / result["records"][0]["path"]).is_file())

    def test_hidden_duplicates_untrusted_flags_and_path_escape_rejected(self):
        for field in ("md_validated", "irradiation_validated", "exploratory"):
            self.job[field] = True
            with self.assertRaisesRegex(ValueError, "unsupported"):
                self.run_config()
            del self.job[field]
        self.job["extra_files"] = {"aux.dat": "../potential"}
        with self.assertRaisesRegex(ValueError, "relative file"):
            self.run_config()
        self.job["extra_files"] = {}
        other = self.root / "state-2.xyz"
        other.write_text((self.root / "state-1.xyz").read_text().replace("pbc=", "seed=888 pbc="))
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.run_config()
        self.assertEqual(self.calls(), 0)
        self.assertFalse(self.work.exists())

    def configure_mliap(self):
        self.single()
        self.job.update(engine="lammps")
        self.job["command"] += ["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos",
                                 "newton", "on", "neigh", "half"]
        model = self.root / "model.pt"
        model.write_bytes(b"opaque bytes, never deserialize in preflight")
        self.job["potential"] = {"style": "mliap", "path": "model.pt", "sha256": digest(model),
                                 "type_map": ["Si"], "manifest": "export_manifest.json"}
        manifest = {"schema_version": 1, "kind": "mace_potential", "interface": "mliap",
                    "model_sha256": "1"*64, "artifact_sha256": digest(model),
                    "artifact": "model.pt", "head": "default", "elements": ["Ge", "Si"],
                    "cutoff_A": 6.0, "accelerator": "kokkos", "dtype": "float64",
                    "md_validated": True, "irradiation_validated": True, "evidence": {}}
        manifest_path = self.root / "export_manifest.json"
        write_json(manifest_path, manifest)
        write_json(self.config, self.job)
        return model, manifest, manifest_path

    def test_job_compact_and_expanded_symmetry_never_reweight_trials(self):
        self.single()
        self.job.update(reduce_symmetry=True)
        compact = self.run_config()
        row, = compact["directions"]
        self.assertEqual(row["equivalent_count"], 12)
        self.assertEqual(len(row["equivalent_directions"]), 1)
        self.assertEqual(compact["n_completed"], 1)
        self.job["expand_equivalents"] = True
        self.work = self.root / "expanded"
        full = self.run_config()
        detail, = full["directions"]
        self.assertEqual(len(detail["equivalent_directions"]), row["equivalent_count"])
        self.assertEqual(full["n_completed"], 1)
        self.assertNotEqual(compact["input_sha256"], full["input_sha256"])

    def test_standalone_classical_styles_and_runtime_separation(self):
        self.single()
        self.job.update(engine="lammps")
        for style in ("eam", "eam/alloy", "eam/fs", "adp", "edip", "vashishta", "tersoff/mod"):
            self.job["potential"]["style"] = style
            write_json(self.config, self.job)
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                inspect_job(self.config)
            inspection = inspect_job(self.config, standalone=True)
            expected = "pair_coeff * * potential." + style.replace("/", "-")
            self.assertEqual(inspection["commands"][:2],
                             ["pair_style " + style, expected if style == "eam" else expected + " Si"])
        self.job["potential"]["style"] = "eam/alloy\nshell unwanted"
        write_json(self.config, self.job)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            inspect_job(self.config, standalone=True)
        self.job["potential"]["style"] = "sw"
        write_json(self.config, {**self.job, "standalone": True})
        with self.assertRaisesRegex(ValueError, "unsupported"):
            inspect_job(self.config)
        write_json(self.config, self.job)
        self.assertNotEqual(inspect_job(self.config)["input_sha256"],
                            inspect_job(self.config, standalone=True)["input_sha256"])
        with self.assertRaisesRegex(ValueError, "MACE"):
            run_job(self.config, self.work, standalone=True, trust_model_sha256="a"*64)
        with patch.dict(os.environ, {"TDEKIT_TRUSTED_SHA256": "a"*64}):
            with self.assertRaisesRegex(ValueError, "managed receipt"):
                inspect_job(self.config, standalone=True)
            with self.assertRaisesRegex(ValueError, "managed receipt"):
                run_job(self.config, self.work, standalone=True)
        self.assertEqual(self.calls(), 0)
        local = run_job(self.config, self.work, standalone=True)
        self.assertTrue(local["exploratory"])
        self.assertEqual(local["sources"]["runtime"], "standalone")
        with self.assertRaisesRegex(ValueError, "manifest|different|changed"):
            run_job(self.config, self.work)
        self.assertEqual(self.calls(), 1)

    def test_standalone_multielement_mace_trust_and_gpu_cpu_profiles(self):
        model, manifest, path = self.configure_mliap()
        self.atoms.set_chemical_symbols(["Te", "Ge"])
        for name in ("structure.xyz", "reference.xyz"):
            with (self.root / name).open("w") as stream:
                dump_xyz(stream, self.atoms)
        self.job["directions"][0]["pka"]["element"] = "Te"
        self.job["thermal_states"]["search"] = [self.state(1)]
        self.job["potential"]["type_map"] = ["Ge", "Te"]
        self.job["command"][6] = "2"
        manifest.update(elements=["Te", "Si", "Ge"], dtype="float32")
        write_json(path, manifest)
        write_json(self.config, self.job)
        with self.assertRaisesRegex(ValueError, "manifest"):
            inspect_job(self.config)
        inspected = inspect_job(self.config, standalone=True)
        self.assertIn("pair_coeff * * Ge Te", inspected["commands"])
        for invalid in (None, digest(path), "0"*64):
            with self.assertRaisesRegex(ValueError, "trust-model"):
                run_job(self.config, self.work, standalone=True, trust_model_sha256=invalid)
        write_json(path, {**manifest, "elements": ["Si", "Te"]})
        with self.assertRaisesRegex(ValueError, "manifest"):
            inspect_job(self.config, standalone=True)
        write_json(path, {**manifest, "accelerator": "cpu"})
        with self.assertRaisesRegex(ValueError, "Kokkos"):
            inspect_job(self.config, standalone=True)
        write_json(path, manifest)
        command = self.job["command"]
        for bad in (command[:3], command + ["-kokkos", "off"], command[:-1] + ["full"]):
            write_json(self.config, {**self.job, "command": bad})
            with self.assertRaisesRegex(ValueError, "Kokkos|kokkos"):
                inspect_job(self.config, standalone=True)
        self.assertEqual(self.calls(), 0)
        self.assertFalse(self.work.exists())
        # The stub only validates staged commands and echoes coordinates.
        self.script.write_text(ENGINE.replace('"pair_coeff * * Si"', '"pair_coeff * * Ge Te"'))
        write_json(self.config, self.job)
        args = [sys.executable, "-B", "-m", "tdekit.cli", "--config", str(self.config),
                "--work-dir", str(self.work), "--standalone", "--trust-model-sha256", digest(model)]
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        local = run_job(self.config, self.work, standalone=True, trust_model_sha256=digest(model))
        self.assertEqual(self.calls(), 1)
        self.assertTrue(local["exploratory"])
        self.assertFalse(local["md_validated"] or local["irradiation_validated"])
        self.assertEqual(local["directions"][0]["pka"]["element"], "Te")
        with self.assertRaisesRegex(ValueError, "trust-model"):
            run_job(self.config, self.work, standalone=True)
        self.job["potential"]["style"] = "libtorch"
        manifest.update(interface="libtorch", accelerator="cpu")
        write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "Kokkos"):
            self._inspect_local_config()
        self.job["command"] = command[:3]
        local = self._inspect_local_config()
        self.assertIn("pair_coeff * * model-lammps.pt Ge Te", local["commands"])
        self.assertEqual(local["sources"]["before_read"], ["atom_modify map yes", "newton on"])
        with self.assertRaises(ValueError):
            inspect_job(self.config)
        self.script.write_text(ENGINE.replace(
            'if "pair_style mliap unified" in commands:',
            'if "pair_style mace" in commands:\n'
            '        assert commands.index("atom_modify map yes") < commands.index("read_data")\n'
            '        assert "pair_coeff * * model-lammps.pt Ge Te" in commands\n'
            '        assert Path("model-lammps.pt").is_file()\n'
            '    elif "pair_style mliap unified" in commands:'))
        cpu = run_job(self.config, self.root / "cpu", standalone=True, trust_model_sha256=digest(model))
        self.assertTrue(cpu["exploratory"])
        self.assertEqual(self.calls(), 2)

    def _inspect_local_config(self):
        write_json(self.config, self.job)
        return inspect_job(self.config, standalone=True)

    def test_preflight_cannot_load_or_authorize_arbitrary_mliap(self):
        model, manifest, manifest_path = self.configure_mliap()
        inspected = inspect_job(self.config)
        self.assertEqual(inspected["artifact_sha256"], digest(model))
        self.assertIn("pair_coeff * * Si", inspected["commands"])
        with self.assertRaisesRegex(ValueError, "trusted site"):
            run_job(self.config, self.work)
        site = tempfile.TemporaryDirectory()
        self.addCleanup(site.cleanup)
        trusted = Path(site.name).resolve() / "receipt.json"
        receipt = {"schema_version": 1, "kind": "tde_validation", "execution_allowed": True,
                   "input_sha256": inspected["input_sha256"], "artifact_sha256": digest(model),
                   "md_validated": True, "irradiation_validated": False, "evidence": {"id": "test"}}
        write_json(trusted, receipt)
        with patch.dict(os.environ, {"TDEKIT_TRUSTED_RECEIPT": str(trusted),
                                     "TDEKIT_TRUSTED_SHA256": digest(trusted)}):
            flags = prepare_job(self.config).validate()
            self.assertTrue(flags["exploratory"])
            self.assertTrue(flags["md_validated"])
            self.assertFalse(flags["irradiation_validated"])
            self.job["energies_eV"] = [2]
            with self.assertRaisesRegex(ValueError, "does not authorize"):
                self.run_config()
            trusted.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                self.run_config()
        manifest["elements"] = ["Ge"]
        write_json(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "manifest"):
            inspect_job(self.config)
        self.assertEqual(self.calls(), 0)

    def test_approved_mliap_staging_and_resume_require_the_same_external_receipt(self):
        model, _, _ = self.configure_mliap()
        inspected = inspect_job(self.config)
        self.assertEqual(inspected["sources"]["structure"]["composition"], {"Si": 2})
        site = tempfile.TemporaryDirectory()
        self.addCleanup(site.cleanup)
        approved = Path(site.name).resolve() / "valid.json"
        receipt = {"schema_version": 1, "kind": "tde_validation", "execution_allowed": True,
                   "input_sha256": inspected["input_sha256"], "artifact_sha256": digest(model),
                   "md_validated": True, "irradiation_validated": True,
                   "evidence": {"id": "synthetic-receipt-for-mocked-engine"}}
        write_json(approved, receipt)
        env = {"TDEKIT_TRUSTED_RECEIPT": str(approved), "TDEKIT_TRUSTED_SHA256": digest(approved)}
        with patch.dict(os.environ, env):
            result = self.run_config()
            self.assertTrue(result["md_validated"])
            self.assertTrue(result["irradiation_validated"])
            self.assertFalse(result["credibility"]["threshold_established"])
            self.assertTrue(result["credibility"]["exploratory"])
            self.assertTrue(result["exploratory"])
            self.assertEqual(result, self.run_config())
            # Pre-release v1 summaries used the receipt's flag even when
            # the nested statistical assessment remained exploratory.
            from tdekit._files import atomic_json
            path = self.work / "tde_summary.json"
            legacy = {**result, "exploratory": False}
            for nested in (True, False):
                if not nested:
                    legacy.pop("credibility")
                atomic_json(path, legacy)
                previous = digest(path)
                self.assertEqual(self.run_config(), legacy)
                self.assertEqual(digest(path), previous)
            atomic_json(path, {**legacy, "md_validated": False})
            self.assertEqual(self.run_config(), result)
            self.assertEqual(self.calls(), 1)
        with self.assertRaisesRegex(ValueError, "trusted site"):
            self.run_config()
        inside = self.root / "invalid.json"
        inside.write_bytes(approved.read_bytes())
        linked = approved.with_name("symlink")
        linked.symlink_to(approved)
        for invalid in (inside, linked):
            with patch.dict(os.environ, {**env, "TDEKIT_TRUSTED_RECEIPT": str(invalid)}):
                with self.assertRaisesRegex(ValueError, "external"):
                    self.run_config()
        os.link(approved, approved.with_name("alias"))
        with patch.dict(os.environ, env), self.assertRaisesRegex(ValueError, "unlinked"):
            self.run_config()
        self.assertEqual(self.calls(), 1)

    def test_gpumd_adapter_keeps_documented_zero_time_legacy_command(self):
        search = TDESearch(self.root)
        count, label = search.run_cascade_simulation(
            0, input_file=self.root / "state-1.xyz", index=0, mode="impulse", clean=False,
            executable=self.job["command"], nep_path=self.potential,
            run_in=["potential nep.txt", "ensemble nve", "time_step 0", "dump_exyz 1",
                    "run 1", "time_step 0.125", "dump_exyz 4", "run 8"])
        self.assertEqual(count, 0)
        data = json.loads((search.work_dir / f"{label}.json").read_text())
        self.assertEqual(data["sample_times_fs"], [0, 0.5, 1])
        self.assertEqual(data["velocity_increment_energy_ev"], 0.0)

    def test_managed_paths_for_preflight_and_cli_cannot_opt_into_shared_inputs(self):
        from contextlib import redirect_stderr
        from io import StringIO

        from tdekit.cli import main

        for engine, style in (("gpumd", "nep"), ("lammps", "sw")):
            self.job.update(engine=engine)
            self.job["potential"].update(style=style)
            write_json(self.config, self.job)
            self.assertEqual(prepare_job(self.config).backend.input_policy, "managed")
            for key, value in (("input_policy", "trusted"), ("runtime", "trusted")):
                with self.subTest(engine=engine, key=key):
                    write_json(self.config, {**self.job, key: value})
                    with self.assertRaisesRegex(ValueError, "unsupported"):
                        inspect_job(self.config)
                    with redirect_stderr(StringIO()):
                        self.assertEqual(main(["--config", str(self.config),
                                               "--work-dir", str(self.work)]), 1)
            for kind in ("soft", "hard"):
                link = self.root / f"{engine}-{kind}"
                if kind == "soft":
                    link.symlink_to(self.potential)
                else:
                    os.link(self.potential, link)
                with self.subTest(engine=engine, kind=kind):
                    write_json(self.config, {**self.job, "potential": {
                        **self.job["potential"], "path": link.name}})
                    with self.assertRaises(ValueError):
                        inspect_job(self.config)
                    with redirect_stderr(StringIO()):
                        self.assertEqual(main(["--config", str(self.config),
                                               "--work-dir", str(self.work)]), 1)
                link.unlink()
        self.assertFalse(self.work.exists())
        self.assertEqual(self.calls(), 0)

    def test_managed_profile_rejects_command_overrides_and_unvalidated_model_variants(self):
        _, manifest, path = self.configure_mliap()
        command = self.job["command"]
        for override in (command + ["-suffix", "gpu"], command + ["-kokkos", "off"],
                         command + ["-pk", "kokkos", "neigh", "full"],
                         command[:3] + ["-package", "gpu", "2"] + command[3:],
                         [*command[:6], "2", *command[7:]]):
            with self.subTest(override=override):
                write_json(self.config, {**self.job, "command": override})
                with self.assertRaisesRegex(ValueError, "Kokkos"):
                    inspect_job(self.config)
        write_json(self.config, self.job)
        for key, value in (("accelerator", "gpu"), ("dtype", "float32"), ("cutoff_A", True)):
            with self.subTest(key=key):
                write_json(path, {**manifest, key: value})
                with self.assertRaises(ValueError):
                    inspect_job(self.config)
        self.assertFalse(self.work.exists())
        self.assertEqual(self.calls(), 0)

    def test_standalone_mace_builds_v1_fields_without_changing_trust(self):
        from tdekit import standalone_mace

        model, manifest, path = self.configure_mliap()

        def fields(gpus, expected=digest(model)):
            return standalone_mace(self.root, path.name, elements=["Si"],
                                   artifact_sha256=expected, executable=sys.executable, gpus=gpus)

        self.assertEqual(fields(1)["command"], [sys.executable, *self.job["command"][3:]])
        self.assertEqual(fields(1)["potential"], self.job["potential"])
        self.job.update(fields(2))
        self.assertEqual(self.job["command"][4], "2")
        self._inspect_local_config()
        with self.assertRaisesRegex(ValueError, "trust-model"):
            run_job(self.config, self.work, standalone=True)
        with patch.dict(os.environ, {"TDEKIT_TRUSTED_SHA256": "1"*64}):
            with self.assertRaisesRegex(ValueError, "managed receipt"):
                fields(1)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fields(1, digest(path))
        for invalid in (0, True, -1, 1.5):
            with self.assertRaisesRegex(ValueError, "GPU count"):
                fields(invalid)
        manifest.update(interface="libtorch")
        write_json(path, manifest)
        self.job.update(fields(1))
        self.assertNotIn("-pk", self.job["command"])
        self._inspect_local_config()
        write_json(path, {**manifest, "accelerator": "cpu"})
        with self.assertRaisesRegex(ValueError, "CPU"):
            fields(1)
        self.job.update(fields(0))
        self.assertEqual(self.job["command"], [sys.executable])
        self._inspect_local_config()
        self.assertEqual(self.calls(), 0)
        self.assertFalse(self.work.exists())

    def test_mace_adapter_and_cli_preflight_are_inert(self):
        from tdekit import mace_potential

        model, manifest, path = self.configure_mliap()
        for species, expected in ((["Mo"], digest(model)), (["Si"], digest(path))):
            with self.assertRaises(ValueError):
                mace_potential(self.root, path.name, elements=species, artifact_sha256=expected)
        self.assertEqual(mace_potential(self.root, path.name, elements=["Si", "Si"],
                                        artifact_sha256=digest(model)), self.job["potential"])
        command = [sys.executable, "-m", "tdekit.cli", "--inspect", "--standalone",
                   "--config", str(self.config)]
        inspected = json.loads(subprocess.check_output(command, text=True))
        self.assertEqual(inspected, inspect_job(self.config, standalone=True))
        self.assertEqual(self.calls(), 0)
        self.assertFalse(self.work.exists())
        write_json(path, {**manifest, "artifact": "../model.pt"})
        with self.assertRaises(ValueError):
            mace_potential(self.root, path.name, elements=["Si"], artifact_sha256=digest(model))

    def test_preflight_reports_unconstrained_initial_temperature_outside_identity(self):
        from ase import units
        from tdekit._files import fingerprint

        inspected = inspect_job(self.config)
        self.assertEqual(inspected["cell_A"], self.atoms.cell.array.tolist())
        for stage, scale in (("search", 1), ("verify", 2)):
            self.atoms.set_velocities(np.array([[1, 0, 0], [0, 0, -1]]) * (scale * 1e-5 / units.fs))
            temp, = inspected["thermal_temperatures_K"][stage]
            self.assertAlmostEqual(temp, self.atoms.get_temperature())
        self.assertEqual(inspected["input_sha256"], fingerprint({
            "config": self.job, "sources": inspected["sources"], "commands": inspected["commands"],
            "directions": prepare_job(self.config).directions, "protocol": 1}))
        self.assertNotIn("thermal_temperatures_K", inspected["sources"])

    def test_feedback_strips_labels_checks_evidence_and_rejects_verify(self):
        from ase.io import read
        from tdekit import export_feedback

        result = self.run_config()
        row = result["records"][0]
        verify = result["records"][-1]
        folder = self.root / "candidates"

        def select(case=row, reason="short_range", uncertainty=None):
            return export_feedback(self.work, folder, case_sha256=case["sha256"],
                                   seed=1, selections={1: (reason, uncertainty)})

        with self.assertRaisesRegex(ValueError, "search"):
            select(verify)
        with self.assertRaisesRegex(ValueError, "uncertainty"):
            select(reason="uncertain")
        self.assertFalse(folder.exists())
        data = select()
        xyz = folder / "candidates.extxyz"
        self.assertEqual(digest(xyz), data["dataset_sha256"])
        self.assertEqual(data["split"], "candidate")
        frame, = data["frames"]
        self.assertEqual(frame["source_frame"], 1)
        self.assertAlmostEqual(frame["min_distance_A"], np.sqrt(75))
        self.assertAlmostEqual(frame["time_fs"], 0.5)
        candidate = read(xyz)
        self.assertEqual(set(candidate.arrays), {"numbers", "positions"})
        self.assertFalse(candidate.info)
        self.assertIsNone(candidate.calc)
        with self.assertRaisesRegex(ValueError, "new feedback"):
            select()
        folder = self.root / "other"
        trajectory = (self.work / row["path"]).parent / "occupancy.xyz"
        trajectory.write_bytes(trajectory.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Trajectory"):
            select()
        self.assertFalse(folder.exists())

    def test_reopening_complete_v1_preserves_exact_historical_digest(self):
        from tdekit import assess_credibility
        from tdekit._files import atomic_json

        self.single()
        result = self.run_config()
        assessment = result.pop("credibility")
        self.assertFalse(assessment["threshold_established"])
        path = self.work / "tde_summary.json"
        atomic_json(path, result)
        previous = digest(path)
        self.assertEqual(self.run_config(), result)
        self.assertEqual(assess_credibility(result), assessment)
        self.assertEqual(digest(path), previous)
        self.assertEqual(self.calls(), 1)

    def test_feedback_orders_frames_and_checks_potential_provenance(self):
        from tdekit import export_feedback

        self.single()
        result = self.run_config()
        row = result["records"][0]
        options = dict(case_sha256=row["sha256"], seed=1,
                       selections={2: ("uncertain", 0.1), 0: ("high_energy", None)})
        feedback = export_feedback(self.work, self.root / "candidates", **options)
        self.assertEqual([entry["source_frame"] for entry in feedback["frames"]], [0, 2])
        self.assertEqual([entry["time_fs"] for entry in feedback["frames"]], [0, 1])
        result["sources"]["potential"]["sha256"] = "0"*64
        write_json(self.work / "tde_summary.json", result)
        with self.assertRaisesRegex(ValueError, "binding"):
            export_feedback(self.work, self.root / "other", **options)
