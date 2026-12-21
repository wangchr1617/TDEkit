import csv
from dataclasses import asdict
import hashlib
import json
import numpy as np
import random
import shutil
import subprocess
import sys
import time
from itertools import combinations_with_replacement as combinations_with_replacement, product
from math import gcd
from pathlib import Path
from typing import List, Tuple, Union, Optional, Sequence
from .core import center_site, run_cascade, run_relax, select_pka
from .directions import cartesian_direction, direction_orbits
from ._analysis import analyze_recoil
from ._execution import resolve_command
from .defects_analyzer import write_legacy_summary
from .recoil import GPUMDBackend, RecoilBackend, RecoilEvent, _prepare_recoil, run_recoil
from .states import match_structure, read_state, thermal_fingerprint

# 定义通用的路径类型
PathLike = Union[str, Path]


def _select_directions(vectors, mode, basis, atoms, atom_id, symprec):
    if mode == "legacy":
        # Historical sampling convention only. It does not test crystal symmetry.
        if basis == "crystal":
            return [v for v in vectors if v[::-1] > (0, 0, 0)]
        return [v for v in vectors if v[2] >= 0]
    if mode == "full":
        return vectors
    if mode != "symmetry":
        raise ValueError("Expected mode='legacy', 'full' or 'symmetry'")
    if atoms is None or type(atom_id) is not int or not 1 <= atom_id <= len(atoms):
        raise ValueError("Symmetry mode requires atoms and a 1-based PKA atom_id")
    pka = {"atom_id": atom_id, "element": atoms[atom_id - 1].symbol}
    requests = ({"direction_id": str(i), "pka": pka,
                 "direction": {"basis": basis, "vector": list(vector)}}
                for i, vector in enumerate(vectors))
    orbits = direction_orbits(atoms, requests, reduce_symmetry=True, symprec=symprec)
    return [vectors[int(item["direction_id"])] for item in orbits]


def generate_crystal_directions(hmax: int, *, mode="legacy", atoms=None, atom_id=None,
                                symprec=1e-5) -> List[Tuple[int, int, int]]:
    """Primitive indices with historical sign folding, full sphere or site symmetry."""
    indices = range(-hmax, hmax + 1)
    vectors = sorted((h, k, l) for h, k, l in product(indices, repeat=3)
                     if gcd(h, k, l) == 1)
    return _select_directions(vectors, mode, "crystal", atoms, atom_id, symprec)


def calculate_angles(h: float, k: float, l: float) -> Tuple[float, float]:
    """将方向向量转换为球坐标系下的角度 (theta, phi)，单位为度。"""
    r = np.sqrt(h**2 + k**2 + l**2)
    theta_rad = np.arccos(l / r)
    theta_deg = float(np.degrees(theta_rad))
    
    phi_rad = np.arctan2(k, h)
    phi_deg = float(np.degrees(phi_rad))
    if phi_deg < 0:
        phi_deg += 360.0
        
    return theta_deg, phi_deg


def generate_direction_table(hmax: int, *, cell=None, mode="legacy", atoms=None,
                             atom_id=None, symprec=1e-5) -> List[Tuple[int, int, int, float, float]]:
    """Return (h, k, l, theta, phi) in degrees. Supply cell for a non-cubic basis."""
    vectors = generate_crystal_directions(hmax, mode=mode, atoms=atoms, atom_id=atom_id,
                                           symprec=symprec)
    if atoms is not None:
        if cell is not None and not np.array_equal(cell, atoms.cell):
            raise ValueError("Supplied cell differs from the structure")
        cell = atoms.cell
    table = []
    for vector in vectors:
        cart = vector if cell is None else cartesian_direction(vector, cell)
        table.append((*vector, *calculate_angles(*cart)))
    return sorted(table, key=lambda row: row[3:])


def generate_uniform_directions(n: int, *, mode="legacy", atoms=None, atom_id=None,
                                symprec=1e-5) -> List[Tuple[float, float, float]]:
    """Fibonacci grid with historical z >= 0 filtering, full sphere or site symmetry."""
    indices = np.arange(0, n, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * indices / n)
    theta = np.pi * (1 + 5**0.5) * indices
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    vectors = [(float(a), float(b), float(c)) for a, b, c in zip(x, y, z)]
    return _select_directions(vectors, mode, "cartesian", atoms, atom_id, symprec)


def generate_uniform_direction_table(n: int, *, mode="legacy", atoms=None, atom_id=None,
                                     symprec=1e-5) -> List[Tuple[float, float, float, float, float]]:
    """Return (x, y, z, theta, phi) with Cartesian unit vectors and angles in degrees."""
    vectors = generate_uniform_directions(n, mode=mode, atoms=atoms, atom_id=atom_id,
                                          symprec=symprec)
    return sorted([(*v, *calculate_angles(*v)) for v in vectors], key=lambda row: row[3:])


def save_direction_table_to_csv(table: List[Tuple], filename: PathLike) -> None:
    """将方向表保存为 CSV 文件。"""
    file_path = Path(filename)
    with file_path.open('w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        if table and len(table[0]) == 5:
            if isinstance(table[0][0], int):
                writer.writerow(['h', 'k', 'l', 'theta', 'phi'])
            else:
                writer.writerow(['x', 'y', 'z', 'theta', 'phi'])
        for row in table:
            writer.writerow(row)

def read_direction_table_from_csv(filename: PathLike) -> List[Tuple]:
    """从 CSV 文件读取方向表。"""
    file_path = Path(filename)
    table = []
    with file_path.open('r', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # 跳过表头
        for row in reader:
            if len(row) == 5:
                try:
                    if '.' not in row[0]:
                        table.append((int(row[0]), int(row[1]), int(row[2]), float(row[3]), float(row[4])))
                        continue
                except ValueError:
                    pass
                table.append((float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])))
    return table

def _gpumd_schedule(lines):
    """Infer only constant-dt GPUMD dump blocks used by legacy examples."""
    commands, times = [], []
    time, dt, interval = 0.0, None, None
    for line in lines:
        tokens = line.partition("#")[0].split()
        if tokens:
            if tokens[0] == "time_step":
                if len(tokens) != 2:
                    raise ValueError("Provide explicit sample_times_fs for adaptive protocols")
                dt = float(tokens[1])
            elif tokens[0] in {"dump_exyz", "dump_xyz"}:
                interval = int(tokens[1])
                if tokens[0] == "dump_exyz" and len(tokens) == 2:
                    line = f"dump_exyz {interval} 1 0"
            elif tokens[0] == "run":
                if dt is None:
                    raise ValueError("Supply explicit time_step or sample_times_fs")
                count = int(tokens[1])
                if interval is not None:
                    times.extend(time + i * dt for i in range(interval, count + 1, interval))
                time += count * dt
                interval = None
        commands.append(line)
    return commands, times


class TDESearch:
    """执行阈值位移能 (TDE) 搜索的自动化工作流控制器。"""
    
    RELAX_DIR = "relax"
    CASCADE_DIR = "cascade"

    def __init__(self, base_dir: PathLike = "./",
                 direction: Union[List[float], np.ndarray] = (0, 0, 1), *,
                 ovito_command: Optional[Sequence[str]] = None,
                 backend: Optional[RecoilBackend] = None):
        self.base_dir = Path(base_dir).resolve()
        self.work_dir = self.base_dir / self.CASCADE_DIR
        self.direction = np.asarray(direction, dtype=float)
        self.n_simulation = 0
        self.backend = backend
        self._external_analysis = ovito_command is not None
        if isinstance(ovito_command, (str, bytes)) or (ovito_command is not None and not ovito_command):
            raise ValueError("ovito_command must be a nonempty sequence of command arguments")
        self.ovito_command = tuple(ovito_command) if ovito_command is not None else (sys.executable,)
    
    def run_trial(self, atoms, event, directory, *, reference, sample_times_fs,
                  cluster_cutoff_angstrom=None, describe_clusters=False, backend=None):
        """Run one validated recoil and its fixed-cell Wigner–Seitz analysis."""
        engine = backend or self.backend
        if engine is None:
            raise ValueError("A RecoilBackend is required")
        match_structure(reference, atoms)
        result = run_recoil(atoms, event, engine, directory, sample_times_fs=sample_times_fs)
        occupancy = analyze_recoil(result, reference,
                                   cluster_cutoff_angstrom=cluster_cutoff_angstrom,
                                   describe_clusters=describe_clusters,
                                   ovito_command=(resolve_command(self.ovito_command)
                                                  if self._external_analysis else None))
        return result, occupancy

    def set_work_dir(self, work_dir: PathLike) -> None:
        self.work_dir = Path(work_dir).resolve()
        print(f"[配置] 工作目录设定为: {self.work_dir}")
    
    def set_direction(self, direction: Union[List[float], np.ndarray]) -> None:
        self.direction = np.asarray(direction, dtype=float)
        print(f"[配置] PKA 方向设定为: {self.direction}")

    def clean_directory(self, directory: PathLike) -> None:
        dir_path = Path(directory)
        if dir_path.exists() and dir_path.is_dir():
            shutil.rmtree(dir_path)

    def get_unique_dir_id(self) -> str:
        self.n_simulation += 1
        dir_name = f"cascade_id{self.n_simulation:04d}"        
        hash_input = f"{dir_name}_{time.time()}_{random.randint(0, 1000000)}"
        unique_hash = hashlib.md5(hash_input.encode()).hexdigest()[:8]
        return f"{dir_name}_{unique_hash}"

    def run_defects_analyzer(self, energy: float, work_dir: Optional[Path] = None,
                             cascade_dir: Optional[str] = None, *,
                             output_dir: Optional[Path] = None) -> None:
        """Analyze a cascade with the configured Python interpreter."""
        wd = work_dir or self.work_dir
        cd = cascade_dir or self.CASCADE_DIR
        command = [
            *self.ovito_command, str(Path(__file__).resolve().with_name("defects_analyzer.py")),
            "--work_dir", str(wd),
            "--cascade_dir", str(wd / cd),
            "--energy", str(energy),
        ]
        if output_dir is not None:
            command.extend(["--output_dir", str(output_dir)])

        try:
            subprocess.run(command, check=True, shell=False, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            print(f"[错误] 缺陷分析脚本执行失败: \n{e.stderr}")
            raise

    def read_frenkel_pairs(self, work_dir: Optional[Path] = None) -> int:
        wd = work_dir or self.work_dir
        summary_file = wd / "final_defect_summary.txt"
        lines = summary_file.read_text(encoding="utf-8").strip().splitlines()
        if len(lines) != 2 or lines[0] != "Timestep\tFrenkel_pairs":
            raise ValueError(f"Invalid defect summary: {summary_file}")
        try:
            frame, count = map(int, lines[1].split("\t"))
        except ValueError as error:
            raise ValueError(f"Invalid defect summary: {summary_file}") from error
        if frame < 0 or count < 0:
            raise ValueError(f"Negative frame or defect count: {summary_file}")
        return count

    def run_relax_simulation(self, relax_dir: Optional[PathLike] = None, **kwargs) -> Path:
        rd = Path(relax_dir) if relax_dir else self.base_dir / self.RELAX_DIR
        print("[状态] 开始运行晶格弛豫模拟...")
        run_relax(dirname=rd, **kwargs)
        return rd / "restart.xyz"

    def run_cascade_simulation(self, energy: float, work_dir: Optional[Path] = None,
                               clean: bool = True, defects_analysis: bool = True,
                               **kwargs) -> Tuple[int, str]:
        """Run a cascade and optionally require validated trajectory and occupancy.

        GPUMD with defects_analysis=False runs the supplied input verbatim,
        including protocols without a dump. It returns (-1, case) on success.
        """
        wd = Path(work_dir) if work_dir is not None else self.work_dir
        case = self.get_unique_dir_id()
        directory = wd / case
        source = kwargs.pop("input_file", None)
        mode = kwargs.pop("mode", "replace")
        receipt = {"case_id": case, "energy_ev": float(energy), "mode": mode,
                   "direction_cartesian": self.direction.tolist(),
                   "input_file": None, "input_sha256": None}
        count = -1
        if source is None:
            # Retain the extension point for externally prepared legacy cascades.
            run_cascade(dirname=directory, energy=energy, direction=self.direction,
                        mode=mode, **kwargs)
            if defects_analysis:
                self.run_defects_analyzer(energy, wd, case, output_dir=directory)
                count = self.read_frenkel_pairs(directory)
        else:
            source = Path(source).resolve()
            atoms = read_state(source, thermal=True)
            if defects_analysis:
                ref_path = Path(kwargs.pop("reference", source)).resolve()
                reference = read_state(ref_path)
                match_structure(reference, atoms)
                receipt.update(reference=str(ref_path),
                               reference_sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest())
            selection = {key: kwargs.pop(key) for key in
                         ("index", "symbol", "candidate_indices", "random_select", "scaled_position")
                         if key in kwargs}
            index = select_pka(atoms, **selection)
            fingerprint = thermal_fingerprint(atoms)
            if kwargs.pop("center_pka", False):
                shift = center_site(atoms, index)
                if defects_analysis:
                    reference.positions += shift
                    reference.wrap()
            backend = kwargs.pop("backend", self.backend)
            grid = kwargs.pop("sample_times_fs", None)
            if backend is None:
                commands = kwargs.pop("run_in")
                if defects_analysis and grid is None:
                    commands, grid = _gpumd_schedule(commands)
                backend = GPUMDBackend(
                    commands, kwargs.pop("nep_path", None), kwargs.pop("executable", "gpumd"),
                    extra_files=kwargs.pop("extra_files", None),
                    expected_sha256=kwargs.pop("expected_sha256", None),
                    input_policy=kwargs.pop("input_policy", None),
                )
            engine_only = not defects_analysis and isinstance(backend, GPUMDBackend)
            if not engine_only and grid is None:
                raise ValueError("A RecoilBackend requires explicit sample_times_fs")
            event = RecoilEvent(index + 1, energy, self.direction, mode)
            if engine_only:
                prepared, ledger = _prepare_recoil(atoms, event)
                backend.execute(prepared, directory)
                receipt.update(ledger, status="engine_only", direction_cartesian=self.direction.tolist())
            elif defects_analysis:
                result, frames = self.run_trial(atoms, event, directory, backend=backend,
                                                reference=reference, sample_times_fs=grid, **kwargs)
                count = frames[-1].excess_atom_count
                write_legacy_summary(wd, frames[-1], energy, directory)
                receipt["occupancy_endpoint"] = asdict(frames[-1])
            else:
                result = run_recoil(atoms, event, backend, directory, sample_times_fs=grid)
            receipt.update(input_file=str(source), input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                           thermal_sha256=fingerprint, engine=backend.name, atom_id=event.atom_id,
                           element=atoms[index].symbol)
            if not engine_only:
                receipt.update(sample_times_fs=[frame.time_fs for frame in result.frames],
                               velocity_increment_energy_ev=result.velocity_increment_energy_ev,
                               kinetic_energy_change_ev=result.kinetic_energy_change_ev,
                               pka_kinetic_energy_change_ev=result.pka_kinetic_energy_change_ev,
                               final_pka_energy_ev=result.final_pka_energy_ev)
        receipt["prepared_inputs_sha256"] = {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("model.xyz", "run.in", "nep.txt", "in.lammps", "model.data")
            if (directory / name).is_file()
        }
        receipt["frenkel_pairs"] = count if defects_analysis else None
        with (wd / f"{case}.json").open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write("\n")
        if clean:
            self.clean_directory(directory)
        return count, case

    @staticmethod
    def _sample_set(inputs, n_samples):
        if type(n_samples) is bool or not isinstance(n_samples, (int, np.integer)) or n_samples <= 0:
            raise ValueError("n_samples must be a positive integer")
        if inputs is None:
            return None, set()
        if isinstance(inputs, (str, bytes, Path)):
            raise ValueError("sample_inputs must be a sequence of restart paths")
        paths = tuple(Path(path) for path in inputs)
        if len(paths) != n_samples:
            raise ValueError("sample_inputs must contain exactly n_samples restart files")
        hashes = set()
        for path in paths:
            with path.open("rb") as stream:
                first = stream.readline(256).strip()
            # A legacy wrapper can supply opaque inputs. Native extxyz is
            # always compared by physical state, independent of text metadata.
            digest = (thermal_fingerprint(read_state(path, thermal=True)) if first.isdigit()
                      else hashlib.sha256(path.read_bytes()).hexdigest())
            hashes.add(digest)
        if len(hashes) != n_samples:
            raise ValueError("sample_inputs must contain distinct restart files")
        return paths, hashes

    def get_fp_probability(self, energy: float, n_samples: int, *,
                           sample_inputs=None, **kwargs) -> float:
        """Return the observed fraction of samples with a Frenkel pair."""
        paths, _ = self._sample_set(sample_inputs, n_samples)
        if paths is None and n_samples > 1:
            raise ValueError("Independent repeats require distinct sample_inputs")
        if not kwargs.get("defects_analysis", True):
            raise ValueError("Frenkel-pair probability requires defect analysis")
        if paths is not None and "input_file" in kwargs:
            raise ValueError("Choose input_file or sample_inputs")
        damage_count = 0
        for index in range(n_samples):
            case_options = kwargs if paths is None else {**kwargs, "input_file": paths[index]}
            count, _ = self.run_cascade_simulation(energy, **case_options)
            if count < 0:
                raise ValueError("Frenkel-pair count is unavailable")
            damage_count += count > 0
        probability = damage_count / n_samples
        print(f"{energy:.6g} eV: {damage_count}/{n_samples} runs formed a Frenkel pair", flush=True)
        return probability

    @staticmethod
    def _energy_interval(low, high):
        if not np.isfinite([low, high]).all() or not 0 <= low <= high:
            raise ValueError("Expected finite energies with 0 <= low <= high")

    @staticmethod
    def _threshold(threshold_prob):
        if not 0 < threshold_prob <= 1:
            raise ValueError("threshold_prob must be in (0, 1]")

    @staticmethod
    def _growth_energies(start, limit):
        energy = start
        while energy < limit:
            yield energy
            energy = min(2 * energy, limit)
        yield limit

    def exponential_growth_search(self, init_energy: float = 2.0,
                                  max_energy: float = 1000.0, **kwargs) -> Tuple[float, float]:
        """Locate the first sampled energy with a positive defect count."""
        self._energy_interval(init_energy, max_energy)
        if init_energy == 0:
            raise ValueError("init_energy must be positive for exponential growth")
        previous = init_energy / 2
        for energy in self._growth_energies(init_energy, max_energy):
            count, _ = self.run_cascade_simulation(energy, **kwargs)
            if count < 0:
                raise ValueError("Frenkel-pair count is unavailable")
            if count > 0:
                return previous, energy
            previous = energy
        raise RuntimeError(f"No sampled damage through {max_energy:g} eV")

    @staticmethod
    def _bisect(low, low_prob, high, high_prob, precision, threshold, probability):
        if not np.isfinite(precision) or precision <= 0:
            raise ValueError("precision must be positive and finite")
        if not low_prob < threshold <= high_prob:
            raise RuntimeError("Observed probabilities do not bracket the threshold")
        while high - low > precision:
            midpoint = low + (high - low) / 2
            if not low < midpoint < high:
                raise RuntimeError("Requested precision is below floating-point resolution")
            measured = probability(midpoint)
            if measured >= threshold:
                high, high_prob = midpoint, measured
            else:
                low, low_prob = midpoint, measured
        return low + (high - low) / 2, low, low_prob, high, high_prob

    def binary_search(self, low_energy: float, high_energy: float,
                      precision: float = 1.0, num_samples: int = 10,
                      threshold_prob: float = 0.5, *,
                      max_energy: Optional[float] = None, **kwargs) -> Tuple[float, float, float, float, float]:
        """Bisect a probability bracket with a finite expansion limit."""
        self._energy_interval(low_energy, high_energy)
        limit = max(high_energy, 1000.0) if max_energy is None else max_energy
        self._energy_interval(high_energy, limit)
        self._threshold(threshold_prob)
        if high_energy == 0 or not np.isfinite(precision) or precision <= 0:
            raise ValueError("high_energy and precision must be positive and finite")

        def probability(energy):
            return self.get_fp_probability(energy, num_samples, **kwargs)

        low_prob = probability(low_energy)
        if low_prob >= threshold_prob and low_energy > 0:
            high_energy, high_prob = low_energy, low_prob
            low_energy, low_prob = 0.0, probability(0.0)
        else:
            for energy in self._growth_energies(high_energy, limit):
                high_prob = probability(energy)
                if high_prob >= threshold_prob:
                    high_energy = energy
                    break
                low_energy, low_prob = energy, high_prob
            else:
                raise RuntimeError(f"No observed threshold crossing through {limit:g} eV")
        return self._bisect(low_energy, low_prob, high_energy, high_prob,
                            precision, threshold_prob, probability)

    def incremental_search(self, low_energy: float, high_energy: float,
                           step: float = 2.0, num_samples: int = 10,
                           threshold_prob: float = 0.5, **kwargs) -> Tuple[Optional[float], float]:
        """Scan in increasing energy, including the exact upper limit."""
        self._energy_interval(low_energy, high_energy)
        self._threshold(threshold_prob)
        if not np.isfinite(step) or step <= 0:
            raise ValueError("step must be positive and finite")
        energy = low_energy
        while True:
            probability = self.get_fp_probability(energy, num_samples, **kwargs)
            if probability >= threshold_prob:
                return energy, probability
            if energy == high_energy:
                return None, 0.0
            next_energy = min(energy + step, high_energy)
            if next_energy == energy:
                raise RuntimeError("Requested step is below floating-point resolution")
            energy = next_energy

    def find_tde(self, init_energy: float = 2.0, max_energy: float = 1000.0,
                 precision: float = 1.0, num_samples: int = 10, verification_samples: int = 10,
                 threshold_prob: float = 0.5, *, sample_inputs=None,
                 verification_inputs=None, **kwargs) -> Tuple[float, float]:
        """Search for a probability crossing and verify the reported energy."""
        self._energy_interval(init_energy, max_energy)
        self._threshold(threshold_prob)
        if init_energy == 0 or not np.isfinite(precision) or precision <= 0:
            raise ValueError("init_energy and precision must be positive and finite")
        search_paths, search_hashes = self._sample_set(sample_inputs, num_samples)
        verify_paths, verify_hashes = self._sample_set(verification_inputs, verification_samples)
        if (search_paths is None) != (verify_paths is None) or search_hashes & verify_hashes:
            raise ValueError("Provide disjoint search and verification restart sets together")
        if search_paths is None and "input_file" in kwargs:
            raise ValueError("Independent verification requires disjoint thermal state pools")
        if search_paths is not None and "input_file" in kwargs:
            raise ValueError("Choose input_file or explicit restart sets")

        def probability(energy):
            return self.get_fp_probability(energy, num_samples, sample_inputs=search_paths, **kwargs)

        low, low_prob = None, None
        for high in self._growth_energies(init_energy, max_energy):
            high_prob = probability(high)
            if high_prob >= threshold_prob:
                break
            low, low_prob = high, high_prob
        else:
            raise RuntimeError(f"No observed threshold crossing through {max_energy:g} eV")
        if low is None:
            low, low_prob = 0.0, probability(0.0)
        midpoint, _, _, high, _ = self._bisect(
            low, low_prob, high, high_prob, precision, threshold_prob, probability
        )

        for energy in dict.fromkeys((midpoint, high)):
            observed = self.get_fp_probability(energy, verification_samples,
                                               sample_inputs=verify_paths, **kwargs)
            if observed >= threshold_prob:
                return energy, observed
        raise RuntimeError("Neither the midpoint nor the upper bracket passed verification")
