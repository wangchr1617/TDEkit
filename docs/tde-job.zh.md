# TDEkit 单作业与断点恢复

## 双引擎最小复现实例

在 Linux 或 macOS（文件系统需支持建议锁）的源码目录中运行 `python -m pip install -e ".[analysis]"`，并把 `GPUMD`、`LMP`、`SI_NEP`、`SI_SW` 分别指向可执行文件、单元素 Si NEP4 文件和 LAMMPS `Si.sw`：

```bash
export QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/si_recoil_job.py runs/gpu-input --engine gpumd \
  --potential "$SI_NEP" --command "$GPUMD"
python -m tdekit.cli --config runs/gpu-input/job.json --work-dir runs/gpu-output
python examples/si_recoil_job.py runs/lmp-input --engine lammps \
  --potential "$SI_SW" --command "$LMP"
python -m tdekit.cli --config runs/lmp-input/job.json --work-dir runs/lmp-output
```

请始终把 `--command` 放在最后（使用 MPI 时可写 `--command mpirun -np 2 "$LMP"`），TDEkit 会自动追加 `-in in.lammps`。中断后重复运行同一条 CLI 命令即可续跑；在 `--command` 前加 `--single` 则只生成一个 1 eV 事件。

两个默认算例均采用 216 原子 Si、固定晶胞 NVE（步长 `0.125 fs` × 8 步，每 4 步输出一帧，保存 `0`、`0.5`、`1 fs`）。0 和 1 eV 网格使用两组去掉质心运动的 300 K Maxwell 合成初速度，只用来验证单位与断点恢复；正式研究需要经过热平衡的快照和合理的观测窗口。

## 作业契约 v1

生成器会写出带实际势文件 SHA-256 的 UTF-8 `job.json`。准备好独立热平衡快照后，可用下面的脚本把它扩充成“两方向 × 每能量点 8 次重复”的扫描任务：

```python
import hashlib
import json
from pathlib import Path

inputs = Path("runs/lmp-input")
job = json.loads((inputs / "job.json").read_text())
job["potential"]["sha256"] = hashlib.sha256((inputs / "Si.sw").read_bytes()).hexdigest()
job.update(mode="direction_scan", sampling="independent",
           energies_eV=[5, 10, 15, 20, 25], verify_energies_eV=[15, 20],
           time_step_fs=0.1, steps=10000, dump_interval_steps=100, p_threshold=0.5)
job["directions"].append({
    "direction_id": "si-111", "pka": {"atom_id": 1, "element": "Si"},
    "direction": {"basis": "crystal", "vector": [1, 1, 1]}
})
for phase, grid in [("search", job["energies_eV"]), ("verify", job["verify_energies_eV"])]:
    rows = []
    for d in job["directions"]:
        for energy in grid:
            for repeat in range(8):
                run = f"{phase}-{d['direction_id']}-{energy}-{repeat}"
                rows.append({"repeat_id": run, "direction_id": d["direction_id"],
                             "energy_eV": energy, "path": f"pool/{run}.xyz",
                             "source": f"equilibration {run}, last equilibrated frame"})
    job["thermal_states"][phase] = rows
with (inputs / "scan.json").open("x") as stream:
    json.dump(job, stream, indent=2, allow_nan=False)
```

备齐引用的全部文件后，运行 `python -m tdekit.cli --config runs/lmp-input/scan.json --work-dir runs/scan-output`（请按目标材料调整物理参数）。

| 字段 | 含义 |
| --- | --- |
| `kind`、`schema_version` | `tde_job` 和整数 `1` |
| `engine`、`command` | `gpumd` 或 `lammps`，以及可信的命令参数数组 |
| `mode` | `single_recoil`（一方向、一能量、一搜索态、空 `verify`）、`single_direction`（单方向）或 `direction_scan`（多方向）。扫描模式至少需要两个不同的非负能量点。 |
| `structure`、`reference` | 单帧扩展 XYZ，分别定义晶格和 Wigner–Seitz 占位参考 |
| `thermal_states` | `search` 和 `verify` 列表，含 `repeat_id`、`path` 及可选 `source` 溯源信息（空 `verify` 表示跳过验证） |
| `sampling` | `paired` 在同阶段内跨能量/方向配对复用初态；`independent` 要求逐行指定 `direction_id` 与 `energy_eV` 并使用独立初态 |
| `directions` | 唯一 `direction_id`、从 1 起算的 `pka`（`atom_id`、`element`）及 `direction`（`basis`、`vector`） |
| `reduce_symmetry` | 可选 `spglib` 全周期对称约化（默认 `symprec_A=1e-5`）；旋转同时作用于矢量和位点，平移只作用于位点。设 `expand_equivalents` 可展开全部等价像。 |
| `recoil_mode` | `impulse` 把能量赋给速度增量（适合 0 eV 对照）；`replace` 设定 PKA 末态动能并补偿净动量 |
| `energies_eV`、`verify_energies_eV`、`p_threshold` | 搜索网格、可选验证网格（默认同搜索网格）、目标概率 `(0, 1]` |
| `time_step_fs`、`steps`、`dump_interval_steps` | 正时间步长、总步数，以及能整除 `steps` 的输出间隔 |
| `cluster_cutoff_A` | 同类缺陷参考位点间的聚类截断距离（Å） |

坐标和晶格矢量用 Å，原子质量用 u，速度用 `vel:R:3`（Å/fs）或 ASE 动量。所有输入必须保持位点顺序、元素、质量、晶胞与周期性一致（带显式 ID 时须按 `1..N` 排列；无 ID 时靠行序识别，无法检测同种原子互换）。热态指纹忽略注释和周期折回，但指纹不同并不代表统计上已去相关，请始终让搜索池和验证池互不重叠。

`crystal` 方向按输入晶胞三行基矢计算 `u a + v b + w c` 再归一化；超胞形状不同时请先转换指标或改用 `basis: "cartesian"`。除非对称操作能同时映射位点和矢量，否则正反方向保持区分。

所有数据路径均相对 `job.json` 所在目录，且须为目录内的普通单链接文件；额外文件写在 `extra_files` 中，不要占用引擎保留文件名。GPUMD 会把 `nep` 暂存为 `nep.txt`，LAMMPS 会把 `sw` / `tersoff` 暂存为 `potential.sw` / `potential.tersoff`（`type_map` 按元素字母序排列，TDEkit 不会自动叠加 ZBL）。

GPUMD 5.9.1 在每段 `run` 前声明 NVE，用零步段写出零时刻帧，并通过 [dump_xyz](https://gpumd.org/gpumd/input_parameters/dump_xyz.html) 记录速度；LAMMPS 采用 `metal` 单位与 `atomic` 风格，配合 [dump_modify time yes units yes](https://docs.lammps.org/dump_modify.html) 把 ps 换算成 fs。验收后的轨迹还原回 ASE 基底并写入 `occupancy.xyz`，同时保留 `reference.xyz` 和原始 dump。

## 统一后端 API

使用本人审核过的本地命令和势文件时，可以直接调用 `TDESearch.run_trial` 同时获得反冲结果和占位帧（需要回执校验与断点续跑时请改用 CLI）：

```python
import os
from pathlib import Path
from tdekit import TDESearch, cartesian_direction
from tdekit.recoil import LAMMPSBackend, RecoilEvent
from tdekit.states import read_state

inputs = Path("runs/lmp-input")
state = read_state(inputs / "search.xyz", thermal=True)
reference = read_state(inputs / "reference.xyz")
unit = cartesian_direction([1, 1, 0], reference.cell)
backend = LAMMPSBackend(
    executable=[os.environ["LMP"]], extra_files={"Si.sw": inputs / "Si.sw"},
    commands=[
        "pair_style sw", "pair_coeff * * Si.sw Si", "timestep 0.000125",
        "fix integrate all nve",
        "dump td all custom 4 trajectory.dump id type x y z vx vy vz",
        "dump_modify td sort id format float %.17g time yes units yes",
        "run 8",
    ],
)
result, frames = TDESearch(backend=backend).run_trial(
    state, RecoilEvent(1, 1.0, unit, "impulse"), "runs/api-case",
    reference=reference, sample_times_fs=[0, 0.5, 1.0],
    cluster_cutoff_angstrom=3.0, describe_clusters=True,
)
print(result.velocity_increment_energy_ev, result.kinetic_energy_change_ev)
print([(frame.time_fs, frame.vacancy_count, frame.antisite_count) for frame in frames])
```

## 独立运行

CLI 默认采用受管校验；在本地使用自己的命令和输入时，请显式传入 `--standalone`（JSON 无法开启该模式）。输入仍限于作业目录内的普通文件并做摘要校验，结果始终标为探索性，切换模式请换用新的输出目录：

```sh
python -m tdekit.cli --standalone --config local/job.json --work-dir runs/local
```

独立模式下，LAMMPS 还支持单元素 `eam` 以及按字母序排列元素的 `eam/alloy`、`eam/fs`、`adp`、`edip`、`vashishta`、`tersoff/mod`（例如 `"style": "eam/alloy"` 配 `"type_map": ["Al", "Cu"]`）。请确认势文件适用范围、`metal` 单位和引擎编译选项。

独立 MACE 支持 `float32` 或 `float64` 导出，`potential.style` 需与清单接口一致：

- [LibTorch](https://mace-docs.readthedocs.io/en/latest/guide/lammps.html) 使用 `libtorch`（CPU 或 Kokkos），要求 LAMMPS 编译了 `pair_style mace`（自动在 `read_data` 前写入 `atom_modify map yes` 和 `newton on`）。
- [ML-IAP](https://mace-docs.readthedocs.io/en/latest/guide/lammps_mliap.html) 使用 `mliap` 与 Kokkos（`-k on g N -sf kk` 加 `-pk kokkos newton on neigh half`）。

首次运行和续跑都必须提供来自可信渠道的**导出制品** SHA-256：

```sh
python -m tdekit.cli --standalone --trust-model-sha256 "$VERIFIED_ARTIFACT_SHA256" \
  --config local/mace.json --work-dir runs/local-mace
```

Python 中可用 `inspect_job(path, standalone=True)` 只预检元数据，或用 `run_job(path, output, standalone=True, trust_model_sha256=digest)` 执行。切勿在共享平台工作进程中启用独立模式。

### 方向与晶胞

启用对称约化后，`requested_directions` 保留全部请求，`equivalent_count` 统计轨道大小，`equivalent_directions` 默认只放代表项（设 `"expand_equivalents": true` 或 `expand_equivalents=True` 可展开完整列表）。单位方向差会乘以 `(体积/原子数)^(1/3)` 后与 `symprec_A` 比较；对称等价像不增加独立样本数。

遇到[大倾角三斜晶胞](https://docs.lammps.org/Howto_triclinic.html)时，TDEkit 会先用整数行变换缩短晶格矢量再传给 LAMMPS，读回时还原原始基底（变换矩阵记录在 `lammps_basis`，速度仅做笛卡尔旋转），不会再输出[已移除的 `box tilt large` 命令](https://docs.lammps.org/Commands_removed.html)。

## 受控环境与 ML-IAP

`inspect_job`、`run_job` 和 CLI 共用同一套受管输入检查。独立的 `_runtime.MANAGED_RUNTIME` 约束了 ML-IAP 清单、单卡 Kokkos 参数、`float64` 和外部站点回执（JSON 无法覆盖）。`command` 应由站点使用绝对路径构造，TDEkit 以 `shell=False` 启动，切勿把用户提供的可执行文件、脚本或信任变量透传进受控进程。

```json
{
  "command": ["/opt/verified/lmp", "-k", "on", "g", "1", "-sf", "kk",
              "-pk", "kokkos", "newton", "on", "neigh", "half"],
  "potential": {
    "style": "mliap", "path": "export/model.pt",
    "manifest": "export/export_manifest.json", "type_map": ["Si"],
    "sha256": "<导出物的实际 SHA-256>"
  }
}
```

`inspect_job(config_path)` 只读文件并计算摘要，不加载权重也不启动引擎。对于 `mace_potential` 清单，预检会核对相对路径、摘要、头名、元素覆盖、截断半径及 `mliap × kokkos × float64` 运行时（`type_map` 须与结构一致且为模型元素子集）。

站点核准预检返回的 `input_sha256` 和 `artifact_sha256` 后，把回执存为输入目录之外的受保护普通文件，并在受控子进程里注入 `TDEKIT_TRUSTED_RECEIPT` 和 `TDEKIT_TRUSTED_SHA256`（续跑沿用同一回执）：

```python
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tdekit import inspect_job

def launch_reviewed_job(config, work_dir, receipt_path, decision):
    metadata = inspect_job(config)
    if decision["input_sha256"] != metadata["input_sha256"]:
        raise ValueError("Job differs from site review")
    if decision["artifact_sha256"] != metadata["artifact_sha256"]:
        raise ValueError("Potential differs from site review")
    receipt = {
        "schema_version": 1, "kind": "tde_validation",
        "input_sha256": metadata["input_sha256"],
        "artifact_sha256": metadata["artifact_sha256"],
        "execution_allowed": decision["execution_allowed"],
        "md_validated": decision["md_validated"],
        "irradiation_validated": decision["irradiation_validated"],
        "evidence": decision["evidence"]
    }
    payload = json.dumps(receipt, allow_nan=False, sort_keys=True).encode("utf-8")
    path = Path(receipt_path).absolute()
    if path.resolve() != path:
        raise ValueError("Use a canonical site path without symlinks")
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)
    if path.read_bytes() != payload:
        raise ValueError("The previous site receipt differs")
    env = dict(os.environ, TDEKIT_TRUSTED_RECEIPT=str(path),
               TDEKIT_TRUSTED_SHA256=hashlib.sha256(payload).hexdigest())
    subprocess.run([sys.executable, "-m", "tdekit.cli", "--config", str(config),
                    "--work-dir", str(work_dir)], env=env, check=True, shell=False)
```

配置文件内自带的校验布尔值会被拒收。缺少外部回执时，ML-IAP 会在执行前被拒绝，经典势和 NEP 则默认两个验证标记均为 `false`；凡未通过辐照验证的协议都会强制标记 `exploratory=true`。

## 恢复和结果解释

同一工作目录只能有一个写进程。`job_manifest.json` 锁定了全部输入与验证决策，改动输入请换用新目录。每次尝试都存放在 `cases/<键摘要>/attempt-<随机编号>/` 下，含原生输入输出、轨迹、`recoil.json`、`occupancy.json` 及原子写入的完结标记 `complete-<摘要>.json`。重启时会自动复用已验收算例，只在缺失或损坏时另起新尝试（请保留完整目录树，仅靠汇总文件无法恢复）。

`tde_summary.json` 将执行状态与各方向统计分开（`points` 对应搜索池，`verification` 对应独立验证池）。损伤判据是末帧同时存在空位**和**多余原子；反位与团簇直方图另列（仅凭总数无法配对具体弗伦克尔缺陷）。

- `missing_repeats` 列出缺测项，仅有效试验计入 `probability` 和 `wilson_95` 区间（全部缺测的点记为 `null`，不会被强行跨越）。
- `upward_brackets_eV` 给出满足 `p_low < p_threshold <= p_high` 的相邻实测点，`bracket_widths_eV` 给出各自宽度（只有唯一跨越时才填写 `precision_eV`，代表网格间距而非置信区间）。
- 状态枚举为 `single_point`、`no_crossing`、`crossed`、`multiple_crossings` 和 `incomplete`。
- `observed_decrease` 标记按能量升序相邻有效估计值之间的回落（允许跨缺测点），不做统计显著性推断。
- 旧接口 `TDESearch.exponential_growth_search` 在首点即有损伤时会返回未经实测的 `init_energy / 2`，判断跨越请以作业实测网格为准。

## 独立交接与统计边界

借助 `standalone_mace`，可以直接根据导出清单和独立核实的制品摘要，为独立模式 v1 作业填入 LAMMPS 引擎、命令和势字段：

```python
from tdekit import standalone_mace

job.update(standalone_mace(
    inputs, "model/export_manifest.json", elements=["Si"],
    artifact_sha256=verified_digest, executable="lmp", gpus=1,
))
```

GPU 导出会自动补齐 Kokkos（及 ML-IAP 所需的包选项），CPU LibTorch 则传 `gpus=0`。使用自定义启动器时，可用 `tdekit.mace_potential` 仅填充 `potential` 字段。保存后运行 `tdekit --standalone --inspect --config job.json`，即可在不加载权重、不启动引擎的前提下查看摘要、`cell_A` 以及反冲前的瞬时动温 `thermal_temperatures_K`（按全部 3N 自由度计算且含整体漂移，不能用来证明已热平衡）。

### 如何判断统计证据

对任意已核实的 v1 摘要调用 `tdekit.assess_credibility(summary)`（1.1.0 新生成的摘要会将其结果直接存入 `credibility`）。由于单靠统计筛查无法确立离位阈能，新摘要在顶层和 `credibility` 中都保持 `threshold_established=false` 和 `exploratory=true`，而 `md_validated` 与 `irradiation_validated` 保留回执原值。旧版摘要恢复时保持字节不变，可通过该函数统一解读。

要通过这套保守的描述性筛查，扫描必须完整且无缺测、无观测概率回落、搜索与验证均出现向上跨越且两阶段区间存在正宽度交集，同时跨越处相邻两点的 Wilson 95% 区间严格分居阈值两侧。即使全部满足，多重比较、步长/晶胞/时长收敛性、方向覆盖度、热态独立性和缺陷持续性仍需另行验证，物理阈能依然属于未确立状态。

### 可选的无标签反馈

要从已完成的**搜索**记录中挑选未标注构型（验证记录不允许导出）供主动学习复核，把该记录的完结文件摘要、热初态种子和从 0 起的帧号传给 `export_feedback`：

```python
from tdekit import export_feedback

export_feedback("runs/scan", "review-001", case_sha256=record["sha256"],
                seed=thermal_seed, selections={1: ("short_range", None)})
```

每个帧号需配对原因 `high_energy`、`short_range` 或 `uncertain` 以及可选力不确定度（eV/Å，`uncertain` 必填）。输出包包含仅含全周期几何的 `candidates.extxyz`（每帧 2-4096 原子，上限 64 MiB）和 `feedback.json`（上限 4 MiB），记有反冲能量、时间、笛卡尔方向、不同原子最短周期距离、种子、帧号、来源摘要和候选分区。申请新标注之前，请先去重、核对来源并确保与保护集（如测试集）隔离。
