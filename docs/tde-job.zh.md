# TDEkit 单作业与断点恢复

## 双引擎最小复现实例

在源码根目录用 `python -m pip install -e ".[analysis]"` 安装。需要受控的 Linux 或 macOS 工作区、支持进程锁的文件系统，以及站点提供的可执行文件和势。按实际安装路径设置环境变量 `GPUMD`、`SI_NEP`、`LMP`、`SI_SW`。其中 `SI_NEP` 为单元素 Si 的 NEP4 文件，`SI_SW` 为 LAMMPS 的 `Si.sw`。

```bash
export QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/si_recoil_job.py runs/gpu-input --engine gpumd \
  --potential "$SI_NEP" --command "$GPUMD"
python -m tdekit.cli --config runs/gpu-input/job.json --work-dir runs/gpu-output
python examples/si_recoil_job.py runs/lmp-input --engine lammps \
  --potential "$SI_SW" --command "$LMP"
python -m tdekit.cli --config runs/lmp-input/job.json --work-dir runs/lmp-output
```

`--command` 必须放在生成器的最后，后续参数原样组成命令前缀。使用 MPI 时可写 `--command mpirun -np 2 "$LMP"`。TDEkit 会追加 `-in in.lammps`。重复执行 CLI 命令即可恢复，不要重复创建输入目录。生成器加 `--single` 时只运行单个 1 eV 事件。

默认算例为 216 个 Si 原子、固定晶胞 NVE、0.125 fs 步长、每 4 步输出、共 8 步，保留 0、0.5、1 fs 三帧。两套引擎各自做 0 和 1 eV 的搜索与验证，共四个事件。两组速度源于不同随机种子的 300 K Maxwell 分布，已去除质心速度。该短算例仅验证文件流转、物理时钟和重启。速度尚未经过热平衡，1 fs 不能用于判定稳定缺陷、实际 TDE 或辐照适用性。

## 作业契约 v1

`job.json` 是 UTF-8 对象。以下示例可通过上述 LAMMPS 生成器取得含实际 SHA-256 的文件。生产任务需替换为经审核的结构、晶格参考、势和独立热平衡快照，按研究问题设置能量网格、观察窗、重复数、时间步和团簇截断半径。

```json
{
  "schema_version": 1,
  "kind": "tde_job",
  "engine": "lammps",
  "mode": "single_direction",
  "command": ["/opt/lammps/bin/lmp"],
  "structure": "structure.xyz",
  "reference": "reference.xyz",
  "potential": {
    "style": "sw", "path": "Si.sw", "type_map": ["Si"],
    "sha256": "<Si.sw 实际文件的 64 位小写十六进制摘要>"
  },
  "extra_files": {},
  "sampling": "paired",
  "thermal_states": {
    "search": [{"repeat_id": "s1", "path": "search.xyz", "source": "equil-A frame 5000"}],
    "verify": [{"repeat_id": "v1", "path": "verify.xyz", "source": "equil-B frame 5000"}]
  },
  "directions": [{
    "direction_id": "si-110",
    "pka": {"atom_id": 1, "element": "Si"},
    "direction": {"basis": "crystal", "vector": [1, 1, 0]}
  }],
  "reduce_symmetry": false,
  "recoil_mode": "impulse",
  "energies_eV": [0, 1],
  "p_threshold": 0.5,
  "time_step_fs": 0.125,
  "dump_interval_steps": 4,
  "steps": 8,
  "cluster_cutoff_A": 3.0
}
```

- `single_recoil` 恰好一方向、一能量、一搜索样本、空验证池。`single_direction` 恰好一方向，`direction_scan` 可列出多个方向。这两种扫描均要求至少两个互异的非负搜索能量，逐点执行整张网格。可选 `verify_energies_eV` 指定独立验证能量，默认与搜索网格相同。`verify: []` 表示不申请验证。`p_threshold` 范围为 (0, 1]。
- 晶胞行向量、坐标和团簇截断距离单位为 Å，原子质量单位为 u。输入均为单帧扩展 XYZ，原子 ID 从 1 开始，顺序、元素、质量、周期性和固定晶胞须匹配。带显式 ID 的文件须按 1…N 排列。无 ID 时按文件顺序追踪身份，同种原子无标识换序无法可靠检测。`structure` 确定晶向和位点，`reference` 指定 Wigner–Seitz 占位参考，`thermal_states` 提供反冲前真实坐标及速度。若空位或反位已存在，应在零时刻占位记录中单独核查。
- 热态 `vel:R:3` 为 Å/fs，也可用 ASE `momenta`。每个热态给出 `repeat_id`、`path`，建议在 `source` 记录种子、来源轨迹和帧号。`paired` 在同一阶段跨能量和方向配对使用同一组状态，不能把跨点复用计为额外独立试验。`independent` 还须逐行给出 `direction_id` 和 `energy_eV`，为每个代表方向、能量、重复和阶段分配独立状态。搜索与验证 ID 互斥。热态指纹包含原子编号对应的元素、质量、晶胞、周期性、分数坐标与速度，忽略注释和周期镜像。重复物理状态会被拒绝。指纹不同依然需要用独立起点、热平衡记录和相关时间证明统计独立性。
- `basis: "crystal"` 采用实际结构晶胞的直接晶向 `[u v w]`，计算 `u a + v b + w c` 后归一化。超胞与常规胞不同，请先把晶向指标换到输入晶胞或直接给 `basis: "cartesian"` 的笛卡尔矢量。`reduce_symmetry: true` 对全周期结构用 spglib 的空间群操作同时变换位点和有向矢量，默认 `symprec_A=1e-5`。只对位点施加平移。代表项保留所有原始请求和等价总数，正反方向只在实际对称操作允许时等价。
- `impulse` 将给定能量赋予 PKA 速度增量，总动能变化包含热速度交叉项。`replace` 将指定能量赋予 PKA 最终速度，净动量差平均分给其余原子，体系动能变化包含补偿贡献。`recoil.json` 保存名义能量、初末 PKA 动能、速度增量能量和实际动能变化。0 eV 对照应选 `impulse`。
- `steps` 必须可被 `dump_interval_steps` 整除。LAMMPS 使用 `metal`、`atomic`，轨迹 `ITEM: TIME` 的 ps 乘 1000 后得到 fs。坐标及速度恢复到 ASE 输入基底，原子按 ID 对齐。GPUMD 5.9.1 每段 `run` 前声明 NVE，用零步长段输出初始帧，再用 [dump_xyz](https://gpumd.org/gpumd/input_parameters/dump_xyz.html) 写出速度与时间。统一入口向 OVITO 提供已核验的 `occupancy.xyz` 及 `reference.xyz`，避免混用数值类型和元素名。
- 所有数据路径相对 `job.json` 所在目录。只接受普通单链接文件，拒绝路径越界、软链接和重名目标。`extra_files` 以暂存文件名映射到源路径，禁止占用引擎输入、日志、轨迹或回执文件名。GPUMD 的 `nep` 势暂存为 `nep.txt`。LAMMPS 的 `sw` 和 `tersoff` 分别暂存为 `potential.sw` 和 `potential.tersoff`，类型序按实际结构中的元素字母顺序确定。TDEkit 不自动叠加 ZBL。

## 统一后端 API

以下示例复用上方生成的 LAMMPS 输入。`TDESearch.run_trial` 同时返回验收后的反冲结果和固定晶胞的全部占位帧。直接 API 使用调用者审核过的引擎命令和势文件。需站点回执校验与断点恢复时使用 CLI。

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

默认 CLI 和 Python 接口沿用受管策略。本人审查过的本地命令和输入可在没有站点回执的环境里显式选择 `--standalone`。作业 JSON 不能开启该模式。输入仍须为作业目录内的普通无链接文件并核对摘要。独立模式绑定作业指纹，结果始终标为探索性。切换模式请换输出目录。

```sh
python -m tdekit.cli --standalone --config local/job.json --work-dir runs/local
```

独立 LAMMPS 还支持单元素 `eam`，以及按字母顺序映射实际元素的 `eam/alloy`、`eam/fs`、`adp`、`edip`、`vashishta`、`tersoff/mod`。例如 Al/Cu 使用 `"style": "eam/alloy"` 与 `"type_map": ["Al", "Cu"]`。请确认势文件适用范围、metal 单位和引擎编译选项。势类型字段不接受任意脚本文本。

独立 MACE 仍要求下节的导出清单，允许 `float32` 或 `float64`，`potential.style` 与清单接口一致。[LibTorch](https://mace-docs.readthedocs.io/en/latest/guide/lammps.html) 使用 `libtorch`，可选 CPU 或 Kokkos，需要提供 `pair_style mace` 的 LAMMPS 构建。生成的 `atom_modify map yes` 和 `newton on` 放在 `read_data` 前。[ML-IAP](https://mace-docs.readthedocs.io/en/latest/guide/lammps_mliap.html) 使用 `mliap` 和 Kokkos。Kokkos 参数使用 `-k on g N -sf kk`，ML-IAP 追加 `-pk kokkos newton on neigh half`。请自行核实硬件与接口可用性。首次和续跑都需从独立可信渠道核对**导出制品**的 SHA-256。复制未经审查的作业中的摘要无法建立信任。

```sh
python -m tdekit.cli --standalone --trust-model-sha256 "$VERIFIED_ARTIFACT_SHA256" \
  --config local/mace.json --work-dir runs/local-mace
```

`inspect_job(path, standalone=True)` 仅预检元数据和摘要，`run_job(path, output, standalone=True, trust_model_sha256=digest)` 可执行已独立核实的 MACE 制品。平台进程不得启用该模式。

### 方向与晶胞

启用约化后，`requested_directions` 保留全部原始请求，`equivalent_count` 统计不同的位点和有向矢量组合，`equivalent_directions` 默认只存代表项。设置 `"expand_equivalents": true` 或向 `direction_orbits` 传入 `expand_equivalents=True` 可列出完整轨道。笛卡尔单位方向差乘以每原子体积的立方根后与 `symprec_A` 比较。对称像不增加独立样本数。升级前已约化的任务应重新预检并使用新目录。

对[大倾角周期盒](https://docs.lammps.org/Howto_triclinic.html)，写入时按整数行变换缩短晶格矢量，读回后还原原始基底。涉及变换的热态会记录 `lammps_basis` 矩阵。速度仅做笛卡尔旋转。某些形状仍有 LAMMPS 效率警告。程序不写入[已移除的 `box tilt large` 命令](https://docs.lammps.org/Commands_removed.html)。使用还原后的 `occupancy.xyz` 配合 ASE 参考进行分析。

## 受控环境与 ML-IAP

`inspect_job`、`run_job` 和 CLI 使用相同的受管输入检查。ML-IAP 导出清单、单卡 Kokkos 参数、float64 和站点回执由独立的 `_runtime.MANAGED_RUNTIME` 约束。JSON 不能选择或更改此配置。下方命令中的 Kokkos 参数须按顺序放在站点批准的启动前缀之后，禁止添加覆盖参数。通用 `LAMMPSBackend`、`GPUMDBackend` 和 `CP2KBackend` 接受调用者审核的原生协议，详见[独立使用](recoil-workflow.md)。

`command` 为站点构造的参数数组，首项为可执行文件，MPI 前缀中的实际引擎也应使用绝对路径。TDEkit 以 `shell=False` 启动。调用者必须限制可执行文件、启动参数和工作区，拒绝用户任意指定的命令、原生模型、脚本和环境变量。配置文件不接受用户自报的校验布尔值。

ML-IAP 需要导出物及 `export_manifest.json`。以下为替换字段，实际摘要由可信导出流程提供。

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

`type_map` 应与实际结构的字母序类型表完全匹配，且为模型元素表的子集。预检核对 `mace_potential`、`artifact` 相对清单的路径、导出物摘要、原始模型摘要格式、模型头、元素、截断半径、`mliap × kokkos × float64` 与单卡参数。引擎端写入 `pair_style mliap unified model-mliap_lammps.pt 0` 和 `pair_coeff * * Si`。站点按组成、版本、硬件及协议另行审核适用范围。

1. 受控工作进程从可信安装和作业目录执行下列 Python 代码。预检只读取 JSON、结构并散列文件，既不启动引擎，也不反序列化模型。预检和执行须使用同一运行环境。`input_sha256` 覆盖完整配置、搜索和验证网格、实际组成、结构、参考、势、热态、方向、程序及生成的引擎命令。
2. 独立核验来源、模型和导出摘要、运行时、参数、组成及适用性证据。只有站点有权生成 `tde_validation`。示例中的 `decision` 来自站点审核，`receipt_path` 位于上传目录之外的受限目录。
3. 调用前清除用户传入的信任变量，向本次子进程传递可信回执路径和独立固定的文件摘要。TDEkit 按原始字节核对回执，再查验任务绑定、势和授权字段。站点应保留审核原件和摘要，防止上传者同时替换两者。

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

恢复时还要提供相同的外部回执及独立摘要。`execution_allowed` 须为真，`evidence` 须为非空对象。两项适用性标志分别审核。缺少可信回执时，ML-IAP 在执行前被拒绝，普通势仅能产生两个标志均为假的探索性结果。`irradiation_validated=false` 总是使 `exploratory=true`。授权启动探索性探针不会自动批准常规 MD 或辐照应用。

## 恢复和结果解释

- 同一工作目录只允许一个写进程。`job_manifest.json` 绑定完整配置、结构、参考、势、额外文件、程序和热态摘要。变更输入后请用新目录。每次尝试写入 `cases/<键摘要>/attempt-<随机编号>/`，保留原生输入、输出、轨迹、`recoil.json`、`occupancy.json` 和占位参考。完结记录 `complete-<摘要>.json` 原子落盘，含方向、能量、重复、阶段、热态与结果摘要。重启按记录和证据逐项复核，损坏或不完整时只在新目录重跑对应事件。旧记录保留供审计。完整恢复需保留整个工作目录，不能仅复制汇总文件。
- `tde_summary.json` 的 `status` 描述作业执行是否完成。`directions[].points` 仅统计搜索样本，`verification` 使用独立池。损伤判据为同一末帧同时存在空位和多余原子。记录单占位反位，按缺陷类别分别给出参考位点团簇和大小直方图。`occupancy.json` 还包含逐帧位点、可用 ID、团簇成员和几何。计数不能确定物理缺陷配对或稳定寿命。
- 每个能量的 `probability` 只用有效重复，`wilson_95` 描述该能量的概率区间。缺失项列在 `missing_repeats`，没有有效样本时概率和区间均为空。`upward_brackets_eV` 只列相邻能量中满足 `p_low < p_threshold ≤ p_high` 的实测对，缺测点不会被跨过。`bracket_widths_eV` 给出每一宽度，仅唯一跨越时报告 `precision_eV`。这些宽度描述采样分辨率，不能解释为阈能的置信区间。`single_point`、`no_crossing`、`crossed`、`multiple_crossings`、`incomplete` 分别表示单点、未跨越、唯一跨越、多重跨越和缺测。`observed_decrease` 按能量升序比较相继取得的有效实测概率，允许中间有缺测点。例如 `[1, null, 0]` 会标记回落，`[0, null, 1]` 不形成向上跨越区间。该标记只描述观测值，不能据此判断下降具有统计显著性。
- 旧接口 `TDESearch.exponential_growth_search` 返回供后续搜索使用的范围。若起始能量已出现损伤，返回的下界 `init_energy / 2` 未经实测，不能用该范围证明概率跨越。作业汇总只使用实测网格构造区间。

## 独立交接与统计边界

单卡 Si 示例可用以下代码填入现有 v1 作业的引擎、命令和势函数字段。摘要须独立核实，指向导出产物。

```python
from tdekit import standalone_mace

job.update(standalone_mace(
    inputs, "model/export_manifest.json", elements=["Si"],
    artifact_sha256=verified_digest, executable="lmp", gpus=1,
))
```

GPU 导出自动补齐 Kokkos 参数，ML-IAP 会追加所需的包选项。CPU LibTorch 使用 `gpus=0`。
自定义启动器可保留经审核的命令，用 `tdekit.mace_potential` 仅生成 `potential` 字段。
保存作业后，`tdekit --standalone --inspect --config job.json` 返回预检 JSON，
不加载权重、不启动引擎、不授权运行。顶层 `cell_A` 为结构晶胞矩阵，
`thermal_temperatures_K` 按搜索与验证的热态输入顺序给出反冲前瞬时动温，
按 3N 个自由度计算并保留整体漂移，不能证明已平衡。

### 如何判断统计证据

对已核实的 v1 摘要调用 `tdekit.assess_credibility(summary)`。新摘要自带
`credibility` 字段。1.1.0 的统计筛查不能单独确定阈能，`threshold_established=false`，
新摘要顶层和 `credibility` 均为 `exploratory=true`。势函数的 `md_validated` 和
`irradiation_validated` 仍分别沿用回执值。完整恢复旧结果时保留原文件字节，旧顶层
`exploratory` 可能只反映势资格，应通过上述函数解读。统计筛查要求各方向搜索和独立验证完整，无观测下降，
上穿的相邻两点 Wilson 95% 区间严格分居阈值两侧，且两阶段能量区间存在正宽度交集。
逐点区间未校正多重比较。`precision_eV` 仅为能量网格间距。步长、时长、尺寸收敛，
方向覆盖、热态独立性和缺陷持续性仍需独立证据。筛查通过后仍属探索。

### 可选的无标签反馈

从已核实的原生结果按完成记录摘要选择 **搜索** 记录 `record`，保留完整作业目录。用实际的热初态种子 `thermal_seed` 和从 0 开始的占位帧索引，提名第 1 帧供人工复核。

```python
from tdekit import export_feedback

export_feedback("runs/scan", "review-001", case_sha256=record["sha256"],
                seed=thermal_seed, selections={1: ("short_range", None)})
```

提供人工标注原因
`high_energy`、`short_range` 或 `uncertain`，后者须附力不确定度（eV/Å）。
仅接受已完成的搜索记录，拒绝验证记录。输出仅有全周期几何的 `candidates.extxyz`
与记录请求能量、方向、时刻、不同原子间的最短周期距离及来源摘要的 `feedback.json`。
每帧 2–4096 个原子，每包 EXTXYZ 最多 64 MiB，元数据最多 4 MiB。仅供候选复核，须另行去重、分组、排除受保护数据及审批标注。
