# 反冲模拟工作流

GPUMD 5.9.1 和 LAMMPS 可直接使用[单作业接口](tde-job.md)。以下 Python 兼容示例使用 GPUMD 5.3 的命令。

## 独立使用

在源码根目录运行 `python -m pip install .` 即可使用 ASE 和 NumPy 支持的核心接口，无需平台账号、数据库或训练软件。需要进程内 OVITO 或晶体对称性约化时，运行 `python -m pip install ".[analysis]"`。反冲模拟另需用户提供引擎、兼容势和初态。

### 方向采样

```python
from ase import Atoms
from tdekit import generate_direction_table, generate_uniform_direction_table

assert len(generate_direction_table(1)) == 13
assert len(generate_uniform_direction_table(100, mode="legacy")) == 50
assert len(generate_direction_table(1, mode="full")) == 26
assert len(generate_uniform_direction_table(100, mode="full")) == 100

# 此处仅用单原子立方晶胞演示对称性。
cell = Atoms("Si", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
table = generate_direction_table(1, mode="symmetry", atoms=cell, atom_id=1)
assert len(table) == 3
```

| `mode` | 方向与适用范围 |
| --- | --- |
| `legacy`（默认） | 整数晶向按 l、k、h 的首个非零分量取正，斐波那契球面采样保留 z ≥ 0 的点。用于复现历史输入，不能据此断言反向碰撞等价。 |
| `full` | 保留完整球面。非立方晶体用 `generate_direction_table(1, mode="full", cell=atoms.cell)`，角度按实际晶格行矢量组合计算。 |
| `symmetry` | 从完整球面出发，要求全周期 ASE 结构和从 1 起算的 PKA `atom_id`。用实际结构同时变换元素位点和有向矢量，只有实际操作将该位点和方向映回所选位点的相应方向时才合并。默认 `symprec=1e-5` Å。 |

晶向表返回 `(h, k, l, theta, phi)`，均匀表返回 `(x, y, z, theta, phi)`，角度均用度。底层的 `generate_crystal_directions` 和 `generate_uniform_directions` 也支持这三种模式。无晶胞时晶向角度沿用正交等轴约定。需要跨位点的完整等价方向、请求和权重依据时，使用 `direction_orbits` 或[单作业接口](tde-job.md)。斐波那契采样点可能没有精确的对称伙伴。

### 只运行 GPUMD

以下代码从单帧、含速度的 `restart.xyz` 读取初态。将 `nep_path` 替换为受信的共享势路径，保证 `gpumd` 在 PATH 中。

```python
from tdekit import TDESearch

search = TDESearch("runs", direction=[1, 0, 0])
count, case = search.run_cascade_simulation(
    1.0, input_file="restart.xyz", index=0, mode="impulse",
    defects_analysis=False, clean=False, nep_path="shared/nep.txt",
    run_in=["potential nep.txt", "ensemble nve", "time_step 0.1", "run 10"],
)
assert count == -1
print(search.work_dir / case)
```

`defects_analysis=False` 原样执行 GPUMD 命令行列表，也可自定义时间步、仅保存重启文件或不输出轨迹。成功时返回 `(-1, case)`，算例 JSON 记录 `status="engine_only"` 和 `frenkel_pairs=null`。这里的 -1 表示缺陷数未知。此路径不写验收用的 `recoil.json`、`occupancy.json`，也不能用于损伤概率。默认 `clean=True` 在成功后清理算例目录，保留算例 JSON。分析、`run_trial` 和 `run_recoil` 仍需从 0 fs 起的完整轨迹，无法推断时间表时显式传入 `sample_times_fs`。

### 共享势和受管输入

| 入口 | 默认链接策略 |
| --- | --- |
| 原生 `run_gpumd`、`GPUMDBackend` 及兼容调用 | 历史 `nep_path` 可指向受信软链接或硬链接，新增 `extra_files` 默认只接收普通单链接源文件。 |
| 原生 LAMMPS、CP2K 和对应后端 | 新增 `extra_files` 默认为 `input_policy="managed"`。原生输入中的路径由引擎读取，调用者负责审核。 |
| `inspect_job`、`run_job`、CLI、平台任务 | 固定使用受管策略。数据文件拒绝软硬链接。JSON 不接受 `input_policy` 或 `runtime`。 |

旧式 GPUMD 本地调用未指定 `nep_path`、`input_policy` 和摘要清单时，若启动目录存在 `nep.txt`，会沿用原有规则将其复制到算例目录，支持 `potential ./nep.txt` 等相对写法。受管模式不会自动查找该文件。请显式传入 `nep_path` 或在 `extra_files` 登记其他势文件名。

原生 Python 接口可显式指定 `input_policy="trusted"`，例如 `run_lammps(atoms, "fresh", commands, extra_files={"Si.sw": "shared/Si.sw"}, input_policy="trusted")`。此模式仅用于本人审核过的本地或 HPC 共享输入。暂存时解析链接目标，核对普通文件身份与复制期间的变化，独占创建独立副本。显式指定 `"managed"` 也会收紧 GPUMD 的 `nep_path`。两种策略都禁止暂存文件覆盖生成的输入。原生程序和命令来自调用者，链接策略只约束暂存文件。向服务提交时先准备普通单链接数据副本，命令与模型须由站点另行验证。

## GPUMD

将 GPUMD 可执行文件放在 PATH 下，或传入 `executable`。如果 `run_in` 中写有 `potential nep.txt`，用 `nep_path` 指定源势文件。TDEkit 新建算例目录，将势文件复制为 `nep.txt`，写入 `model.xyz` 和 `run.in`，将进程输出保存到 `gpumd.out`。请按反冲能量选择时间步长和输出间隔。重启时使用相同势函数下已完成运行的 `restart.xyz`。

```python
from tdekit import TDESearch

search = TDESearch("runs")
count, case = search.run_cascade_simulation(
    energy=5.0,
    input_file="restart.xyz",
    reference="pristine.xyz",
    index=0,
    mode="impulse",
    clean=False,
    nep_path="my_potential.txt",
    run_in=[
        "potential nep.txt",
        "ensemble nve",
        "time_step 0",
        "dump_exyz 1",
        "run 1",
        "time_step 0.1",
        "dump_exyz 10",
        "run 10",
    ],
)
```

示例只模拟 1 fs，用来说明文件流转。正式研究应针对目标体系选择观测时长，并核验首帧与末帧。Wigner–Seitz 分析使用单独指定的占位参考。兼容入口未指定 `reference` 时沿用反冲前的输入结构。要识别初态已有缺陷，请显式传入完好晶格。重复试验需准备独立热初态，记录方向、元素、索引、时间步长和采样方案。

## 初速度

`atoms.info["velocities"]` 保存笛卡尔速度，单位为 Å/fs。`mode="replace"` 沿用原有方法，替换选中原子的速度，在其他原子上补偿净动量变化。`mode="impulse"` 给一个原子叠加笛卡尔速度增量。能量参数是该增量对应的动能，总动能变化还取决于初级碰撞原子（PKA）的初速度。能量为零且保留默认 `center_pka=False` 时，冲量不会改变初始速度与位置。反冲能量单位为 eV。

## OVITO

系统支持时，在同一 Python 环境运行 TDEkit 和原生 OVITO。仅运行引擎可设置 `defects_analysis=False, clean=False`。若在另一台机器上分析，复制轨迹算例目录，在目标 Python 环境安装分析依赖并先创建分析目录，再执行以下命令。

```bash
python -m tdekit.defects_analyzer --work_dir results --cascade_dir path/to/case --energy 5
```

若已有容器或独立分析环境，可用列表传入启动命令前缀。外部解释器只需装 NumPy 和 OVITO。TDEkit 通过绝对路径调用分析脚本，容器需挂载该脚本及同目录的 `_analysis.py`、`occupancy.py` 和算例文件。历史 `analyze_cascade` 默认优先读 `model.xyz`，仅有 `dump.xyz` 时可用第 0 帧作相对参考并输出末帧文本计数。该旧档模式无法发现首帧前已有的缺陷，不能提供单作业验收记录。

```python
search = TDESearch("runs", ovito_command=["/path/to/ovito-python"])
# Or a user-provided container:
search = TDESearch("runs", ovito_command=["apptainer", "exec", "/path/to/ovito.sif", "python"])
```

系统兼容性见 [OVITO 安装指南](https://docs.ovito.org/python/introduction/getting_started/installation.html)。在运行和分析都通过验收之前，保留算例文件。缺陷摘要缺失或无效会报错。

## LAMMPS

向 `tdekit.lammps.run_lammps` 提供 ASE 结构及 `read_data` 之后的 LAMMPS 命令。适配器使用 `metal` 单位制和 `atomic` 原子样式。原子 ID 按 ASE 顺序从 1 开始，元素类型按字母顺序分配。ASE 将晶胞、位置和速度转换至 LAMMPS 模拟盒的基底。涉及方向的命令与矢量比较均须使用同一基底。在命令中给出势参数或文件，路径需能从算例目录访问。

```bash
python examples/lammps_recoil.py /path/to/fresh/smoke-output --executable lmp
```

示例对 32 个 Ar 原子使用 Lennard-Jones 势做两组 NVE 模拟，每组四步，初始反冲能量分别为 0 和 1 eV。检查原子 ID、坐标与速度的有限性，以及从 dump 恢复的实际初始反冲能量。该示例曾在 macOS、LAMMPS 30 Sep 2026 和 ASE 3.27.0 上验证。

## CP2K

向 `tdekit.cp2k.run_cp2k` 提供显式含速度的 ASE 结构和 CP2K MD 输入字符串。在 `FORCE_EVAL / SUBSYS` 下用 `@INCLUDE "tdekit-state.inc"` 代替 CELL、COORD 和 VELOCITY 段。适配器以 Å 写入位置与晶胞矢量，将速度换算为每原子时间单位的玻尔半径数。按 ASE 顺序写入原子，以元素符号作为 CP2K 的 KIND 名称。各 KIND 质量应与 ASE 生成反冲时所用质量一致。晶胞和泊松求解器应采用兼容的边界条件。在 CP2K 输入中提供基组、赝势、积分器和输出设置。核验冲量时，避免使用会重置或缩放输入速度的重启或 MD 设置。

```bash
python examples/cp2k_recoil.py /path/to/fresh/smoke-output --executable cp2k.psmp
```

示例针对一个水分子，使用 Quickstep PBE 做两步 NVE 模拟，步长 0.1 fs。在零能量和 1 eV 反冲下分别核验 SCF 收敛、轨迹与速度帧及实际初始动能。CP2K 必须能从数据目录找到 `BASIS_MOLOPT` 和 `GTH_POTENTIALS`。

在源码目录复现 GPUMD 双算例检查时，备好 GPUMD 和原生 OVITO 后执行以下命令。若集群使用独立分析环境，追加 `--ovito-command` 及解释器命令与参数。

```bash
python examples/gpumd_recoil.py /path/to/fresh/smoke-output --executable gpumd
```

默认输入为仓库原有的 GeTe 模型和势文件。示例检查零时刻帧、NVE 运行 0.2 fs 后的末帧、重启、热力学量的有限性、指定的初速度和 Wigner–Seitz 摘要。该观测时长仅用于软件验证。

## 有界离位阈能搜索

用 `TDESearch.find_tde` 搜索观测到的弗伦克尔对出现概率跨过指定阈值的位置。若指数增长的能量序列将越过 `max_energy`，程序会先精确测试该上限。只有观测到概率位于阈值两侧时才开始二分。区间中点或必要时的上界必须通过一组新样本的验证。搜索或验证失败会抛出异常。返回元组包含报告能量（eV）和实测验证概率。

分别用 `sample_inputs` 和 `verification_inputs` 传入互不重叠的重启文件列表，长度依次等于 `num_samples` 和 `verification_samples`。组内或跨组出现相同物理状态将被拒绝，文件改名或更改注释不构成独立样本。调用者负责确保每组热初态在统计上独立。不同能量点使用同一组初态，以便配对比较。原有的单个 `input_file` 接口可执行单次事件，重复取样和独立验证需分开提供热态池。

```python
energy, probability = search.find_tde(
    init_energy=5.0, max_energy=40.0, precision=0.5,
    num_samples=len(search_restarts), verification_samples=len(held_out_restarts),
    sample_inputs=search_restarts, verification_inputs=held_out_restarts,
    index=0, mode="impulse", clean=False, reference="pristine.xyz",
    nep_path="my_potential.txt",
    run_in=recoil_commands,
)
```

每个处理成功的算例单独写出 JSON 记录，包含能量、方向、输入哈希和弗伦克尔对数。搜索从算例目录读取缺陷摘要。工作目录原有的汇总和历史文件便于串行使用。原有默认清理会保留逐算例 JSON。传入 `clean=False` 还能保留引擎原始输入、输出与轨迹。

二分法适用于损伤概率近似单调的方案。`precision` 限制能量区间宽度，无法量化统计不确定性。响应非单调时，应逐点扫描能量，检查每个样本的结果。

## 从 1.0.0 迁移

- `TDESearch.run_cascade_simulation` 继续返回 `(count, case)`，旧参数 `index` 从 0 起算。`RecoilEvent.atom_id` 和对称性模式的 `atom_id` 从 1 起算。`RecoilResult(directory, engine, atom_identity, frames, velocity_increment_energy_ev, kinetic_energy_change_ev)` 可继续用六个参数构造。手动构造时，新增的 `pka_kinetic_energy_change_ev` 和 `final_pka_energy_ev` 默认为 `None`，`run_recoil` 会实际计算两者。
- `count_defects(frame, data)` 仍可用作 OVITO 回调。`final_defect_summary.txt` 保留制表符分隔的 `Timestep`、`Frenkel_pairs`。历史文件 `defect_evolution_history.txt` 另在首列写入保留四位小数的 `Energy(eV)`。`Timestep` 表示从 0 开始的帧序号。物理时间应读 `time_fs`。LAMMPS metal 轨迹的 ps 乘 1000 得到 fs。数值型 LAMMPS 原子类型配合元素名参考时须提供完整 `type_map`。
- GPUMD 的 `dump_xyz` 仍默认输出八位小数的科学计数格式。写给引擎的 `model.xyz` 改用十六位小数，避免启动速度舍入。`replace` 使用 ASE 单位精确指定 PKA 最终动能，补偿净动量。`impulse` 指定速度增量的动能。请分别查看增量动能和体系实际动能变化，旧模拟值可能有差异。
- 旧版本把同一初态重复运行所得的命中率不适合作独立概率。现在多样本和验证要求独立热态池。旧 `exponential_growth_search` 在首个能量已命中时仍返回推测下界 `init_energy / 2`，该值不能作为实测跨越证据。新汇总只在相邻已测点之间记录向上跨越，`observed_decrease` 只描述实测回落。
- 发布建议为 **1.1.0**，列明新增参数、单位修正及无效输入拒绝条件。若未来更换历史方向默认值、删除旧接口或改变返回结构，应先提供弃用期，再按主版本升级。此建议不改变当前包版本。
