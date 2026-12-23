# 反冲模拟工作流

使用 GPUMD 5.9.1 或 LAMMPS 时，建议直接看[单作业指南](tde-job.md)；下面的 Python 兼容示例沿用 GPUMD 5.3 语法。

## 独立使用

通过 `python -m pip install tdekit`（或在源码根目录运行 `python -m pip install .`）即可使用核心接口，无需平台账号、数据库或训练库。需要进程内 OVITO 或晶体对称约化时，安装 `python -m pip install "tdekit[analysis]"`；模拟引擎、势文件和初态需自行提供。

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

| `mode` | 方向选择规则 |
| --- | --- |
| `legacy`（默认） | 整数晶向按 `l, k, h` 首个非零分量的符号取正，斐波那契球面保留 `z >= 0` 的点；只用于复现历史输入，不代表正反方向等价。 |
| `full` | 保留完整球面。对于非立方晶体，传入 `cell=atoms.cell` 按实际晶胞基矢计算角度。 |
| `symmetry` | 从完整球面出发，传入全周期 ASE `atoms` 和从 1 起算的 PKA `atom_id`。只有实际对称操作能同时映射该位点（含元素）和有向矢量时才合并，默认 `symprec=1e-5` Å。 |

表格返回 `(h, k, l, theta, phi)` 或 `(x, y, z, theta, phi)`（角度单位为度）；底层的 `generate_crystal_directions` 和 `generate_uniform_directions` 支持相同的模式。需要保留完整等价轨道和原始请求时，请用 `direction_orbits` 或[单作业接口](tde-job.md)。（斐波那契网格本身未必包含精确对称伙伴。）

### 只运行 GPUMD

准备好带速度的单帧 `restart.xyz`、NEP 势文件，并确保 `gpumd` 在 `PATH` 中：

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

设 `defects_analysis=False` 后，`run_in` 会原样传给 GPUMD，支持自适应时间步、仅保存重启文件或不输出轨迹。成功时返回 `(-1, case)`，JSON 记录 `status="engine_only"` 与 `frenkel_pairs=null`（`-1` 表示缺陷数未知，此模式不会写出 `recoil.json` 或 `occupancy.json`）。默认 `clean=True` 会在成功后删除算例目录并保留 JSON 记录。如需分析或使用 `run_trial` / `run_recoil`，仍须提供从 `0 fs` 开始的完整轨迹。

### 共享势和受管输入

| 入口 | 默认链接策略 |
| --- | --- |
| 原生 `run_gpumd`、`GPUMDBackend` 及兼容调用 | 历史 `nep_path` 允许软硬链接；新增的 `extra_files` 默认只接收普通单链接文件。 |
| 原生 LAMMPS、CP2K 及对应后端 | `extra_files` 默认采用 `input_policy="managed"`（命令内部的路径由引擎自行解析，请自行审核）。 |
| `inspect_job`、`run_job`、CLI 及受管作业 | 仅限受管策略，拒绝软硬链接，且 JSON 中不允许设置 `input_policy` 或 `runtime`。 |

旧式本地 GPUMD 调用若未传 `nep_path`、`input_policy` 和 `expected_sha256`，仍会自动复制启动目录下的 `nep.txt`；受管模式不会隐式查找，请显式传入 `nep_path` 或在 `extra_files` 中登记。

在本地或集群上读取自己审核过的共享文件时，可显式开启 `input_policy="trusted"`（例如 `run_lammps(atoms, "fresh", commands, extra_files={"Si.sw": "shared/Si.sw"}, input_policy="trusted")`），程序会解析目标路径、防止复制途中被修改，并创建独立副本。显式指定 `"managed"` 也会同步收紧 GPUMD 的 `nep_path`。用于服务端时，请提前准备单链接普通副本，并单独校验可执行文件与模型。

## GPUMD

把 `gpumd` 放入 `PATH`（或传入 `executable`），并在 `run_in` 含 `potential nep.txt` 时提供 `nep_path`。TDEkit 会新建算例目录，写入 `nep.txt`、`model.xyz`、`run.in` 及日志 `gpumd.out`。请按反冲能量选择合适的时间步和输出间隔；断点重启需使用同一势函数生成的 `restart.xyz`：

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

这段 1 fs 模拟仅用来演示文件流转；正式研究请选定合理的观测窗口并检查首末帧。想识别初态已有缺陷时，请显式提供无缺陷的 `reference` 文件（省略时默认以撞击前构型作参考）。

## 初速度

`atoms.info["velocities"]` 保存笛卡尔速度（Å/fs）。默认 `mode="impulse"` 给选定原子叠加一个对应指定能量（eV）的速度增量，因此总动能变化还会受 PKA 原有热速度影响（0 eV 且 `center_pka=False` 时初态不变）。`mode="replace"` 保留旧版行为：直接替换 PKA 速度，并在其余原子上补偿净动量变化。

## OVITO

平台支持时，将 OVITO 和 TDEkit 装在同一环境即可。若打算把轨迹拿到另一台机器分析，可设 `defects_analysis=False, clean=False`，复制算例目录并先建好输出目录，再运行：

```bash
python -m tdekit.defects_analyzer --work_dir results --cascade_dir path/to/case --energy 5
```

若使用独立 OVITO 解释器或容器，把启动命令前缀传给 `ovito_command` 即可（外部环境只需 NumPy 和 OVITO）。使用容器时需挂载算例目录以及脚本所在目录（含 `_analysis.py` 和 `occupancy.py`）。旧版 `analyze_cascade` 优先读 `model.xyz`，只有 `dump.xyz` 时会用第 0 帧作相对参考（无法发现初态已有缺陷）：

```python
search = TDESearch("runs", ovito_command=["/path/to/ovito-python"])
# Or a user-provided container:
search = TDESearch("runs", ovito_command=["apptainer", "exec", "/path/to/ovito.sif", "python"])
```

兼容性见 [OVITO 安装指南](https://docs.ovito.org/python/introduction/getting_started/installation.html)。在分析和验收完成前请保留算例文件；缺陷摘要缺失或无效会直接报错。

## LAMMPS

向 `tdekit.lammps.run_lammps` 传入 ASE 结构和 `read_data` 之后的 LAMMPS 命令。适配器采用 `metal` 单位与 `atomic` 风格，原子 ID 按 ASE 顺序从 1 编号，元素类型按字母序分配。ASE 会把晶胞、坐标和速度转换到 LAMMPS 模拟盒基底，方向相关命令和矢量对比也请保持在同一基底下：

```bash
python examples/lammps_recoil.py /path/to/fresh/smoke-output --executable lmp
```

该示例用 Lennard-Jones 势模拟 32 个 Ar 原子的两组四步 NVE（0 与 1 eV），核验原子 ID、坐标/速度有限性以及 dump 中的初始反冲能量（已在 macOS、LAMMPS 30 Sep 2026、ASE 3.27.0 上验证）。

## CP2K

向 `tdekit.cp2k.run_cp2k` 传入带显式速度的 ASE 结构和 CP2K MD 输入，在 `FORCE_EVAL / SUBSYS` 下用 `@INCLUDE "tdekit-state.inc"` 替代原有的 CELL、COORD 和 VELOCITY 段。适配器以 Å 写入坐标与晶胞矢量、将速度换算为 bohr/原子时间单位，并用元素符号作 KIND 名（各 KIND 质量需与 ASE 保持一致）。请保持晶胞/泊松边界条件一致、提供基组和赝势，并关闭会重置或缩放初速度的选项：

```bash
python examples/cp2k_recoil.py /path/to/fresh/smoke-output --executable cp2k.psmp
```

这个 Quickstep PBE 水分子示例运行两步 0.1 fs NVE（0 与 1 eV），检查 SCF 收敛、轨迹与速度帧以及初始动能（请确保 CP2K 能找到 `BASIS_MOLOPT` 和 `GTH_POTENTIALS`）。

若要在源码目录复现 GPUMD 双算例检查（OVITO 在独立环境时加上 `--ovito-command`）：

```bash
python examples/gpumd_recoil.py /path/to/fresh/smoke-output --executable gpumd
```

它使用仓库自带的 GeTe 模型与势文件，校验零时刻帧、0.2 fs 末帧、重启文件、热力学输出、初速度和 Wigner–Seitz 摘要。

## 有界离位阈能搜索

`TDESearch.find_tde` 用于搜索弗伦克尔对出现概率跨越目标值的能量位置：如果指数倍增序列会越过 `max_energy`，它会先精确测一次 `max_energy`；只有当阈值两侧都被观测到后才开始二分，并用独立的验证池检验中点（或必要的上界）。搜索或验证失败时抛出异常，成功则返回 `(energy_ev, verification_probability)`。

通过 `sample_inputs` 和 `verification_inputs` 传入互不重叠的重启文件列表（长度分别等于 `num_samples` 和 `verification_samples`）。程序会在组内和跨组校验物理状态指纹（忽略文件名与注释），但热初态本身的统计独立性仍需调用者保证；同一池内的初态会在不同能量间配对复用。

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

每个完成的算例都会写出独立的 JSON 回执（含能量、方向、输入摘要和弗伦克尔对数），默认清理不会删除这些回执；传 `clean=False` 还能保留原始引擎输出和轨迹。二分法假定损伤概率近似单调，`precision` 只代表区间宽度而不是统计误差；响应非单调时，建议改用显式能量网格扫描并逐样本查看。

## 从 1.0.0 迁移

- `TDESearch.run_cascade_simulation` 仍返回 `(count, case)` 且 `index` 从 0 开始，而 `RecoilEvent.atom_id` 和对称模式 `atom_id` 从 1 开始。六参数 `RecoilResult(...)` 构造函数保持兼容；手动构造时新增的 `pka_kinetic_energy_change_ev` 与 `final_pka_energy_ev` 默认为 `None`（`run_recoil` 会计算两者）。
- `count_defects(frame, data)` 继续作为 OVITO 回调保留。`final_defect_summary.txt` 保持制表符分隔的 `Timestep`、`Frenkel_pairs`；`defect_evolution_history.txt` 首列为保留四位小数的 `Energy(eV)`。`Timestep` 是从 0 起的帧号，物理时间请读 `time_fs`（LAMMPS `metal` 的 ps 会乘 1000）。数值型 LAMMPS 原子类型配合元素名参考时请提供完整 `type_map`。
- 公开的 `dump_xyz` 保留 8 位科学计数法小数，而写给 GPUMD 的 `model.xyz` 改用 16 位以减少初速度舍入误差。`replace` 按 ASE 单位精确设置 PKA 末态动能并补偿净动量，`impulse` 把能量赋给速度增量，请分开核对增量能量与总动能变化。
- 重复运行同一个热态不能替代独立试验，请为搜索与验证准备互不重叠的初态池。如果起始能量已发生损伤，旧接口 `exponential_growth_search` 仍返回未经实测的 `init_energy / 2`，不可作为实测跨越依据；作业汇总只在相邻实测点间标记向上跨越，`observed_decrease` 只反映观测回落，不做显著性判断。
- 独立 MACE 接口与分析工具见 [1.1.0 变更说明](preview.md)，原有方向默认值与返回结构保持不变。
