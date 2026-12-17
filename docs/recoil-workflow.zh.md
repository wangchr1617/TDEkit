# 反冲模拟工作流

## GPUMD

将 GPUMD 可执行文件放在 PATH 下，或传入 `executable`。如果 `run_in` 中写有 `potential nep.txt`，用 `nep_path` 指定源势文件。TDEkit 新建算例目录，将势文件复制为 `nep.txt`，写入 `model.xyz` 和 `run.in`，将进程输出保存到 `gpumd.out`。请按反冲能量选择时间步长和输出间隔。重启时使用相同势函数下已完成运行的 `restart.xyz`。

```python
from tdekit import TDESearch

search = TDESearch("runs")
count, case = search.run_cascade_simulation(
    energy=5.0,
    input_file="restart.xyz",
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

示例只模拟 1 fs，用来说明文件流转。正式研究应针对目标体系选择观测时长，并核验首帧与末帧。当前 Wigner–Seitz 工作流以轨迹首帧作为晶格参考，缺陷计数相对于该参考。重复试验需准备独立热初态，记录方向、元素、索引、时间步长和采样方案。

## 初速度

`atoms.info["velocities"]` 保存笛卡尔速度，单位为 Å/fs。`mode="replace"` 沿用原有方法，替换选中原子的速度，在其他原子上补偿净动量变化。`mode="impulse"` 给一个原子叠加笛卡尔速度增量。能量参数是该增量对应的动能，总动能变化还取决于初级碰撞原子（PKA）的初速度。能量为零且保留默认 `center_pka=False` 时，冲量不会改变初始速度与位置。反冲能量单位为 eV。

## OVITO

系统支持时，在同一 Python 环境运行 TDEkit 和原生 OVITO。仅运行引擎可设置 `defects_analysis=False, clean=False`。若在另一台机器上分析，复制轨迹算例目录，在目标 Python 环境安装分析依赖并先创建分析目录，再执行以下命令。

```bash
python -m tdekit.defects_analyzer --work_dir results --cascade_dir path/to/case --energy 5
```

若已有容器或独立分析环境，可用列表传入启动命令前缀。解释器必须能访问已安装的分析脚本和轨迹。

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

分别用 `sample_inputs` 和 `verification_inputs` 传入互不重叠的重启文件列表，长度依次等于 `num_samples` 和 `verification_samples`。组内或跨组出现字节完全相同的文件都会被拒绝。调用者负责确保每组热初态在统计上独立。不同能量点使用同一组初态，以便配对比较。固定初态或 PKA 位点采样仍可使用原有的单个 `input_file` 接口。

```python
energy, probability = search.find_tde(
    init_energy=5.0, max_energy=40.0, precision=0.5,
    num_samples=len(search_restarts), verification_samples=len(held_out_restarts),
    sample_inputs=search_restarts, verification_inputs=held_out_restarts,
    index=0, mode="impulse", clean=False, nep_path="my_potential.txt",
    run_in=recoil_commands,
)
```

每个处理成功的算例单独写出 JSON 记录，包含能量、方向、输入哈希和弗伦克尔对数。搜索从算例目录读取缺陷摘要。工作目录原有的汇总和历史文件便于串行使用。原有默认清理会保留逐算例 JSON。传入 `clean=False` 还能保留引擎原始输入、输出与轨迹。

二分法适用于损伤概率近似单调的方案。`precision` 限制能量区间宽度，无法量化统计不确定性。响应非单调时，应逐点扫描能量，检查每个样本的结果。
