# 单次反冲接口

单次反冲接口让 GPUMD、LAMMPS 和 CP2K 共用同一套反冲事件定义与轨迹检查逻辑。各后端直接复用原生引擎运行器，势函数、时间步长、积分方式和输出频率都由你自由指定：

```python
from tdekit.core import read_restart
from tdekit.recoil import GPUMDBackend, RecoilEvent, run_recoil

atoms = read_restart("restart.xyz")
backend = GPUMDBackend(
    commands=[
        "potential nep.txt", "ensemble nve", "time_step 0",
        "dump_exyz 1 1 0", "run 1",
        "time_step 0.1", "dump_exyz 2 1 0", "run 2",
    ],
    nep_path="my_potential.txt",
)
result = run_recoil(
    atoms, RecoilEvent(atom_id=1, energy_ev=1.0, direction=[1, 0, 0]),
    backend, "runs/one_recoil", sample_times_fs=[0, 0.2],
)
for frame in result.frames:
    print(frame.time_fs, frame.atom_ids, frame.velocities_angstrom_fs)
```

原子 ID 按 ASE 输入顺序从 1 起算，反冲方向在施加前会先归一化。默认 `impulse` 模式把指定能量赋给速度增量（如果存在热初速度，总动能变化还会包含交叉项；0 eV 冲量则保持初态完全不变）。可选的 `replace` 模式沿用原有的速度替换与动量补偿逻辑。显式给出的 `atoms.info["velocities"]`（Å/fs）优先级高于 ASE 动量。

上面的示例沿用 GPUMD 5.3 语法，GPUMD 5.9.1 命令见[单作业指南](tde-job.md)。三个后端都支持单个可执行文件路径或命令前缀（如 `["mpirun", "-np", "2", "/opt/lmp"]`），附加文件通过 `extra_files={"Si.sw": "potentials/Si.sw"}` 传入。目标目录必须是新建目录，且不要占用保留的输入或回执文件名。`replace` 模式下，回执会分别记录 PKA 本身和整个体系的动能变化。

## 后端输出要求

| 后端 | 统一接口读取的输出 |
| --- | --- |
| `GPUMDBackend` | 含 `Time`（fs）、坐标、速度和势能的 `dump.xyz`。已验证的 GPUMD 5.3 示例用 `dump_exyz` 单独导出零时刻帧。 |
| `LAMMPSBackend` | 通过 `dump ... custom ... id type x y z vx vy vz` 和 `dump_modify ... time yes units yes` 生成的 `trajectory.dump`（`metal` 单位，时间以 ps 读取）。即使行乱序也会按 ID 对齐，受限三斜晶胞由 ASE 还原回输入笛卡尔基底。 |
| `CP2KBackend` | 引入 `tdekit-state.inc` 的固定晶胞 Quickstep NVE/NVT 输入，输出 `<project>-pos-1.xyz`、`<project>-vel-1.xyz` 和 `<project>-1.ener`（保持 `project` 与输出前缀一致，使用默认单位和匹配的 KIND 质量）。程序会同步校验位置、速度和能量记录。 |

CP2K 的 XYZ 不包含晶胞，因此后端每帧沿用输入晶胞；CP2K 和 GPUMD 按元素与输出顺序识别原子，而 LAMMPS 使用显式 ID（结果中的 `atom_identity` 会注明采用哪种方式；仅靠顺序无法发现同种原子的互换）。

在写出 `recoil.json` 回执之前，程序会检查引擎是否正常结束、每帧晶胞/位置/速度是否有限、元素和周期性是否一致、时间是否严格递增并与 `sample_times_fs` 对应，以及是否存在等价的零时刻帧。默认绝对容差为时间 `1e-5 fs`、初始位置（允许周期折回）和晶胞 `2e-6 Å`、初速度 `2e-7 Å/fs`。检查失败时抛出异常，并保留原始文件便于排查。

给仓库自带的小型示例加上 `--unified` 即可直接测试统一接口：

```bash
python examples/lammps_recoil.py /path/to/lammps-check --unified
python examples/cp2k_recoil.py /path/to/cp2k-check --unified
python examples/gpumd_recoil.py /path/to/gpumd-check --unified
```

格式细节参见 [GPUMD 轨迹格式](https://gpumd.org/gpumd/output_files/dump_xyz.html)与 [CP2K 速度单位](https://manual.cp2k.org/cp2k-2024_2-branch/CP2K_INPUT/MOTION/PRINT/VELOCITIES.html)。
