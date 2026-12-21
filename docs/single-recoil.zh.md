# 单次反冲接口

GPUMD、LAMMPS 和 CP2K 共用同一套反冲事件与轨迹验收接口。各后端复用对应引擎的运行程序，接收原生输入。势函数、时间步长、积分方法和采样间隔由调用者指定。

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

原子 ID 按 ASE 输入顺序从 1 开始，反冲方向用笛卡尔矢量表示，施加事件前会归一化。默认 `impulse` 模式将指定能量赋给速度增量，体系动能变化还包含与初始速度有关的交叉项。零能量冲量保持初态不变。可选的 `replace` 模式沿用速度替换和动量补偿方法。验收记录给出根据准备好的初态计算出的增量能量及总动能变化。若显式提供 `atoms.info["velocities"]`（Å/fs），其优先级高于 ASE 动量。

上例使用 GPUMD 5.3 语法。GPUMD 5.9.1 命令见[单作业接口](tde-job.md)。三个后端均可传入单个可执行文件路径或 `["mpirun", "-np", "2", "/opt/lmp"]` 等命令前缀。通过 `extra_files={"Si.sw": "potentials/Si.sw"}` 暂存附加文件。原生引擎命令由调用者审核，目标目录必须为新目录，不允许占用引擎输入和回执文件名。`replace` 使用 ASE 单位常数精确指定 PKA 末态动能，回执同时记录该原子和整个体系实际动能变化。

## 后端输出要求

| 后端 | 统一接口读取的输出 |
| --- | --- |
| `GPUMDBackend` | `dump.xyz` 应含以 fs 为单位的 `Time`、位置、速度和势能。已验证的 GPUMD 5.3 示例使用 `dump_exyz` 并单独输出零时刻帧。 |
| `LAMMPSBackend` | 通过 `dump ... custom ... id type x y z vx vy vz` 和 `dump_modify ... time yes units yes` 输出 `trajectory.dump`。采用 `metal` 单位制，读取以 ps 表示的时间。即使输出行乱序，也按 ID 对齐原子。ASE 将受限三斜晶胞的输出转换回输入时的笛卡尔基底。 |
| `CP2KBackend` | 使用包含 `tdekit-state.inc` 的 Quickstep 固定晶胞 NVE 或 NVT 输入。输出 `<project>-pos-1.xyz`、`<project>-vel-1.xyz` 和 `<project>-1.ener`。`project` 必须匹配输出前缀。采用默认位置和速度单位，KIND 质量须与 ASE 初态一致。读取程序同步位置、速度、能量记录，并根据采样速度和输入质量复核动能。 |

CP2K 的 XYZ 不含晶胞，后端逐帧沿用输入晶胞。CP2K 与 GPUMD 按元素和输出次序辨识原子。返回的 `atom_identity` 标明使用的是这种方式还是 LAMMPS 显式 ID。仅凭次序无法检测同种元素的原子互换。

引擎必须正常结束。每帧晶胞、位置与速度均须为有限值，元素和周期性须匹配，引擎时间严格递增并符合 `sample_times_fs`。必须有与输入等价的零时刻帧。默认绝对容差为时间 `1e-5 fs`、初始位置与晶胞 `2e-6 Å`、初速度 `2e-7 Å/fs`。比较初始位置时允许等价的周期镜像。结果对象在内存中保存轨迹帧，原始输出留在算例目录。无效运行会抛出异常并保留文件。仅在验收成功后写出 `recoil.json`。

给现有小型算例加上 `--unified` 即可测试统一接口。原有引擎运行和 TDE 搜索入口仍可使用。

```bash
python examples/lammps_recoil.py /path/to/lammps-check --unified
python examples/cp2k_recoil.py /path/to/cp2k-check --unified
python examples/gpumd_recoil.py /path/to/gpumd-check --unified
```

参见 [GPUMD 轨迹格式](https://gpumd.org/gpumd/output_files/dump_xyz.html)与 [CP2K 速度单位](https://manual.cp2k.org/cp2k-2024_2-branch/CP2K_INPUT/MOTION/PRINT/VELOCITIES.html)。
