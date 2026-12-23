# 从硅单次反冲到方向扫描

先核对初始冲量。1 fs 轨迹足以暴露单位错误，末帧却很难说明缺陷能否持续存在。下例以晶体硅作对照。换用其他材料时，结构、位点、引擎输入与验证方案都要重新检查。

## 选择位点与晶向

```python
import numpy as np
from ase.build import bulk
from tdekit import cartesian_direction, generate_direction_table

si = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
pka_id = 1
assert len(si) == 216 and si[pka_id - 1].symbol == "Si"
unit = cartesian_direction([1, 1, 0], si.cell)
np.testing.assert_allclose(unit, np.array([1, 1, 0]) / np.sqrt(2))
grid = generate_direction_table(1, cell=si.cell, mode="full")
assert len(grid) == 26
```

PKA 编号从 1 开始。本例位点来自理想周期晶格。研究缺陷或界面时，应记录实际位点环境，在施加冲量前检查占位。晶向 [u v w] 与**输入晶胞**的三个行向量相乘。若各轴扩胞倍数不同，请先转换常规胞晶向指标。只有对称操作可同时映射位点和矢量时，才能合并正反方向。

## 准备两组对照

使用 1.1.0 源码中的生成器并安装分析依赖。将 `LMP` 设为 LAMMPS 可执行文件绝对路径，`SI_SW` 指向来源可信、采用 metal 单位的 Si Stillinger–Weber 势文件。在仓库根目录执行，输入目录应为新目录。

```bash
python examples/si_recoil_job.py runs/si --engine lammps --potential "$SI_SW" --command "$LMP"
tdekit --standalone --inspect --config runs/si/job.json
```

检查 `n_planned=4`（两个能量点，各有一份搜索态和一份验证态），以及 `sample_times_fs=[0, 0.5, 1]`。对照可信来源核实势文件摘要。生成器抽取两组 300 K Maxwell 速度，移除质心运动。这些合成状态用于测试接口。科研扫描应提供具备相关时间记录的热平衡快照，搜索池和验证池互不重叠。

0 eV 冲量保持初速度不变。1 eV 时，在一致的单位制下速度增量满足 `m |Δv|² / 2 = 1 eV`。热速度会给动能变化带来交叉项 `m v · Δv`。将请求能量与 `recoil.json` 中的**速度增量对应能量**比较，再核对零时刻的实测速度。

## 选择引擎

| 路线 | 执行前的检查 |
| --- | --- |
| LAMMPS + SW | 生成器采用 NVE，步长 0.125 fs，在 metal 单位下为 0.000125 ps。核对元素顺序、原子 ID 与输出时钟。 |
| LAMMPS + MACE | 参照[导出教程](joint.md)。ML-IAP 需核实制品、Kokkos 构建与 GPU 实际使用情况。SW 对照无法检验 ML-IAP。 |
| GPUMD + NEP | 按[GPUMD 生成器](tde-job.md)提供单元素 Si NEP4 文件。使用 NEP–ZBL 时检查兼容的完整势及其[切换区](pair_force.md)。TDEkit 不自动叠加斥力。 |
| CP2K | 电子结构对照使用[单次反冲接口](single-recoil.md)，自行准备适用的输入文件。可恢复的扫描命令支持 LAMMPS 与 GPUMD。 |

下列命令将启动四次 SW 试验。请先核对工作量。保持输入不变，重复命令即可恢复。

```bash
tdekit --standalone --config runs/si/job.json --work-dir runs/si-output
```

## 检查缺陷

每次试验都要将 `occupancy.xyz` 与参考晶格对照。OVITO 将原子分配到 Wigner–Seitz 晶胞。先检查初始帧，再比较各次试验同一物理时刻 `occupancy.json` 中的空位数与多余原子数。末帧两项均大于零时，扫描记为损伤。反位缺陷单独统计。离位原子随后可能复合，应先检查[占位随时间的变化](occupancy.md)，再解释末帧。

```python
import json
from pathlib import Path
from tdekit import assess_credibility

summary = json.loads(Path("runs/si-output/tde_summary.json").read_text())
print(summary["n_completed"], summary["n_planned"])
for direction in summary["directions"]:
    for point in direction["points"]:
        print(point["energy_eV"], point["n_damaged"], point["n_valid"], point["wilson_95"])
print(assess_credibility(summary)["reasons"])
```

## 细化扫描

1. 扫描前确定观测时刻、缺陷判据和目标概率。减小时间步长时保持相同的物理观测时长。分别增大晶胞、延长轨迹。
2. 在新[作业](tde-job.md)中指定 `direction_scan`、方向列表与初始能量网格。核对计划试验数。配对取样时，跨能量复用热态不会增加单点独立重复数。
3. 在概率上穿目标的相邻实测点之间加密网格。记录缺测、回落与多重跨越，另用独立状态池核验区间。没有跨越时，阈能仍未确定。
4. 分别报告有效次数、[逐点 Wilson 区间](damage_scan.md)与网格跨越宽度。即使区间得到统计支持，仍须验证物理收敛性和势函数短程适用性。TDEkit 1.1.0 保留 `threshold_established=false`。
