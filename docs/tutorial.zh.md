# 从硅单次反冲到方向扫描

做反冲模拟时，建议第一步先检查初始冲量。1 fs 的短轨迹虽然看不出缺陷能否稳定保留，但足以暴露单位或速度换算错误。下面以晶体硅为例；换用其他材料时，请同步替换结构、撞击位点、引擎输入和验证方案。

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

PKA 编号从 1 开始。本例选在理想周期晶格上；研究缺陷或界面时，请记录局域位点环境，并在施加冲量前确认初始占位。晶向 `[u v w]` 乘的是**输入晶胞**的三行基矢，若各轴扩胞倍数不同，请先换算为输入晶胞指标。除非对称操作能同时映射位点和方向矢量，否则请保留正反两个方向。

## 准备两组对照

在源码目录（已安装 `analysis` 扩展）中，将 `LMP` 设为 LAMMPS 可执行文件绝对路径，`SI_SW` 指向 `metal` 单位制下的 Si Stillinger–Weber 势文件，然后新建输入目录并执行预检：

```bash
python examples/si_recoil_job.py runs/si --engine lammps --potential "$SI_SW" --command "$LMP"
tdekit --standalone --inspect --config runs/si/job.json
```

确认输出中的 `n_planned=4`（两个能量点 × 搜索态与验证态各一份）和 `sample_times_fs=[0, 0.5, 1]`，并核对势文件 SHA-256。生成器会抽取两组去掉质心运动的 300 K Maxwell 初速度，只用来测试接口；正式研究应提供记录过相关时间的热平衡快照，并确保搜索池和验证池互不重叠。

采用 `impulse` 模式时，0 eV 不会改变初速度；1 eV 会给 PKA 叠加满足 `m |Δv|² / 2 = 1 eV` 的速度增量。如果原子本来就在热运动，总动能变化还会混入交叉项 `m v · Δv`，因此核对能量时应看 `recoil.json` 中的**速度增量能量**，再对照零时刻的实测速度。

## 选择引擎

| 计算路线 | 启动前重点检查 |
| --- | --- |
| LAMMPS + SW | 使用 NVE，步长 `0.125 fs`（`metal` 单位下为 `0.000125 ps`）；核对元素顺序、原子 ID 和输出时间。 |
| LAMMPS + MACE | 参考[导出与联合教程](joint.md)。ML-IAP 需确认导出制品、Kokkos 编译选项和实际 GPU 使用情况（SW 测试无法替代 ML-IAP）。 |
| GPUMD + NEP | 按 [GPUMD 生成器](tde-job.md)提供单元素 Si NEP4 文件；使用 NEP–ZBL 时核对完整势文件及[切换区](pair_force.md)（TDEkit 不会自动叠加排斥项）。 |
| CP2K | 通过[单次反冲接口](single-recoil.md)自行传入 DFT 输入模板（可恢复扫描 CLI 支持 LAMMPS 和 GPUMD）。 |

下面的命令会启动四次 SW 试验；中断后保持输入不变，重复运行同一命令即可续跑：

```bash
tdekit --standalone --config runs/si/job.json --work-dir runs/si-output
```

## 检查缺陷

用 OVITO 的 Wigner–Seitz 分析把每次试验的 `occupancy.xyz` 与参考晶格比对。先看零时刻是否干净，再在统一物理时刻读取 `occupancy.json` 中的空位和多余原子数。末帧两项都大于零时记为发生损伤（反位缺陷单独统计）。由于离位原子随后可能复合，解读末帧前建议先查看[占位随时间的变化](occupancy.md)：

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

1. 开始前先定好观测时刻、缺陷判据和目标概率。缩小时间步长时保持物理总时长不变，晶胞尺寸和观察窗收敛性请分开检验。
2. 新建 [job](tde-job.md) 并设为 `mode="direction_scan"`，先用较粗的能量网格并确认计划试验数 `n_planned`。采用 `paired` 配对取样时，跨能量复用初态不会增加单点的独立重复次数。
3. 在概率向上跨过目标值的相邻实测点之间加密网格；如实记录缺测、概率回落和多重跨越，并用独立的验证态池复核区间（没有跨越说明阈能尚未确定）。
4. 分别报告有效试验数、[逐点 Wilson 区间](damage_scan.md)和网格跨越宽度。即使区间通过了统计筛查，物理收敛性和势函数短程适用性仍需另行验证，因此 TDEkit 1.1.0 始终保留 `threshold_established=false`。
