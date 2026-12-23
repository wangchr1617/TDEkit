# CP2K 标签与 NEP 数据集

`read_cp2k_label` 用于解析已完成的 Quickstep `ENERGY_FORCE` 输出，要求包含带索引的 `FORCES|` 表（Hartree/bohr）、GPa 应力张量以及打印出的晶胞和笛卡尔坐标。调用时传入进程退出码和对应的 ASE 结构，读取器会自动校验正常退出、SCF 收敛、晶胞与原子顺序，以及周期折回后是否一致；随后将总能量换算为 eV，力换算为 eV/Å，并按 `virial = stress_GPa * volume_A3 / 160.2176634` 把 CP2K 压缩为正的应力转成维里张量（eV）：

```python
from pathlib import Path

from ase.io import read
from tdekit.cp2k_labels import read_cp2k_label
from tdekit.nep_dataset import DatasetFrame, write_nep_dataset

case = Path("existing-single-point")
atoms = read(case / "frozen_structure.xyz")
label = read_cp2k_label(
    (case / "output.log").read_text(),
    atoms,
    exit_code=int((case / "exit_code").read_text()),
)
frame = DatasetFrame(
    "case-001", "candidate", "thermal-trajectory-005", atoms, label,
    provenance={"source_frame": 42, "source_path": "trajectory-005.xyz"},
)
write_nep_dataset("new-nep-dataset", [frame])
```

跨文件的相关帧请共用同一个来源组 ID（相比单纯的文件名，轨迹、种子或共同母体结构更稳妥）。构建划分时在外部指定 `train`、`development` 和 `test` 角色：只要 `test` 与 `train` 或 `development` 共享来源组或构型，或者任意分区内存在重复构型，导出程序都会直接拒收。（对于已有清单，`audit_partitions` 也支持传入预计算的 `PartitionEntry` 记录，按给定舍入精度检查来源组和周期等价构型。）

在确认是否纳入训练之前，先用 `candidate` 角色暂存数据：程序会写出包含总能量、力和维里的 `candidate.xyz`，以及记录帧顺序、来源组、构型指纹和数据集 SHA-256 的 JSON 清单。`bridge` 条目不会导出到 XYZ。

## 比较嵌套结构的局域力

`tdekit.local_forces.compare_local_forces` 按来源原子 ID 对齐比较两组力数组（eV/Å），兼容不同的原子总数和行顺序。调用前请先确认原子来源、构型和坐标轴一致：

```python
from tdekit.local_forces import compare_local_forces

check = compare_local_forces(
    inner.forces_ev_angstrom, outer.forces_ev_angstrom,
    reference_ids=inner_source_ids, comparison_ids=outer_source_ids,
    site_ids=target_ids, component_rmse_limit=0.15, vector_difference_limit=0.15,
)
print(check.component_rmse, check.accepted_site_ids)
```

返回结果包含“比较值减参考值”的差矢量、欧氏范数以及双方行号。总体 RMSE 汇总所有选中原子的三个笛卡尔分量；只有同时满足逐位点矢量差上限和总体 RMSE 上限的位点才会通过检查。

## 从文件暂存一个候选构型

在源码目录中把单帧 EXTXYZ（含周期晶胞）存为 `frozen_structure.xyz`，与 `output.log` 和 `exit_code` 放在一起。脚本只读取已有计算结果并输出到新目录；分配训练角色前，请核对 `manifest.json` 中的输入摘要并检查 `candidate.xyz`：

```bash
python examples/cp2k_dataset_export.py existing-single-point new-nep-dataset --source-group thermal-trajectory-005
```
