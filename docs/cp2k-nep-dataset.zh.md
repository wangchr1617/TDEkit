# CP2K 标签与 NEP 数据集

标签读取器每次接收一份完整的 Quickstep `ENERGY_FORCE` 输出，要求含 带索引 `FORCES|` 表（Hartree/bohr）、以 GPa 表示的应力张量，以及打印出的晶胞和笛卡尔坐标。调用者提供进程退出码和冻结的 ASE 结构。读取器核验程序是否正常结束、SCF 是否收敛、晶胞与原子顺序是否一致，并在允许等价周期镜像的条件下核对坐标。总能量换算为 eV，力换算为 eV/Å，CP2K 以压缩为正的应力按 `virial = stress_GPa * volume_A3 / 160.2176634` 转换为维里张量（eV）。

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

跨文件的相关帧要用相同的来源组 ID。与文件名相比，轨迹、模拟种子或共同的母体结构通常更适合作为分组依据。请在外部预先指定 `train`、`development` 和 `test` 角色。若测试集与训练集或开发集共享来源组或几何构型，或任一分区内有重复构型，导出程序会拒绝处理。对于已有清单，`audit_partitions` 也可接收预计算的 `PartitionEntry` 记录。重叠检查依据提供的组 ID，在给定舍入精度下识别同一晶胞内仅原子排序或周期折回方式不同的构型。母体信息不全时，这项检查无法证明轨迹独立。

训练样本归属尚待确认时，先用 `candidate` 暂存数据。程序写出包含总能量、力和维里张量的 `candidate.xyz`，以及记录帧序、来源组、构型指纹和数据集 SHA-256 的 JSON 清单。`bridge` 条目不导出到 XYZ。

## 比较嵌套结构的局域力

传给 `tdekit.local_forces.compare_local_forces` 的两组力均以 eV/Å 表示，另附每行对应的来源原子 ID 和待核对的位点 ID。事先检查原子来源、几何和坐标轴。两组的原子数与排列顺序可以不同。

```python
from tdekit.local_forces import compare_local_forces

check = compare_local_forces(
    inner.forces_ev_angstrom, outer.forces_ev_angstrom,
    reference_ids=inner_source_ids, comparison_ids=outer_source_ids,
    site_ids=target_ids, component_rmse_limit=0.15, vector_difference_limit=0.15,
)
print(check.component_rmse, check.accepted_site_ids)
```

结果中记录比较值减参考值的矢量、欧氏范数和双方行号。总体 RMSE 取所有选中原子的三个分量计算。通过的位点需要同时满足逐位点矢量差和总体 RMSE 限值。两者均应按具体数值协议设定。

## 从文件暂存一个候选构型

在源码目录中使用上文三个文件。`frozen_structure.xyz` 应含单帧 EXTXYZ 结构及周期晶胞。命令仅读取已有计算结果，写入新目录。分配训练角色前，核对 `manifest.json` 中两份输入的摘要，并检查 `candidate.xyz`。

```bash
python examples/cp2k_dataset_export.py existing-single-point new-nep-dataset --source-group thermal-trajectory-005
```
