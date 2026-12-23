# CP2K 标签与 NEP 数据集

标签读取器每次接收一份完整的 Quickstep `ENERGY_FORCE` 输出，要求含 W4 使用的带索引 `FORCES|` 表（Hartree/bohr）、以 GPa 表示的应力张量，以及打印出的晶胞和笛卡尔坐标。调用者提供进程退出码和冻结的 ASE 结构。读取器核验程序是否正常结束、SCF 是否收敛、晶胞与原子顺序是否一致，并在允许等价周期镜像的条件下核对坐标。总能量换算为 eV，力换算为 eV/Å，CP2K 以压缩为正的应力按 `virial = stress_GPa * volume_A3 / 160.2176634` 转换为维里张量（eV）。解析与几何检查改编自 W4 的 `verify_label.py` 和 `audit_production.py`。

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

## 复现 W4 审计

安装 TDEkit 后，在源码仓库根目录执行以下命令。

```bash
python examples/cp2k_dataset_export.py \
  /path/to/w4/workdir/nep_train/public_cp2k_v1_20261104/cp2k_relabel_168_20261110 \
  /path/to/extracted/public/Database \
  /path/to/fresh/output
```

脚本只读取归档输出，重新检查冻结的 ASI 候选清单、CP2K 输入输出哈希、原始结构、六个公开来源帧及其参考标签、原有数值衔接判据，并对所有导出标签做写出后回读核验。它也审计历史 Iter7 和公开数据划分。结果写入 `w4_audit.json`。公开的衔接帧用作开发参考，不复制进候选数据集。

按来源原子 ID 比较局域力的方法见[1.1.0 变更说明](preview.md)。
