# 与上游工具互操作

## 辐照残余缺陷数据目录

`tdekit.debris_catalog.load_debris_catalog` 读取 [irradiapy](https://irradiapy.readthedocs.io/en/latest/debris_datasets.html) 规定的目录结构。各数据集含 `meta.json` 和以反冲能量（keV）命名的子目录。元数据包括反冲元素、靶材组分、晶格、原子间势、电子相互作用、DOI 和贡献者。TDEkit 保留元数据，将能量索引换算为 eV。

```python
from tdekit.debris_catalog import load_debris_catalog

catalog = load_debris_catalog("/path/to/debris/dataset")
for energy_ev, files in catalog.files_by_energy_ev.items():
    print(energy_ev, len(files))
```

该只读索引保留源数据集的 XYZ 内容和坐标约定。稀疏的残余缺陷坐标无法直接充当 Wigner–Seitz 占位分析所需的完整原子构型。

## GPUMD-Wizard 辐照轨迹

[初级辐照教程](https://github.com/Jonsnow-willow/GPUMD-Wizard/blob/d41bd8f922358b08e7d49f9175eb2f11c25404fa/tutorials/Molecular_Dynamics/run_radiation_damage/run_primary_radiaion.py)使用 `dump_exyz`，将运行结果写入 `radiation/cascade`。外部运行结束后，提供其 `dump.xyz` 和单独的单帧参考文件，后者须给出目标晶格位点及元素。

```bash
python examples/analyze_gpumd_trajectory.py \
  radiation/cascade/dump.xyz reference.xyz \
  --cluster-cutoff-angstrom 3.0 --describe-clusters > occupancy.jsonl
```

每行对应一帧，包含缺陷计数、位点记录、可选的团簇几何和尺寸直方图。若有 `Time` 属性，从中读取物理时间。同一命令也接收其他流程生成的 GPUMD 扩展 XYZ 轨迹。分析依赖 TDEkit 可选的 OVITO 后端。

## 上游项目的参考范围

| 项目 | 许可 | 相关功能 |
| --- | --- | --- |
| [ezcascades](https://github.com/mb4512/ezcascades/blob/cee69feafea9504952de28caff9f708fe01cb95b/geted.py) | CC0-1.0 | 合金的方向相关离位阈能统计。TDEkit 根据独立末态报告概率和采样点跨越阈值的区间。 |
| [CSaransh](https://github.com/haptork/csaransh/blob/3480ae8fb2f386950e4717dc6ebc4f1ef9bd2311/csaransh_pp/src/cluster2features.cpp) | GPL-3.0 | 级联缺陷团簇的几何描述符与直方图。TDEkit 计算参考位点的回转半径与各向异性，并检测周期缠绕。 |
| [irradiapy](https://github.com/acgc99/irradiapy/blob/8eb5721604e8f1818a0f08fccc4da17e0c9d44ef/irradiapy/debris_dataset.py) | MIT | 按能量索引、附来源信息的残余缺陷数据集。TDEkit 为该目录结构自行实现读取器。 |
| [GPUMD-Wizard](https://github.com/Jonsnow-willow/GPUMD-Wizard/blob/d41bd8f922358b08e7d49f9175eb2f11c25404fa/README.md) | AGPL-3.0 | 基于 ASE 的 GPUMD 辐照流程。TDEkit 可直接分析现有的 GPUMD 扩展 XYZ 输出。 |

上述项目提供方法和文件格式参考，具体对接由 TDEkit 自身模块实现。
