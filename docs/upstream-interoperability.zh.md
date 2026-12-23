# 与上游工具互操作

## 辐照残余缺陷数据目录

`tdekit.debris_catalog.load_debris_catalog` 支持读取 [irradiapy](https://irradiapy.readthedocs.io/en/latest/debris_datasets.html) 定义的目录结构：`meta.json` 以及按反冲能量（keV）命名的子目录。读取器会保留反冲元素、靶材组分、晶格、势函数、电子相互作用、DOI 和贡献者信息，并把能量索引换算为 eV：

```python
from tdekit.debris_catalog import load_debris_catalog

catalog = load_debris_catalog("/path/to/debris/dataset")
for energy_ev, files in catalog.files_by_energy_ev.items():
    print(energy_ev, len(files))
```

这是一个只读索引，不会修改原始 XYZ 文件或坐标约定。注意：只包含残余缺陷原子的稀疏快照不能直接拿来做 Wigner–Seitz 占位分析，后者需要完整的晶格原子构型。

## GPUMD-Wizard 辐照轨迹

[初级辐照教程](https://github.com/Jonsnow-willow/GPUMD-Wizard/blob/d41bd8f922358b08e7d49f9175eb2f11c25404fa/tutorials/Molecular_Dynamics/run_radiation_damage/run_primary_radiaion.py)会把 `dump_exyz` 输出写到 `radiation/cascade/dump.xyz`。只需再准备一份带目标位点元素的单帧参考晶格文件，就能直接分析：

```bash
python examples/analyze_gpumd_trajectory.py \
  radiation/cascade/dump.xyz reference.xyz \
  --cluster-cutoff-angstrom 3.0 --describe-clusters > occupancy.jsonl
```

每行 JSONL 记录一帧的缺陷计数、位点详情、可选团簇几何及尺寸直方图（有 `Time` 属性时自动读取物理时间）。脚本兼容所有 GPUMD 扩展 XYZ 轨迹，依赖 TDEkit 可选的 OVITO 后端。

## 上游项目的参考范围

| 项目 | 许可 | 相关功能 |
| --- | --- | --- |
| [ezcascades](https://github.com/mb4512/ezcascades/blob/cee69feafea9504952de28caff9f708fe01cb95b/geted.py) | CC0-1.0 | 合金方向相关离位阈能统计。TDEkit 基于独立末态报告概率与采样跨越区间。 |
| [CSaransh](https://github.com/haptork/csaransh/blob/3480ae8fb2f386950e4717dc6ebc4f1ef9bd2311/csaransh_pp/src/cluster2features.cpp) | GPL-3.0 | 级联缺陷团簇几何描述符与直方图。TDEkit 计算参考位点回转半径与各向异性，并检测周期缠绕。 |
| [irradiapy](https://github.com/acgc99/irradiapy/blob/8eb5721604e8f1818a0f08fccc4da17e0c9d44ef/irradiapy/debris_dataset.py) | MIT | 按能量索引且带溯源信息的残余缺陷数据集。TDEkit 自行实现了该格式的读取器。 |
| [GPUMD-Wizard](https://github.com/Jonsnow-willow/GPUMD-Wizard/blob/d41bd8f922358b08e7d49f9175eb2f11c25404fa/README.md) | AGPL-3.0 | 基于 ASE 的 GPUMD 辐照流程。TDEkit 直接读取其扩展 XYZ 输出进行分析。 |

上述项目仅用于参考方法与文件格式，具体对接模块均由 TDEkit 自行实现。
