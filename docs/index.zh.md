# TDEkit

TDEkit 是面向原子反冲模拟、辐照损伤分析与离位阈能（TDE）研究的多引擎 Python 科研工具库。从 ASE 结构中选取初级碰撞原子（PKA），用 LAMMPS 或 GPUMD 模拟反冲，再通过 OVITO 跟踪缺陷。CP2K 可用于单次反冲和参考标注。

[硅反冲教程](tutorial.md)  [示例索引](gallery.md)  [MACE 微调与反冲](joint.md)  [Python 接口](api.md)
{ .paths }

## 从重复试验估计损伤概率

[![从重复试验估计损伤概率](examples/damage_scan.png){ .plot }](damage_scan.md)

合成试验的损伤概率在 25 至 30 eV 之间跨过 50%。误差棒表示各点的 Wilson 区间。 [复现扫描图](damage_scan.md)
{ .caption }

## 安装

需要 Python 3.9 或更高版本。核心包依赖 ASE 和 NumPy，模拟引擎和势文件由用户提供。

```bash
python -m pip install tdekit==1.1.0
python -c "import tdekit; print(tdekit.__version__)"
```

按任务选择可选依赖。分析依赖应装在运行 OVITO 的环境里。

| 任务 | PyPI 安装命令 |
| --- | --- |
| 用 SciPy 拟合 ZBL 振幅 | `pip install "tdekit[fit]"` |
| 用 OVITO 分析晶格占位 | `pip install "tdekit[analysis]"` |
| 用 NEP 描述符和力筛选构型 | `pip install "tdekit[selection]"` |
| 添加 UMAP 降维功能 | `pip install "tdekit[umap]"` |

在源码根目录运行 `python -m pip install .`。若要做回归测试，运行 `python -m pip install -e ".[fit,analysis]"`。[示例脚本](https://github.com/wangchr1617/TDEkit/tree/main/examples)中的相对路径以仓库根目录为准。

## 从对照算例开始

[单作业接口](tde-job.md)提供双引擎 Si 算例、独立或配对取样、晶向约化及断点恢复方法。

1. 通过[单次反冲接口](single-recoil.md)检查零能量对照和已知冲量，核实引擎零时刻输出能复现所准备的初态。
2. 选定[反冲方案](recoil-workflow.md)，在同一观测时刻比较独立重复试验的[晶格占位](occupancy.md)。单条出现损伤的轨迹无法确定概率阈值。
3. 从短时间的软件检查转向具体材料研究前，先阅读[验证记录](validation.md)。

## 使用已有数据

- [核验 CP2K 标签并导出 NEP 数据](cp2k-nep-dataset.md)，或[拟合和比较短程 ZBL 贡献](nep-zbl.md)。
- [读取上游数据集与轨迹](upstream-interoperability.md)，了解[开发范围](development.md)。

[1.1.0 变更说明](preview.md)介绍独立 MACE 作业和按来源原子 ID 比较局域力的方法。
