# TDEkit

TDEkit 是面向原子反冲模拟、辐照损伤分析与离位阈能（TDE）研究的多引擎 Python 工具库。从 ASE 结构中选定初级碰撞原子（PKA）后，你可以调用 LAMMPS 或 GPUMD 运行反冲模拟，并用 OVITO 跟踪缺陷；CP2K 也支持单次反冲检查和参考数据标注。

[硅反冲教程](tutorial.md)  [教程总览](gallery.md)  [MACE 微调与反冲](joint.md)  [Python 接口](api.md)
{ .paths }

## 从重复试验估计损伤概率

[![从重复试验估计损伤概率](examples/damage_scan.png){ .plot }](damage_scan.md)

在这组合成试验中，损伤概率在 25 至 30 eV 之间跨过 50%，误差棒给出各能量点的 Wilson 区间。[复现扫描图](damage_scan.md)
{ .caption }

## 安装

核心包需要 Python 3.9 或更高版本，仅依赖 ASE 和 NumPy（模拟引擎与势文件由用户自备）。本手册介绍的独立 MACE 和可信度筛查接口自 1.1.0 起提供。

```bash
python -m pip install tdekit
python -c "import tdekit; print(tdekit.__version__)"
```

按需要安装可选依赖（`analysis` 扩展应安装在运行 OVITO 的环境中）：

| 任务 | 安装命令 |
| --- | --- |
| 用 SciPy 拟合 ZBL 振幅 | `pip install "tdekit[fit]"` |
| 用 OVITO 和 spglib 做晶格占位与对称性分析 | `pip install "tdekit[analysis]"` |
| 用 NEP 描述符和力筛选构型 | `pip install "tdekit[selection]"` |
| 添加 UMAP 降维支持 | `pip install "tdekit[umap]"` |

若从源码安装，在仓库根目录运行 `python -m pip install .`（跑回归测试则用 `python -m pip install -e ".[fit,analysis]"`）。[examples/](https://github.com/wangchr1617/TDEkit/tree/main/examples) 下的辅助脚本默认在仓库根目录运行。

## 从对照算例开始

[单作业指南](tde-job.md)提供了双引擎 Si 对照算例、独立或配对取样、晶向约化及断点恢复方法。

1. 先用[单次反冲接口](single-recoil.md)跑通零能量对照和已知冲量，确认引擎在零时刻能准确复现初态。
2. 选定[反冲方案](recoil-workflow.md)后，在统一观测时刻统计多次独立重复试验的[晶格占位](occupancy.md)（单条发生损伤的轨迹无法确定概率阈值）。
3. 将短时软件测试扩展为正式材料研究前，先查看[验证记录](validation.md)。

## 使用已有数据

- [核验 CP2K 标签并导出 NEP 数据](cp2k-nep-dataset.md)，或[拟合与对比短程 ZBL 排斥项](nep-zbl.md)。
- [读取上游缺陷目录与轨迹](upstream-interoperability.md)，查看[开发范围](development.md)。

独立 MACE 作业、可信度筛查和按来源原子 ID 比较局域力的新功能见 [1.1.0 变更说明](preview.md)。
