# 五个反冲与分析示例

在 [TDEkit 1.1.0 源码仓库](https://github.com/wangchr1617/TDEkit)中运行 `python -m pip install . "matplotlib>=3.6"`。保留仓库根目录为工作目录，用 Python 运行下载的脚本。A 类脚本在 CPU 上生成 PNG。C 类示例使用模拟输入检查外部引擎配置。所有脚本均不启动引擎。

| 示例 | 输入 | 检查内容 |
| --- | --- | --- |
| A · [初始速度](examples/launch.py) | 理想 Si64 | 复算目标动能 |
| A · [局域力](examples/local_error.py) | 合成标签 | 原子重排后定位较大的局部误差 |
| A · [损伤概率](damage_scan.md) | 合成试验 | 处理 25 eV 处的一次缺测 |
| A · [Ge–Te 排斥](pair_force.md) | 随库附带的 NEP 文件 | 核对 ZBL 项的力和开关半径 |
| C · [LAMMPS 预检](examples/inspect_si.py) | 模拟 SW 与 MACE 输入 | 比较 Python 与命令行计划，不执行计算 |

## A · 让静止的 Si 原子沿 [110] 方向反冲

[下载 launch.py](examples/launch.py){ .md-button download }

```python
--8<-- "launch.py:compute"
```

![理想硅沿 z 轴投影及初始速率与动能的关系](examples/launch.png){ .plot }

投影图中蓝色越深表示 z 越大，箭头给出反冲方向。理想晶体包含 64 个原子，部分位点在投影中重叠。选定原子初始静止，获得 1 eV 动能后，速度的 x 和 y 分量均约为 18.535 Å/ps。脚本先在 ASE 单位制中核对动能，再换算速度用于展示。若原子起初已在运动，叠加同样的速度增量会在动能变化中引入交叉项。

## A · 按来源 ID 匹配原子

[下载 local_error.py](examples/local_error.py){ .md-button download }

```python
--8<-- "local_error.py:compute"
```

![合成数据按原子 ID 对齐后的力矢量误差](examples/local_error.png){ .plot }

18 个分量的总体 RMSE 为 0.0503 eV/Å，原子 14 的矢量误差仍达 0.20 eV/Å，超过示例位点上限。比较真实数据前，须确认几何构型、坐标系与原子身份一致。

## C · 用两种 LAMMPS 势预检单次反冲

[下载 inspect_si.py](examples/inspect_si.py){ .md-button download }

脚本复用 `examples/si_recoil_job.py` 生成临时的 216 原子 Si 作业。先检查 SW 输入，再用 `standalone_mace` 将势和启动命令替换为 ML-IAP/Kokkos 配置。两种配置都使用占位字节，并以 Python 可执行文件代替 LAMMPS。请勿提交这些测试输入。

```python
--8<-- "inspect_si.py:compute"
```

每次预检均计划一个 1 eV 事件，时间步长为 0.125 fs，共八步，每四步输出一次。返回的时间是计划采样时刻。启动真实[引擎作业](tde-job.md)前须提供经过核实的可执行文件与势。使用 MACE 时还要按[联合教程](joint.md)独立核验导出制品摘要。
