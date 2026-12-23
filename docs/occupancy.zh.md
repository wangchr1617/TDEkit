# 逐帧分析晶格占位

通过 `pip install "tdekit[analysis]"`（或在源码根目录运行 `pip install ".[analysis]"`）安装可选的 OVITO 后端：

```python
from tdekit.occupancy import analyze_occupancy

for frame in analyze_occupancy("dump.xyz", reference="reference.xyz",
                               map_to_reference=True):
    print(frame.time_fs, frame.vacancy_count, frame.excess_atom_count,
          frame.antisite_count)
```

请提供只含一个构型的 `reference.xyz` 来定义理想晶格位点和元素。对于全周期晶胞，设置 `map_to_reference=True` 可在分配位点前消除均匀仿射形变。轨迹与参考的元素名（或数字类型 ID）必须一致；用数字类型 LAMMPS 轨迹配元素名参考时，请按类型顺序传入 `type_map=["Ge", "Te"]`。

读取器会自动统一时间单位（GPUMD `Time` 与 LAMMPS `real` 为 `fs`，LAMMPS `metal` 会把 `ps` 转成 `fs`；缺少单位头时可显式传 `time_unit`）。gzip 压缩流按文件魔数自动识别，即使扩展名不符也能正常读取。直接分析原始 dump 时，轨迹和参考须处在同一个笛卡尔基底下（使用[单作业 CLI](tde-job.md) 会自动恢复 ASE 基底、元素、物理时钟和原子 ID）。

输出结果分别统计相对参考晶格的空位、过占位点、多余原子和单占位反位。注意：单凭空位和多余原子总数，无法确认具体哪些原子与位点构成了物理上的弗伦克尔对。详见 [OVITO Wigner–Seitz 分析文档](https://ovito.org/docs/current/reference/pipelines/modifiers/wigner_seitz_analysis.html)。

## 缺陷位点团簇

把 `cluster_cutoff_angstrom` 设为正数后，OVITO 会以参考晶胞和周期边界为准，分别对空位、过占位点和反位做距离聚类。团簇大小按参考位点数计（含单点团簇），成员索引对应同帧中的 `site_index`：

```python
for frame in analyze_occupancy("dump.xyz", reference="reference.xyz",
                               cluster_cutoff_angstrom=3.0):
    print(frame.cluster_size_histogram())
```

直方图为空表示该帧没有团簇。聚类只刻画参考位点的连通性，不识别间隙原子构型，也不跨帧追踪团簇。详见 [OVITO 团簇分析文档](https://www.ovito.org/docs/current/reference/pipelines/modifiers/cluster_analysis.html)。

## 在固定观测时刻比较多次运行

每次独立重复试验向 `summarize_trials` 传入一个末态，并保持方案、参考、聚类截断距离、方向标签和能量定义一致：

```python
from tdekit.occupancy_summary import OccupancyTrial, summarize_trials

frames = analyze_occupancy("dump.xyz", reference="reference.xyz",
                           cluster_cutoff_angstrom=3.0)
endpoint = next(frame for frame in frames if frame.time_fs == 0.2)
summary, = summarize_trials(
    [OccupancyTrial(1.0, "+x", "seed-01", endpoint),
     OccupancyTrial(1.0, "+x", "seed-02", None)],
    observation_time_fs=0.2,
)
print(summary.n_valid, summary.missing_repeats, summary.vacancies.mean)
```

缺失末态用 `None` 表示，会被排除在均值和样本标准差之外（标准差至少需要两次有效重复），有效的零计数则正常参与统计。同一能量/方向组内的重复 ID 冲突或观测时间不匹配会被拒收。合并直方图汇总全部 `n_clustered` 次已执行聚类的试验（含零团簇样本）。

## 损伤概率与采样阈值区间

`scan_damage_probability` 沿用相同的重复与时间校验，损伤判据由你传入的布尔函数定义：

```python
from tdekit.occupancy_summary import scan_damage_probability

scans = scan_damage_probability(
    trials,
    observation_time_fs=0.2,
    damaged=lambda frame: frame.vacancy_count > 0 and frame.excess_atom_count > 0,
    threshold_probability=0.5,
)
```

每个能量点都会返回命中/有效次数、缺失重复 ID 以及逐点 95% Wilson 区间；凡是相邻采样点概率向上跨过 `threshold_probability` 的区间都会被列出（请显式保留无有效结果的计划能量点，以免程序跳过缺测点强行连线）。`observed_decrease` 只标记按能量升序相邻有效估计值之间的回落（允许跨缺测点），不代表统计显著。区间反映的是点估计值的采样跨越位置，不能当作物理离位阈能的置信区间。

### 团簇几何

设置截断距离后，开启 `describe_clusters=True` 会沿周期近邻连接展开每个团簇，并按各位点等权计算回转半径、主轴和相对形状各向异性。如果闭合路径发生了非零周期缠绕，`periodic_axes` 会记下涉及的方向并将几何描述符留空（有限团簇仅仅跨过盒子边界但不缠绕时仍会正常计算）。前两个本征值简并时不给出主轴；单点团簇半径为零、各向异性无定义。

这些描述符只刻画参考位点的空间分布，无法直接用来判定位错或间隙原子构型。想用合成终点先体验概率曲线绘制，可看[定位损伤概率跨过阈值的区间](damage_scan.md)。
