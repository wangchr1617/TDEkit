# 逐帧分析晶格占位

在源码根目录用 `pip install ".[analysis]"` 安装可选的 OVITO 后端。

```python
from tdekit.occupancy import analyze_occupancy

for frame in analyze_occupancy("dump.xyz", reference="reference.xyz",
                               map_to_reference=True):
    print(frame.time_fs, frame.vacancy_count, frame.excess_atom_count,
          frame.antisite_count)
```

参考文件应只含一个构型，标明各晶格位点应有的元素。对全周期晶胞，可在分配位点前通过仿射映射消除均匀晶胞形变。不同输入应采用一致的元素名，未命名的类型则使用一致的数字类型 ID。迭代器逐帧处理，为缺陷位点记录参考索引和输入中已有的标识符，缺失的标识符留空。GPUMD 的 `Time` 采用 fs。LAMMPS `metal` 轨迹的 `ITEM: TIME` 以 ps 记录，读取时换成 fs。`real` 直接记录 fs，声明未知单位制时拒绝读取。gzip 按魔数识别，后缀不匹配时使用临时副本。单位头缺失时请显式指定 `time_unit`。数字类型轨迹与元素名参考配合时须按类型顺序传入完整的 `type_map=["Ge", "Te"]`。直接分析原始 dump 需要参考与轨迹处在同一笛卡尔基底。[单作业接口](tde-job.md)会先恢复 ASE 输入基底、元素、物理时钟和原子 ID。

输出分别统计空位、过占位点、多余原子，以及仅有一个原子但元素不符的反位。所有占位观察都相对于所选参考构型。仅凭空位和多余原子数，无法判定具体哪些原子与位点构成物理上的弗伦克尔对。原有末态分析保留原输出格式。

参见 [OVITO Wigner–Seitz 分析文档](https://ovito.org/docs/current/reference/pipelines/modifiers/wigner_seitz_analysis.html)。

## 缺陷位点团簇

将 `cluster_cutoff_angstrom` 设为正值，OVITO 会分别对空位、过占位点和反位做距离聚类。距离与周期边界以参考晶胞为准。团簇大小按参考位点数计算，包含单点团簇。成员索引对应同帧的 `site_index` 字段。

```python
for frame in analyze_occupancy("dump.xyz", reference="reference.xyz",
                               cluster_cutoff_angstrom=3.0):
    print(frame.cluster_size_histogram())
```

直方图按缺陷类型和团簇大小给出团簇数量。已处理帧的直方图为空表示没有团簇。聚类描述参考位点的连通性，无法据此判断间隙原子构型，也不跨帧追踪团簇。参见 [OVITO 团簇分析文档](https://www.ovito.org/docs/current/reference/pipelines/modifiers/cluster_analysis.html)。

## 在固定观测时刻比较多次运行

调用 `summarize_trials`，每次独立重复提供一个末态。各算例需使用相同的模拟方案、参考定义和聚类截断距离，并统一方向标签及能量取值。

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

缺失末态用 `None` 表示，计算均值和样本标准差时排除。有效的零计数参与统计。同一能量和方向组内重复 ID 冲突或末态时间不兼容会被拒绝。合并直方图按类型和大小统计 `n_clustered` 次已执行聚类的重复试验中的团簇。启用了聚类但未找到团簇的试验也计入这个分母。样本标准差至少需要两次有效重复。

## 损伤概率与采样阈值区间

`scan_damage_probability` 沿用独立重复和观测时间检查。损伤判据由调用者明确给出，是接收单个末态并返回布尔值的函数。

```python
from tdekit.occupancy_summary import scan_damage_probability

scans = scan_damage_probability(
    trials,
    observation_time_fs=0.2,
    damaged=lambda frame: frame.vacancy_count > 0 and frame.excess_atom_count > 0,
    threshold_probability=0.5,
)
```

本例以空位和多余原子同时出现为判据。每个能量点报告满足判据的次数、有效重复次数、缺失的重复 ID，以及观测比例的逐点 95% Wilson 区间。每当相邻采样点的概率向上跨过指定阈值，就报告这两个能量围成的区间。计划采样而无有效结果的能量也须显式列出，避免跨过缺测点构造区间。按能量升序比较相继取得的有效实测概率时，即使中间有缺测点也会标记回落。该标记不代表下降具有统计显著性。区间反映采样点估计值的跨越位置，不能解释为物理离位阈能的置信区间。

### 团簇几何

设置截断距离后，`describe_clusters=True` 可按各位点等权计算回转半径、主轴和相对形状各向异性。算法沿周期近邻连接展开每个团簇。若沿闭合路径累积的晶胞平移非零，说明团簇发生周期缠绕。`periodic_axes` 记录涉及的晶胞方向，该团簇的几何描述符留空。有限团簇可以跨越盒子边界而不发生缠绕。若最大的两个回转张量本征值简并，则不指定主轴。单点半径为零，各向异性无定义。

这些描述符刻画团簇内参考位点的空间分布，不能直接用来认定位错或间隙原子构型。

用合成终点数据[绘制损伤概率与 Wilson 区间](damage_scan.md)。
