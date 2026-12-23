# Python 接口与命令行

下列名称均由 `tdekit` 导出。显式导入所需名称，按需加载可选筛选工具。

## 方向与热态

| 名称 | 用途 |
| --- | --- |
| `generate_direction_table(hmax, **options)` | 互质整数三元组及极角、方位角（度）。非立方基底需传入 `cell`。 |
| `generate_uniform_direction_table(n, **options)` | 含笛卡尔分量的斐波那契方向网格。`mode="full"` 保留完整网格。 |
| `save_direction_table_to_csv(table, filename)` | 写出带列名的表格。使用新文件名避免覆盖。 |
| `read_direction_table_from_csv(filename)` | 将表格读回为元组列表。 |
| `cartesian_direction(vector, cell, *, basis="crystal")` | 将直接晶向或笛卡尔矢量归一化。 |
| `direction_orbits(atoms, requests, **options)` | 对位点和方向请求分组。设 `reduce_symmetry=True` 后用 spglib 联合约化。 |
| `thermal_fingerprint(atoms)` | 计算元素、质量、晶胞、周期性、分数坐标和显式速度的摘要。等价周期镜像具有相同标识。 |

## 执行与复核

| 名称 | 用途 |
| --- | --- |
| `TDESearch` | 用 `run_trial` 获取单条轨迹与占位帧。`find_tde` 见[有界搜索](recoil-workflow.md)。 |
| `inspect_job(config_path, *, standalone=False)` | 返回输入摘要、计划试验数、采样时刻等预检信息，不启动引擎。 |
| `mace_potential(root, manifest, *, elements, artifact_sha256)` | 用相对路径清单和独立核实的导出物摘要生成势配置。 |
| `standalone_mace(root, manifest, **options)` | 按[联合教程](joint.md)指定元素、导出物摘要、可执行文件和 GPU 数量，生成 LAMMPS 字段。 |
| `assess_credibility(summary)` | 对已核实的 v1 摘要报告逐点统计支持与尚未核验的物理条件。 |
| `export_feedback(work_dir, output, *, case_sha256, seed, selections)` | 从一条完成的搜索轨迹中选出无标签构型，交由独立审核。 |

## 可选筛选工具

| 名称 | 用途 |
| --- | --- |
| `ForceAnalyzer` | 用 `compute_max_deltas` 逐帧比较 NEP 力预测。 |
| `FarthestPointSample` | 用 `select` 在特征矩阵中选取多样化样本。 |
| `DescriptorAnalyzer` | 用 `add_xyz_file` 加入结构，再用 `perform_decomposition` 投影描述符。 |

以上三个类请安装 `tdekit[selection]`。选择 UMAP 时另装 `tdekit[umap]`。

## 预检与恢复

```bash
tdekit --standalone --inspect --config job.json
tdekit --standalone --config job.json --work-dir runs/scan
```

第二条命令执行可信本地作业并可从相同目录恢复。MACE 还要用 `--trust-model-sha256` 提供已核验的导出物摘要。执行前核对[作业契约](tde-job.md)。Python 执行入口为 `tdekit.cli.run_job`。
