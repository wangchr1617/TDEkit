# Python 接口与命令行

下表列出的公开符号都直接由 `tdekit` 导出。建议按需显式导入，这样可选的筛选工具依赖只在使用时才会被加载。

## 方向与热态

| 符号 | 用途 |
| --- | --- |
| `generate_direction_table(hmax, **options)` | 生成互质整数晶向三元组及极角、方位角（度）；非立方晶胞需传入 `cell`。 |
| `generate_uniform_direction_table(n, **options)` | 生成带笛卡尔分量的斐波那契方向网格；设 `mode="full"` 可保留完整球面。 |
| `save_direction_table_to_csv(table, filename)` | 将方向表连同列名写入新 CSV 文件（避免覆盖已有文件）。 |
| `read_direction_table_from_csv(filename)` | 从 CSV 读回方向表，返回元组列表。 |
| `cartesian_direction(vector, cell, *, basis="crystal")` | 将直接晶向或笛卡尔矢量归一化为单位向量。 |
| `direction_orbits(atoms, requests, **options)` | 对位点与方向请求分组；设 `reduce_symmetry=True` 可用 `spglib` 做联合对称约化。 |
| `thermal_fingerprint(atoms)` | 对元素、质量、晶胞、周期性、分数坐标和显式速度生成摘要（等价周期镜像结果一致）。 |

## 执行与复核

| 符号 | 用途 |
| --- | --- |
| `TDESearch` | 用 `run_trial` 获取单次反冲轨迹与占位帧，或用 `find_tde` 执行有界搜索（见[反冲工作流](recoil-workflow.md)）。 |
| `inspect_job(config_path, *, standalone=False)` | 预检作业 JSON（输入摘要、计划试验数、采样时刻等），不启动模拟引擎。 |
| `mace_potential(root, manifest, *, elements, artifact_sha256)` | 根据相对清单路径和独立核实的导出文件摘要生成 `potential` 字段。 |
| `standalone_mace(root, manifest, **options)` | 按[联合教程](joint.md)生成 LAMMPS 势与命令字段（元素、导出摘要、可执行文件、GPU 数）。 |
| `assess_credibility(summary)` | 对已核实的 v1 摘要给出逐点统计支持与尚未解决的物理验证项。 |
| `export_feedback(work_dir, output, *, case_sha256, seed, selections)` | 从已完成的搜索轨迹中导出未标注构型，供后续人工复核。 |

## 可选筛选工具

| 符号 | 用途 |
| --- | --- |
| `ForceAnalyzer` | 用 `compute_max_deltas` 逐帧对比 NEP 力预测差异。 |
| `FarthestPointSample` | 用 `select` 从特征矩阵中挑出最具多样性的样本。 |
| `DescriptorAnalyzer` | 用 `add_xyz_file` 添加结构，再用 `perform_decomposition` 对描述符降维投影。 |

以上三个类需要安装 `pip install "tdekit[selection]"`（若使用 UMAP，请另装 `tdekit[umap]`）。

## 预检与恢复

```bash
tdekit --standalone --inspect --config job.json
tdekit --standalone --config job.json --work-dir runs/scan
```

第二条命令用于运行本地作业，输入不变时重复执行即可断点续跑；使用 MACE 势时还需通过 `--trust-model-sha256` 传入核实后的导出摘要。运行前请查阅[作业契约](tde-job.md)；Python 中的执行入口为 `tdekit.cli.run_job`。
