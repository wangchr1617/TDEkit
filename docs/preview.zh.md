# 1.1.0 变更说明

在 1.1.0 源码根目录执行 `python -m pip install .`，再用 `python -c "import tdekit; print(tdekit.__version__)"` 核对安装版本。下方第一个示例还需使用源码中的脚本。

- `standalone_mace` 为兼容的 MACE 导出物准备 LAMMPS 命令。`tdekit --standalone --inspect --config job.json` 仅预检输入，不加载权重或启动引擎。执行前仍需独立核实制品摘要。
- 新作业摘要包含 `credibility`。仅凭统计筛查不能确定离位阈能。可用 `assess_credibility` 解读已有摘要，原文件保持不变。
- `export_feedback` 可选出待复核的无标签构型。`compare_local_forces` 按原子 ID 对比局域力。

兼容性与验收细节见[作业契约](tde-job.md)和[迁移指南](recoil-workflow.md)。

## 恢复引擎作业

包含 `examples/si_recoil_job.py` 与 `tdekit.cli` 的反冲工作流支持单次反冲、单方向和多方向扫描。安装分析依赖，准备审核过的 GPUMD 可执行文件和单元素 Si NEP4 势文件。在源码根目录将 `GPUMD` 和 `SI_NEP` 设为相应绝对路径。

```bash
python examples/si_recoil_job.py runs/si --engine gpumd \
  --potential "$SI_NEP" --command "$GPUMD"
python -m tdekit.cli --config runs/si/job.json --work-dir runs/results
```

恢复时保持输入和工作目录不变，只重复第二条命令。改用 LAMMPS 时，另建目录，指定 `--engine lammps`、Si.sw 和 LAMMPS 可执行文件。将 `--command` 放在最后。受管作业会核查 ML-IAP 导出物和启动选项，独立后端则由调用者事先审核原生协议。

1 fs 的 Si 示例用于检查时间和恢复行为。估计损伤概率时，需使用已平衡的初态，分开搜索与验证样本，并说明观测时刻的依据。跨能量复用配对初态不会增加独立重复数。晶向以实际输入晶胞为准，零能量对照应使用冲量模式。

## 按原子 ID 比较局域力

独立开发的 `tdekit.local_forces` 模块可以比较行序和原子数不同的两个力数组，单位为 eV/Å。比较 [CP2K 标签](cp2k-nep-dataset.md)前，需核实原子来源、坐标和坐标轴。以下阈值仅用于演示。

```python
from tdekit.local_forces import compare_local_forces

result = compare_local_forces(
    [[0, 0, 0], [1, 0, 0]],
    [[1.2, 0, 0], [0, 0, 0], [0.03, 0, 0]],
    reference_ids=[10, 20], comparison_ids=[20, 30, 10],
    site_ids=[10, 20], component_rmse_limit=0.10, vector_difference_limit=0.15,
)
print(round(result.component_rmse, 4), result.accepted_site_ids)
```

六个选定分量合并计算得到 RMSE 为 **0.0826 eV/Å**。仅原子 10 通过逐位点检查。原子 20 的比较值减去参考值得到 (0.20, 0, 0) eV/Å。若将总体上限降至 0.08，就没有位点可以通过。
