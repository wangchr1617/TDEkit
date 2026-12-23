# 1.1.0 变更说明

通过 `python -m pip install tdekit` 安装后，运行 `python -c "import tdekit; print(tdekit.__version__)"` 即可确认版本号。（下面第一个示例调用了源码仓库自带的辅助脚本。）

- `standalone_mace` 可为兼容的 MACE 导出势生成 LAMMPS 命令字段；`tdekit --standalone --inspect --config job.json` 只做输入预检，不加载权重或启动引擎，实际运行时仍需单独核对导出文件摘要。
- 新作业摘要内置了 `credibility` 字段，提醒用户仅凭统计筛查无法确立离位阈能；对于旧版摘要，可直接调用 `assess_credibility` 解读，无需改写原文件。
- 新增 `export_feedback` 用于导出待人工复核的未标注构型，新增 `compare_local_forces` 用于按来源原子 ID 比较局域力。

兼容性与验收细节见[作业契约](tde-job.md)和[迁移指南](recoil-workflow.md)。

## 恢复引擎作业

配合 `examples/si_recoil_job.py` 使用时，`tdekit.cli` 支持单次反冲、单方向和多方向扫描。在已安装 `analysis` 扩展的源码根目录中，将 `GPUMD` 和 `SI_NEP` 分别指向你的 GPUMD 可执行文件与单元素 Si NEP4 势文件：

```bash
python examples/si_recoil_job.py runs/si --engine gpumd \
  --potential "$SI_NEP" --command "$GPUMD"
python -m tdekit.cli --config runs/si/job.json --work-dir runs/results
```

中断后只需保持输入和工作目录不变，重复执行第二条命令即可续跑。改用 LAMMPS 时请新建目录，传入 `--engine lammps`、`Si.sw` 和 LAMMPS 可执行文件（`--command` 必须放在最后）。受管作业会对 ML-IAP 制品和启动参数做运行时校验，独立后端则由调用者事先审核原生协议。

这个 1 fs Si 示例只用来验证时钟与断点恢复。如果要估计真实的损伤概率，请使用已完成热平衡的初态、分开搜索池与验证池，并说明观测时刻的依据（跨能量复用配对初态不会增加独立重复次数）。晶向始终以实际输入晶胞为基准，零能量对照应选择 `impulse` 模式。

## 按原子 ID 比较局域力

`tdekit.local_forces` 模块可以对比行数和原子顺序不同的两组力数组（单位 eV/Å）。比较真实 [CP2K 标签](cp2k-nep-dataset.md)前，请先确认原子来源、坐标和坐标轴一致。下面阈值仅作演示：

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

合并六个选定分量算得 RMSE 为 **0.0826 eV/Å**。只有原子 10 通过逐位点检查，原子 20 的差值矢量为 `(0.20, 0, 0)` eV/Å；若把总体限值收紧到 `0.08`，就没有位点可以通过。
