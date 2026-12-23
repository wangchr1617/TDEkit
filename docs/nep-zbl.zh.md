# 可调 NEP–ZBL 参数的拟合与比较

通过 `pip install "tdekit[fit]"`（或在源码根目录运行 `python -m pip install ".[fit]"`）安装可选的 SciPy 依赖。`read_flexible_zbl` 支持读取以 `nep3_zbl`、`nep4_zbl` 或 `nep5_zbl` 开头且含 `zbl 0 0` 的旧版可调 ZBL 文件，自动核对标量数目并按模型元素顺序返回原子对参数。求值函数返回经余弦开关调制的 ZBL 能量贡献（eV）和向外为正的径向力（eV/Å）：

```python
from tdekit.zbl import read_flexible_zbl

first = read_flexible_zbl("nep_a.txt")
second = read_flexible_zbl("nep_b.txt")
a = next(key for key in first if sorted(key) == ["Ge", "Te"])
b = next(key for key in second if sorted(key) == ["Ge", "Te"])
distances = [0.5, 0.8, 1.0, 1.5, 2.0]
energy_a, force_a = first[a].evaluate(a, distances)
energy_b, force_b = second[b].evaluate(b, distances)
```

准备列名为 `split,distance_angstrom,target_energy_ev,target_force_ev_per_angstrom` 的 CSV，用互不重叠的距离划分 `train` 和 `holdout`。目标值应该是**单独的 ZBL 贡献**：固定 NEP 主体时，从参考值中减去主体自身的能量和径向力，并全程保持能量零点和力的符号一致（若使用二聚体绝对总能量，先减去明确的基准能）：

```bash
python examples/fit_nep_zbl.py nep.txt pair.csv fit-ge-te \
  --pair Ge Te --energy-scale 10 --force-scale 100
```

拟合会固定两个截断距离和四个衰减率，用最小二乘法求解四个非负振幅，能量与力残差分别除以对应单位的 `--energy-scale` 和 `--force-scale`。导出的候选文件完整保留原 NEP 主体和所有未拟合的原子对参数，并记录输入输出 SHA-256、拟合参数以及训练集/留出集 RMSE（留出集在拟合完成后才评估）。

回归测试覆盖了解析力、开关边界、合成数据参数恢复、加载时保留原有负振幅以及无损导出。单独的 ZBL 贡献不等同于完整的 NEP+ZBL 预测，用于辐照模拟前请在目标引擎中用独立的总能量和力数据验证导出模型。参数定义见 [GPUMD 可调 ZBL 文档](https://gpumd.org/nep/input_parameters/zbl.html)，也可以直接用自带势文件[数值核对径向力](pair_force.md)。
