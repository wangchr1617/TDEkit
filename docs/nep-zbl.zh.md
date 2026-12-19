# 可调 NEP–ZBL 参数的拟合与比较

用 `python -m pip install ".[fit]"` 安装可选的 SciPy 依赖。程序可读取以 `nep3_zbl`、`nep4_zbl` 或 `nep5_zbl` 开头且含 `zbl 0 0` 的旧版可调 ZBL 模型。它根据旧版头信息核对标量数目，按模型内的元素顺序返回原子对参数。原子对求值函数返回经余弦开关调制的 ZBL 能量贡献（eV）和向外为正的径向力（eV/Å）。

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

准备列名为 `split,distance_angstrom,target_energy_ev,target_force_ev_per_angstrom` 的 CSV。用 `train` 和 `holdout` 标记训练与留出数据，两组距离不得重叠。目标值是希望 ZBL 提供的贡献。固定 NEP 主体时，从参考值中减去主体的能量和径向力，全程保持能量零点和力的符号一致。使用二聚体绝对总能量时，先明确参考能量再相减。

```bash
python examples/fit_nep_zbl.py nep.txt pair.csv fit-ge-te \
  --pair Ge Te --energy-scale 10 --force-scale 100
```

拟合固定两个截断距离和四个衰减率，用最小二乘法估计四个非负振幅。能量和力残差分别除以具有对应单位的尺度，取值应反映数据特征和所需相对权重。导出的候选模型保留原 NEP 主体及所有未拟合 ZBL 原子对的参数值。脚本记录输入输出的 SHA-256、拟合参数及训练集和留出集的能量与力均方根误差（RMSE）。拟合完成后才评估留出集。

回归测试覆盖解析力、开关边界、合成数据的参数恢复、加载时保留原有负振幅及模型导出。单独的 ZBL 贡献无法代表 NEP+ZBL 总预测。用于辐照计算前，请在目标引擎中用独立的总能量和力数据验证导出模型。参见 [GPUMD 可调 ZBL 参数定义](https://gpumd.org/nep/input_parameters/zbl.html)。

使用自带势文件[数值核对径向力](pair_force.md)。
