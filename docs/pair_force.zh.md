# 核对 Ge–Te 短程排斥力

从仓库自带的 NEP 文件读出可调 ZBL 项，在切换区内用能量数值导数核对解析径向力。

[下载 Python 脚本](examples/pair_force.py){ .md-button download }

## 准备环境

在 [TDEkit 源码](https://github.com/wangchr1617/TDEkit)根目录运行 `python -m pip install . "matplotlib>=3.6"`。保持在根目录下运行脚本，以便读取示例势文件。

```python
--8<-- "pair_force.py:imports"
```

## 计算切换区内的能量导数

从文件获取元素顺序。只在切换区内部检查导数，单独核对外截断处的力。径向力为正表示排斥。

```python
--8<-- "pair_force.py:compute"
```

## 定位切换区

```python
--8<-- "pair_force.py:plot"
```

![Ge–Te 的 ZBL 能量与径向力，阴影标出切换区](examples/pair_force.png){ .plot }

## 解读结果

该模型的元素顺序为 Te 在前、Ge 在后。阴影覆盖 **1.0 至 2.0 Å**。外截断处 ZBL 项归零，完整模型还包含 NEP 的学习项。

修改元素对选择条件，再比较同种元素。拟合前按 [NEP–ZBL 指南](nep-zbl.md)检查能量零点与力的符号。
