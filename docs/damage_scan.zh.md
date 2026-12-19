# 定位损伤概率跨过阈值的区间

哪些相邻能量点之间，损伤试验的比例跨过了 50%？本例使用一个方向的合成终点数据，特意保留一次缺测。

[下载 Python 脚本](examples/damage_scan.py){ .md-button download }

## 准备环境

运行 `python -m pip install tdekit "matplotlib>=3.6"`。示例直接构造计数，无需 OVITO 或分子动力学引擎。

```python
--8<-- "damage_scan.py:imports"
```

## 统计 500 fs 时的有效试验

至少出现一个空位即记为损伤。每个能量点安排 12 次试验，25 eV 处缺少一个终点。用 `None` 标记后，这次试验会从分母里扣除。

```python
--8<-- "damage_scan.py:compute"
```

## 画出各点的 Wilson 区间

```python
--8<-- "damage_scan.py:plot"
```

![损伤概率与 Wilson 区间，阴影标出 25 至 30 eV 的跨越区间](examples/damage_scan.png){ .plot }

## 解读结果

25 eV 时有 **5/11** 的有效试验发生损伤，30 eV 时为 **7/12**。阴影表示点估计跨过 0.5 的相邻采样区间。误差棒描述单个能量点的概率，阴影不能当作阈能置信区间或实际材料的阈能。

把概率阈值改成 0.6 再运行。真实扫描要从独立初态出发，在相同观测时间读取[晶格占位](occupancy.md)，报告缺失重复数和所有向上跨越的区间。
