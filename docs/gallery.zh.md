# 反冲模拟与分析教程

可以从理想硅晶胞开始，也可以直接挑一篇解决晶向采样、反冲动能、短程排斥或作业预检的问题。每篇教程都自带输入，装好依赖后就能在 CPU 上离线运行；页面同时提供 `.ipynb` 和 `.py` 下载，运行脚本会自动保存高清 PNG 图片。

```sh
python -m pip install tdekit matplotlib scipy spglib jupyter
```

只有晶向采样教程需要 `spglib` 和 `scipy`；如果只运行 `.py` 脚本，可以不装 `jupyter`。下面标注的是依赖装好后在普通笔记本 CPU 上的大致运行时间。

## 设计反冲初态

### [在硅超胞中选择 PKA 和晶向](directions.md)

`CPU` `spglib` · 5–15 秒

固定理想金刚石型硅里的一个初级碰撞原子（PKA），对比三种晶向取样各自保留了哪些方向。

- [构造周期超胞](directions.md#site)
- [比较方向数](directions.md#grid)
- [读懂角度分布](directions.md#angles)

### [核对沿 [110] 施加冲量后的动能](launch.md)

`CPU` `无需权重` · 5–15 秒

在理想 Si64 超胞里施加同一个冲量，看看原子静止和已有初速度时，动能增量有什么差别。

- [从静止出发](launch.md#rest)
- [查看速度投影](launch.md#projection)
- [算上初速度的贡献](launch.md#thermal)

## 检查势函数与局域力

### [核对 Ge–Te 切换区内的短程排斥力](pair_force.md)

`CPU` `无需权重` · 5–15 秒

对可调 ZBL 项的能量做中心差分，与解析径向力交叉核对。

- [设置元素对参数](pair_force.md#pair)
- [比较径向力](pair_force.md#derivative)
- [定位外截断](pair_force.md#cutoff)

### [按来源原子 ID 定位力误差较大的位点](local_error.md)

`CPU` `无需权重` · 5–15 秒

打乱六个原子的合成力标签顺序，把藏在较低总体 RMSE 背后的单个异常位点揪出来。

- [打乱标签顺序](local_error.md#labels)
- [按来源 ID 对齐](local_error.md#match)
- [找出误差最大的位置](local_error.md#site)

## 预检作业与分析扫描结果

### [预检 SW 与 ML-IAP 单次反冲输入](inspect_si.md)

`CPU` `模拟预检` · 10–30 秒

构造两个模拟的 LAMMPS 作业，对比 Python 接口和命令行预检报告，全程不用启动计算引擎。

- [准备硅对照算例](inspect_si.md#inputs)
- [设置单次冲量](inspect_si.md#plan)
- [比对两份预检报告](inspect_si.md#inspect)
- [解读采样时刻](inspect_si.md#clock)

### [定位损伤概率跨过阈值的区间](damage_scan.md)

`CPU` `无需权重` · 5–15 秒

用一个晶向的合成终点数据，找出损伤比例首次跨过 50% 的相邻能量点，同时正确跳过一次缺测。

- [构造 500 fs 时的观测记录](damage_scan.md#trials)
- [只统计有效观测](damage_scan.md#valid)
- [绘制各点的 Wilson 区间](damage_scan.md#wilson)

换用自己的数据时，可以先核对 [NEP–ZBL 的拟合约定](nep-zbl.md)和[晶格占位判据](occupancy.md)。准备跑真实引擎时请看[作业指南](tde-job.md)；如果用 MACE，请先按[联合教程](joint.md)导出并核对势函数制品。
