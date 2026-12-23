# 反冲模拟与分析教程

可以从理想硅晶胞开始，也可以直接选一篇解决手头的问题。六篇教程各自带齐输入，在装有 Jupyter 的 Python 环境中先运行 `python -m pip install tdekit matplotlib scipy spglib`，之后即可离线运行。喜欢用命令行的话，下载同页的 Python 脚本即可。下列时间按普通笔记本电脑的 CPU 估算，不含安装依赖的时间。

## 设计反冲初态

### [在硅超胞中选择 PKA 和晶向](directions.md)

`CPU · spglib` · 5–15 秒

固定理想金刚石型硅中的一个初级碰撞原子（PKA），看看三种取样方法各会留下哪些晶向。

- [构造周期超胞](directions.md#site)
- [比较方向数](directions.md#grid)
- [读懂角度分布](directions.md#angles)

### [核对沿 [110] 施加冲量后的动能](launch.md)

`CPU` · 5–15 秒

在理想 Si64 超胞中施加相同冲量，比较原子静止和已有热运动速度时的动能增量。

- [从静止出发](launch.md#rest)
- [查看速度投影](launch.md#projection)
- [算上初速度的贡献](launch.md#thermal)

## 检查势函数与局域力

### [核对 Ge–Te 切换区内的短程排斥力](pair_force.md)

`CPU · 无需权重` · 5–15 秒

对可调 ZBL 项的能量做数值微分，与解析径向力交叉核对。

- [设置元素对参数](pair_force.md#pair)
- [比较径向力](pair_force.md#derivative)
- [定位外截断](pair_force.md#cutoff)

### [按来源原子 ID 定位力误差较大的位点](local_error.md)

`CPU` · 5–15 秒

将六个原子的合成力标签打乱顺序，找出总体均方根误差较小时仍可能遗漏的局域离群点。

- [打乱标签顺序](local_error.md#labels)
- [按来源 ID 对齐](local_error.md#match)
- [找出误差最大的位置](local_error.md#site)

## 预检作业与分析扫描结果

### [预检 SW 与 ML-IAP 单次反冲输入](inspect_si.md)

`CPU · 模拟预检` · 10–30 秒

构造两种模拟的 LAMMPS 作业，比对 Python 与命令行预检报告，全程无需启动引擎。

- [准备硅对照算例](inspect_si.md#inputs)
- [设置单次冲量](inspect_si.md#plan)
- [比对两份预检报告](inspect_si.md#inspect)
- [解读采样时刻](inspect_si.md#clock)

### [定位损伤概率跨过阈值的区间](damage_scan.md)

`CPU` · 5–15 秒

用一个晶向的合成终点数据，找出损伤比例首次跨过 50% 的相邻能量点，并处理一次缺测。

- [构造 500 fs 时的观测记录](damage_scan.md#trials)
- [只统计有效观测](damage_scan.md#valid)
- [绘制各点的 Wilson 区间](damage_scan.md#wilson)

换用自己的数据时，先核对 [NEP–ZBL 的拟合约定](nep-zbl.md)与[晶格占位判据](occupancy.md)。准备运行真实引擎时，请参考[作业指南](tde-job.md)。如果使用 MACE，还需按[联合教程](joint.md)准备并核对导出物。
