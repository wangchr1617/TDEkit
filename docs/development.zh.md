# 开发范围

TDEkit 采用 ASE 结构，将反冲方案与各引擎的单位和输入格式分开。每个算例单独保存引擎输入输出。验证从零能量对照和指定的非零反冲开始，先核对原子身份与初速度，再检查能量是否有限、轨迹是否完整。这些算例验证的是给定引擎和势函数下的软件行为。

| 参考项目 | 可借鉴的实践 |
| --- | --- |
| [GPUMD-Wizard](https://github.com/Jonsnow-willow/GPUMD-Wizard)，AGPL-3.0 | 使用 ASE 结构，完整示例与实现代码分开存放，由用户提供引擎。 |
| [ezcascades](https://github.com/mb4512/ezcascades)，CC0-1.0 | 明确保存算例参数，分别提供离位阈能和多次级联模拟流程。 |
| [irradiapy](https://github.com/acgc99/irradiapy)，MIT | 记录级联数据来源，将后处理与模拟执行分开。 |

这些项目为工作流设计提供参考。TDEkit 自行实现相关功能，沿用 MIT 许可。

## 开发与验证

已运行的 LAMMPS、CP2K 和 GPUMD 算例见[验证记录](validation.md)。固定 NEP 主体后拟合振幅所需的参考和留出数据见 [NEP–ZBL 工作流](nep-zbl.md)。

研究更长时间尺度的反冲过程时，保留无缺陷参考结构和实际初态，记录独立热初态的重复试验，核验积分步长与观测窗口是否适合目标材料。项目势函数和生产 PBS 配置由计算环境提供。
