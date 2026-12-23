# 开发范围

TDEkit 基于 ASE 结构构建，把反冲方案与各引擎特有的单位和输入格式解耦，每个算例都拥有独立的输出目录。验证从零能量对照和已知非零反冲出发，逐项检查原子身份、初速度、能量有限性以及轨迹完整性，用来确认软件在对应引擎和势函数下的行为。

| 参考项目 | 借鉴的设计思路 |
| --- | --- |
| [GPUMD-Wizard](https://github.com/Jonsnow-willow/GPUMD-Wizard)，AGPL-3.0 | 使用 ASE 结构，将示例与核心代码分离，并由用户自备引擎可执行文件。 |
| [ezcascades](https://github.com/mb4512/ezcascades)，CC0-1.0 | 显式记录算例参数，分开离位阈能搜索和多次级联流程。 |
| [irradiapy](https://github.com/acgc99/irradiapy)，MIT | 保存级联数据来源，将后处理与模拟执行解耦。 |

以上项目仅作为工作流设计参考，TDEkit 由自身代码实现并采用 MIT 许可。

## 开发与验证

已完成的 LAMMPS、CP2K 和 GPUMD 实测记录见[验证记录](validation.md)；固定 NEP 主体拟合短程振幅所需的数据见 [NEP–ZBL 指南](nep-zbl.md)。开展正式的长时反冲研究时，请保留无缺陷参考构型与实际初态，记录独立热初态重复次数，并确认积分步长与观测窗口适合目标材料；势函数与集群调度配置由用户自行提供。
