# 第一阶段执行记录

[正式计划](PLAN.md) · [研究代码](ocean/) · [历史归档](HISTORY.md)

## 2026-12-26 UTC · 资料核验和开发

- [8ea7d9b](https://github.com/Boxin-Byron/climate-index-transfer/commit/8ea7d9b529f50ec766c89f8abb4168871671493d) 固定模型、资料范围和晋级条件。[诊断说明](ocean/DIAGNOSTICS.md)及[复核说明](ocean/VERIFICATION.md)在模型拟合前确定。新方法不读取早期模型权重。
- 在计算节点核对 CMIP5、SODA 的原文件摘要、网格、成员边界和每行间的 24 个月重叠。两个通道均未发现初始 12 个月掩码外的后期非零输入。预训练有 35,469 个按成员区分的起报时刻，770,616 个有效标签。SODA 的开发训练、验证和最终重训分别有 861、297、1,197 个起报时刻。它们经过同月去重，仍有重叠时间窗。
- 开发前在服务器上执行数据 10 项、模型 12 项和训练 15 项合成测试，均通过。正式训练固定在 [cf8644a](https://github.com/Boxin-Byron/climate-index-transfer/commit/cf8644ae75bf0bc6a8d5ee3d3dc68ee3cd04be31) 的 data、models、train 与包入口。四种架构、五个初值已提交，使用三个月双变量窗口。服务器为 Python 3.9.12，NumPy 1.21.5，SciPy 1.7.3，PyTorch 2.6.0 CPU。每个训练任务使用四个 CPU 核。
- 未完成统一选型和冻结前不使用检验期评价。保留第一阶段硬门槛，未达标不进入下一阶段。
