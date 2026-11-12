# Lean 形式化：范围与复现

工具链固定为 **Lean 4.19.0 / Mathlib v4.19.0**，依赖提交在 `lake-manifest.json`。
这是既有证明的形式化，不增加模型、常数或数值实验。

```bash
cd formal
lake update
python verify.py
```

`verify.py` 先运行 `lake build --wfail`，再审计编译环境中项目定理的传递公理依赖。
只允许 Lean 常用的 `propext`、`Classical.choice`、`Quot.sound`；额外公理、证明占位符
和 `native_decide` 引入的额外信任都不能通过。已保存的实际运行结果见
[verification.json](verification.json) 和 [verification.log](verification.log)，前者记录源文件哈希。

| 请求 | 已形式化的准确范围 | 源码 |
|---|---|---|
| log cosh 上界 | 对全部实数的六次多项式上界；使用导数比较和偶对称性 | [LogCosh.lean](DecisionExponent/LogCosh.lean) |
| 两个 Chernoff 下界 | 两个指定倾斜参数、指定 2/4/6 阶脉冲矩的有理表达式严格下界，以及给定熵上界后的 0.07315 余量 | [Arithmetic.lean](DecisionExponent/Arithmetic.lean) |
| J(2)=37/324 | 包含正部在 1/2、1/3 处的分段、两次真实积分和最终恒等式 | [ExactMemory.lean](DecisionExponent/ExactMemory.lean) |
| RR 因式分解 | 一般符号恒等式及实际实数幂 z^c、z^(c−1) 的版本 | [Arithmetic.lean](DecisionExponent/Arithmetic.lean) |
| RR 进入性质 | 共享噪声精确抵消、max 漂移的斜率界、原始 max 更新下进入错误集前 y<x<0 | [RREntry.lean](DecisionExponent/RREntry.lean) |
| 定理 B 核心 | 任意实内积空间的能量展开、配方下界、论文给定 M 的缩放控制严格可行性、候选代价精确展开 | [Perturbation.lean](DecisionExponent/Perturbation.lean) |
| D_b 的 Lipschitz 性 | 概率核积分与 Hilbert 核表示的版本；由 Cauchy–Schwarz 和正部的 1-Lipschitz 性推出 | [ODEEstimates.lean](DecisionExponent/ODEEstimates.lean) |
| ODE 的二阶余项 | 对满足正部 Volterra 固定点方程的解，推导 0≤d≤ερ 和二阶余项；不是把这些结论写成假设 | [ODEEstimates.lean](DecisionExponent/ODEEstimates.lean) |
| 有限乘积变测度 | 乘积分布归一化、逐原子似然恒等式、事件转移、并集界和给定失败概率后的定量下界 | [ChangeOfMeasure.lean](DecisionExponent/ChangeOfMeasure.lean) |

这些行的证明都由 Lean 检查，但范围不等于整篇论文。具体还缺什么、为什么不能标为完成，
见 [COVERAGE.md](COVERAGE.md)。编译通过也不把一个带显式假设的定理变成其尚未形式化的模型实例。
