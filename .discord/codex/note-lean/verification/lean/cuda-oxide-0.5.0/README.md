# cuda-oxide 0.5.0 的 `#[verify(...)]` 如何工作

**编译器把内核的访问和同步行为翻译成 Lean 程序，为选定的安全性质生成定理。** 在前提成立时，定理覆盖模型中的所有合法输入和线程。编译器据此可以删除已证明冗余的边界检查。验证的对象是 GPU 后端中间表示的抽象，结论止于具体定理。把向量加法换成减法，两次正式构建都通过，Lean 文件逐字节相同，PTX 算术指令却变了。

范围限定在 [NVIDIA cuda-oxide v0.5.0](https://github.com/NVIDIA/cuda-rust/releases/tag/cuda-oxide%2Fv0.5.0) 的原生 Rust SIMT 路径。核对了本机 `cargo oxide --version`、安装记录 `source-rev.txt` 和源码提交 `32b93c104dc6e6445a9884f8e16f4862f2da951f`。以下实现链接都固定到该提交。[版本手册](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/cuda-oxide-book/gpu-safety/verified-kernels.md#L5) 将功能标为预览，使用 [Rust 1.99.1](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/rust-toolchain.toml) 和 [Lean 4.33.1](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/lean-toolchain)。本目录的生成文件要在对应的 `oxide-proofs-preview` 环境中分别检查，不能直接用上级 NoTe 实验的 Lean 4.37.1 替代。

| 本地材料 | 推荐先看的位置 |
| --- | --- |
| [vecadd.mir](vecadd.mir#L2) | 导出器输入中的函数属性、[分支与两个断言](vecadd.mir#L85)、[浮点加法与写入](vecadd.mir#L115) |
| [VecAdd.lean](VecAdd.lean#L14) | 正式构建生成的程序、[证明表](VecAdd.lean#L49)、[七个具体性质](VecAdd.lean#L67) |
| [Sync.lean](Sync.lean#L32) | 一次无条件 `sync_threads()` 如何生成 CTA 和 warp 一致性、控制流与屏障证明 |
| [ExpectedIndex.lean](ExpectedIndex.lean#L26) 和 [WrongRead.lean](WrongRead.lean#L57) | 在真实生成的两个 NoTe 样例上，额外证明线程访问的元素正确，或给出读错元素的可达反例 |
| [sync-results.csv](sync-results.csv) | 上游同步测试逐项期望和实测，包含同时拒绝正确版和错误版的情况 |

## 1. 跟踪一个内核从 Rust 到 Lean 的过程

从 [safe_vecadd](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/examples/safe_vecadd/src/main.rs#L43) 抽出单个内核，保留 `#[cuda_module]` 外层与必要导入，宿主入口为空。下面是等价的精简写法。

```rust
#[launch_contract(
    domain = 1,
    block = (256, 1, 1),
    requires = (a.len() >= c.len(), b.len() >= c.len()),
)]
#[verify(no_oob_idx(a, b, c), disjoint_writes(c), writes_all_elems(c))]
#[kernel]
pub fn vecadd_mut_slice(a: &[f32], b: &[f32], c: &mut [f32]) {
    let idx = thread::blockIdx_x() as usize * thread::blockDim_x() as usize
        + thread::threadIdx_x() as usize;
    if idx < c.len() {
        c[idx] = a[idx] + b[idx];
    }
}
```

### 1.1 两份属性分别约束谁

`#[launch_contract]` 给出证明前提。这里是 1D、固定线程块大小和两个长度不等式。[宿主端生成代码](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/cuda-macros/src/cuda_module/contract.rs#L703) 在类型化启动路径检查运行时参数，用有溢出检查的 `u64` 加减乘求值，区分前提不满足和表达式溢出。请求 `writes_all_elems(c)` 还会[检查网格覆盖](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/cuda-macros/src/cuda_module/contract.rs#L759)，即 `c.len() ≤ grid.x × block.x`。绕过这个启动器、手工加载 PTX 时，调用方需要自己保证同样的前提、参数布局、对齐、别名约束和缓冲区存活期。

`#[verify(...)]` 列出要得到的结论。[参数解析器](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/cuda-macros/src/verify.rs#L147) 要求至少一个子句。裸 `#[verify]` 无效。宏会检查名称、可写性和共享数组声明，拒绝手写的 `unsafe fn` 和 `unsafe` 块。对支持的共享数组和同步操作，有专门的[语法重写](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/cuda-macros/src/verify.rs#L825)。[可变切片检查](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/cuda-macros/src/verify.rs#L956) 要求覆盖每个 `&mut [T]` 的边界和跨线程访问，后者可用 `disjoint_writes` 或适用的全局 `no_data_race`。共享数组的 `no_data_race(TILE)` 需要同一属性中的 `uniform_barriers`。

### 1.2 为什么宏展开后还能知道要证什么

1. [过程宏](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/cuda-macros/src/verify.rs#L983) 将参数名解析为形参位置，将静态共享数组解析为声明序号。它插入带常量参数的标记调用，如 `__verify_no_oob_idx_config::<0>()` 和 `__verify_disjoint_writes_config::<2>()`。启动条件也会编码成标记。标记传递元数据，证明工作发生在后端。
2. [MIR 导入器](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/mir-importer/src/translator/verification.rs#L238) 从可达标记恢复元数据并[写入函数属性](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/mir-importer/src/translator/verification.rs#L334)。[本例的属性](vecadd.mir#L2) 有 `reqntid_x = 256`、`contract_requires = "s0>=s2,s1>=s2"`、`verify_no_oob_idx = "0,1,2"`、`verify_disjoint_writes = "2"`、`verify_writes_all_elems = "2"`。
3. [GPU 后端准备阶段](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/cuda-oxide-codegen/src/prep.rs#L210) 完成内存到寄存器提升和结果转发，在进一步的优化和 LLVM/PTX 降低前，把内存中的 **PostMem2Reg dialect-mir** 交给 `verify_module_kernels`。这里已有 SSA 值、基本块、参数和控制流边。普通 IR 结构校验与 Lean 验证是两个步骤。
4. [规格解析器](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/lean-exporter/src/spec.rs#L613) 再核对维度、签名和组合约束。例如只支持指定的 1D、2D 域，`writes_all_elems` 限 1D。[程序翻译器](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/lean-exporter/src/translate/program.rs#L483) 把操作翻译为 Lean 的 `MirFunc`，给待证断言分配 ID 并关联目标。遇到[无法建模的调用](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/lean-exporter/src/translate/program.rs#L3021) 会直接报错。
5. [代码生成器](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/lean-exporter/src/codegen.rs#L249) 写出程序定义、辅助等式、定理及 `#print axioms`。[运行器](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/lean-exporter/src/runner.rs#L443) 调用 Lean 或复用验证成功缓存。正式验证全部成功后才删除已证明的断言，交还后续编译阶段。

这条路径使用 cuda-oxide 自带的 MIR 翻译器和 Lean 库，不依赖 Charon、Aeneas 或 hax。通用 Rust 提取工具仍可单独用于 NoTe 的纯函数。这里已有 GPU 线程、共享内存、同步和硬件操作的专用语义，不能把通用提取器能否处理 CUDA 当作这条路径的判断标准。

## 2. Lean 中的程序和定理到底说了什么

[生成的 `mirFunc`](VecAdd.lean#L14) 保留了 21 个基本块、参数、线程块形状和前提。[`validThread`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Mir/Program.lean#L36) 限制线程坐标、32 位块坐标和域，1D 要求 `by = 0`。基础安全定理可以量化所有这样的线程，不必枚举某次实际 launch。[`validInput`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Mir/Program.lean#L109) 约束参数位宽、长度和 `requires`。对覆盖性这样的命题还要显式引入网格。

[`evalRhs`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Mir/Program.lean#L165) 用带位宽处理的自然数表示受支持的整数运算，必要时取模。不能随意把机器算术化简成无限精度代数。[`execStmts`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Mir/Program.lean#L351) 更新寄存器和同步阶段，产生[访存事件](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Mir/Program.lean#L261)，记录地址空间、缓冲区 ID、元素索引、读写方向、CTA 与 warp 阶段、同步或原子信息。[`Reachable`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Mir/Program.lean#L541) 从入口沿跳转和分支归纳定义可达性，未知条件允许两个方向。`EmitsEvent` 表示某个可达步骤产生了该事件。

例如，给定全局切片参数 $p$，无越界的量词结构可以简写为

$$
\forall E,t,e,\quad
\mathrm{validInput}(E)\land\mathrm{validThread}(t)\land
\mathrm{EmitsEvent}(E,t,e)\land e.\mathrm{space}=\mathrm{global}\land e.\mathrm{bufId}=p
\ \Longrightarrow\ e.\mathrm{index}<E.\mathrm{sliceLen}(p).
$$

该命题只约束产生的访问。一个从来不写、也不读取输出的程序也能满足输出无越界，所以需要独立的覆盖性条件。

| 子句或内部义务 | 形式化结论及边界 |
| --- | --- |
| [`no_oob_idx`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Contracts/Program.lean#L25) | 每个相关事件的元素索引小于切片长度或共享数组声明大小。以缓冲区 ID 区分对象，物理地址是否别名还依赖传参契约 |
| [`disjoint_writes(c)`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Contracts/Program.lean#L50) | 同一参数同一下标的两次访问中只要至少一次是写，就必须来自同一线程。也排除跨线程读写冲突，允许同一线程重复写 |
| [全局 `no_data_race`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Contracts/Program.lean#L92) | 对冲突访问允许满足 `morallyStrongAtomic` 的原子对，例如两个作用域都能覆盖双方的原子访问。普通访存与原子访存混用不自动豁免 |
| [共享 `no_data_race`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Contracts/Program.lean#L112) | 同时要求 `UniformBarriers`。在同一 CTA、同一屏障阶段比较访问，同 warp 还要在同一 warp 阶段。排除模型承认的异步先后顺序和适用原子对，再证明不存在跨线程冲突 |
| [`writes_all_elems(c)`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Contracts/Program.lean#L178) | 网格覆盖、`gridDimX ≤ 2^32`、`gridDimY > 0` 等前提下，对每个合法输出下标，存在一个已启动线程和无断言陷阱的写事件。32 位坐标模式另有限长要求。此处是存在量词，未断言每次执行恰好写一次、一定终止或写入值正确 |
| [`MirAssertRedundant`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Contracts/Program.lean#L151) | 对指定 ID，在任意可达块入口执行到断言前缀后，条件一定为真。这是删除该断言的单独依据 |
| [`MirNoOobClusterRank`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Contracts/Program.lean#L163) 和 [`MirNoOobTmem`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Contracts/Program.lean#L135) | 对适用操作检查对端 CTA 编号，或 TMEM 行、列、分配范围与受限 warp 的窗口。没有矩阵乘结果等式 |

### 2.1 手工推一遍向量例子的证明

令块号为 $q$，线程号为 $t$，下标 $i=256q+t$，其中 $0\le t<256$ 且 $0\le q<2^{32}$。本例使用 64 位索引，$i<2^{40}$，所以乘加不会回绕。

* **边界**。只有 $i<|c|$ 才进入访存分支。结合 $|a|\ge|c|$ 和 $|b|\ge|c|$ 即得两个输入都可读，输出也可写。
* **互斥**。若 $256q_1+t_1=256q_2+t_2$，对 256 取余得到 $t_1=t_2$，再整除得到 $q_1=q_2$。在此 1D 域中已确定同一线程。
* **覆盖**。任取 $j<|c|$，选 $q=\lfloor j/256\rfloor$、$t=j\bmod256$。网格覆盖确保 $q<\mathrm{gridDimX}$，条件分支成立且读取不会触发断言，于是产生下标 $j$ 的写事件。

这里没有用到加法的定义。查看 [MIR 第 115 行](vecadd.mir#L115) 和 [Lean 第 44 行](VecAdd.lean#L44) 能直接看到原因。两次读取和一次写入的地址被保留，浮点加法结果成为 `.assign 12 .opaqueVal`，随后仍有 `.store 17 12`。据此可以证明写到哪里，推不出 `c[i] = a[i] + b[i]`。若把无法处理的值用于地址，验证器仍要解决对应的地址义务，不能由此推断任何未知调用都会被放行。

## 3. 证明如何自动生成，为什么需要检查候选结果

### 3.1 访存与断言走符号执行路径

1. **计算候选不变量**。[`mir_def_sym_table`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Tactic.lean#L37) 在 Lean 元程序里计算候选表，把结果重新写成 Lean 定义。[`SymBlockInv`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Invariant.lean#L17) 记录基本块入口的可达性、路径条件、符号寄存器、同步阶段与循环界。[`inferSymTable`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Invariant.lean#L464) 在循环处放宽可能变化的值，用 Houdini 式筛选去掉不能保持的候选界。
2. **验证表覆盖所有可达状态**。[`validSymFunc`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Invariant.lean#L675) 检查初始状态、相关事件和断言能否解析，以及[每条后继边](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Invariant.lean#L635)能否维持不变量。生成的 [`mirFunc_valid`](VecAdd.lean#L51) 证明布尔检查为真。[`symReachable_sound`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Invariant.lean#L984) 再以可达性归纳证明具体状态落在符号近似中。搜索算法产生了错误候选时，仍需过这一关。
3. **收集有限个符号事件**。`mirAllEvents_eq` 等等式把重算的事件集合与生成的定义连接起来。[`emitsEvent_mem_collect`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Invariant.lean#L1179) 保证任意具体访存事件都有对应的符号事件。无越界逐事件检查，互斥和无竞争则需要比较两份独立线程上下文下的事件对，包括同一条指令由不同线程执行。
4. **生成并消解验证条件**。[`vcNoOobGlobal_of_table`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Vc.lean#L519)、[`vcDisjointWrites_of_table`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Vc.lean#L562) 和[断言引理](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Vc.lean#L1177) 把目标归约成带路径条件的算术命题。`mir_bind_events`、`mir_bind_pairs` 等提供具体列表。[`mir_vc`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Tactic.lean#L851) 展开定义，拆分条件并结合 `omega`、乘法单调性、位宽取模和位运算引理。拆分有预算，自动化失败也可能是近似太粗或策略能力有限。

### 3.2 覆盖性需要构造见证

仅有过近似无法推出某次写确实可达。观察 [`verify_writes_all_elems_param2`](VecAdd.lean#L87) 使用的独立路径。[`collectWriteLeaves`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Vc.lean#L1606) 收集到写操作的路径，[`buildWriteWitnessSym`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/Program/Vc.lean#L1782) 构造候选线程索引，`vcWritesAllElems` 验证网格范围、路径条件、无陷阱和写入下标。这也说明给新索引模式加支持时，证明上界与给出逆映射是两项不同工作。

### 3.3 屏障与异步操作走控制流证明路径

[`UniformBarriers`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Contracts/ControlFlow.lean#L212) 要求存在经检查的 CTA 一致和 warp 一致的变量、指针及条件集合，并且由这些集合和 `mirFunc` 推导出的控制流图满足 [`UniformBarriersCfg`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Contracts/ControlFlow.lean#L112)。CTA 即一个 CUDA 线程块。这个区分很重要，按 warp 编号分支可以在 warp 内一致，仍可能让同一线程块只有一部分线程到达 `sync_threads()`。

在 [Sync.lean](Sync.lean#L47) 中，`mirUni_valid` 和 `mirWarpUni_valid` 先证明两个集合可信，`cfgDerived_eq` 证明控制流图与 Lean 从程序重算的结果一致，`cfgBarriers_valid` 再验证屏障检查结果。最后 `uniform_barriers_of_certs` 将这些证明合成目标定理。检查包括至少一个有效同步点、分歧分支不能绕过块级屏障、循环回边必须经过相应屏障、受支持的 warp 同步掩码和特定的共享内存初始化要求。

涉及硬件资源时，[`CtaState`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Mir/ControlFlow.lean#L21) 和 [`stepOp`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Mir/ControlFlow.lean#L379) 记录并推进抽象状态。[`inferStateMap` 和 `validStateMap`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/ControlFlow/Soundness.lean#L142) 分别推断和核验状态表，[`ctaReachable_subsumed`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Proofs/ControlFlow/Soundness.lean#L262) 连接可达状态与表。[`tmem_lifecycle`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Contracts/ControlFlow.lean#L223) 还要求合法分配列数、匹配释放、必要的提交、等待及阶段顺序等。它面向 Blackwell 的 TMEM 协议，未给出 `tcgen05.mma` 的数值语义。

**一个容易误判的例子是 `cp.async.wait_group 1`。** 上游[错误版](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/sync-bugs/pairs/cp-async-wait-group-leaves-consumed-tile-in-flight/bad.rs#L75)中，K 双缓冲要读取的是较早提交的组，允许保留一个最新组。接着提交 V 的拷贝，立即再等到剩一个组，此时 V 自己就可能仍在传输。再加线程块屏障也无法替代这次异步完成条件。[修正版](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/sync-bugs/pairs/cp-async-wait-group-leaves-consumed-tile-in-flight/fixed.rs#L90) 在读 V 前用 `wait_group(0)`。

[`validCpAsyncGroups`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Mir/ControlFlow.lean#L1406) 跟踪未提交的共享数组 ID、按新到旧排列的组和已排空的 ID。`commit` 把当前批次入队，`wait_group(N)` 保留最新 N 组，较早组进入已排空集合。读某数组时，若尚未提交，或仍有待处理组且无排空依据，就拒绝。合流时待处理信息取并集，排空证据取交集。[传播预算](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Mir/ControlFlow.lean#L1440) 为 $2\times$ 块数加 2，预算耗尽时逐块复核已经得到的入口状态能否执行本块。它经 [`validMbarArrivalCounts`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/CudaOxide/Mir/ControlFlow.lean#L1585) 纳入契约。此处证明所用的是特定抽象检查，不能外推到任意 PTX 异步队列与硬件调度。

## 4. 从 Lean 返回编译器的边界

* **只导出**。[`cargo oxide lean-export`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/cargo-oxide/src/commands/lean_export.rs#L340) 将 `CUDA_OXIDE_LEAN_EXPORT_ONLY` 置为 1。[运行器](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/lean-exporter/src/runner.rs#L508) 写出 MIR 与 Lean 后提前返回。导出成功只说明翻译完成，后面的负例中有多项仍能正常导出。
* **正式构建**。[运行器](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/lean-exporter/src/runner.rs#L303) 准备 `CudaOxide` 库，优先以 `LEAN_PATH` 加载编译产物直接运行 `lean`，否则用 `lake env lean`。超过 64 个基本块且包含相关屏障或 TMEM 义务时，[代码生成器会拆成两份](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/lean-exporter/src/codegen.rs#L61)，分别验证控制流和算术访存，必须都成功。
* **公理和缓存**。非零退出、`sorryAx`、特定 `sorry` 警告都会失败。运行器解析 `#print axioms` 的依赖列表，只允许 `propext`、`Quot.sound`、`Classical.choice`。这是对生成输出文本的检查，未另行检查每条目标是否都打印过。[成功缓存](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/lean-exporter/src/runner.rs#L111) 用工具链文件、编译库或证明库源码、生成的 Lean 源码计算 SHA-256，命中 `.ok` 可复用。审计时可关闭该缓存，同时确保 Cargo 确实重新编译目标。
* **删除断言**。全部验证成功后，[`Operation::erase`](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/lean-exporter/src/runner.rs#L546) 只作用于收集到的 `proven_assert_ops`。本例 [MIR](vecadd.mir#L98) 中只有输入 `a` 和 `b` 两个 `mir.assert`，各自有一条 [`MirAssertRedundant` 定理](VecAdd.lean#L92)。实际日志报告删除 **2** 个断言。程序原有的 `if idx < c.len()` 仍负责过滤尾部线程，不应把源码中三个索引表达式都算成被删除的检查。

**可信边界**包含 Rust 类型与引用规则、宏生成的启动约束、MIR 导入和 SSA 转换、导出器对操作与断言的映射、Lean 内核和获准公理、缓存和工具链完整性、删除断言及后续 LLVM、PTX、驱动和设备执行。Lean 校验的是给定 `mirFunc` 上的定理。要把结论完整传到真实内核，还需要翻译保语义、硬件模型与执行一致等依据。此版本的生成文件没有给出从 Rust 源码到机器指令的端到端精化定理。

## 5. 实测哪些错误会被拦截

对单内核样例分别运行 `cargo oxide lean-export --arch sm_89` 和 `cargo oxide build --arch sm_89`。前者使用同版已安装后端，后者指定由固定提交在隔离目录重新构建的后端，关闭 Lean 成功缓存。两个命令得到的基准 Lean 文件逐字节相同。表中“未通过”指编译或证明阶段拒绝，未在 GPU 上执行这些内核。

| 只改变这一点 | 仅导出 | 正式构建及对应原因 |
| --- | --- | --- |
| 原始向量加法 | 通过 | 通过，3 个边界性质、1 个互斥性质、1 个覆盖性质、2 个冗余断言性质 |
| 加法改减法 | 通过 | 通过，本例的安全性质不区分两种浮点运算 |
| 去掉 `a.len() >= c.len()` | 通过 | Lean 未通过，无法保证输入 a 的边界和无陷阱写。例如 `a.len() = 0`、`c.len() = 1` |
| 改读 `a[idx + 1]` | 通过 | Lean 未通过。等长非空时末元素的读越界 |
| 所有活动线程写 `c[0]`，去掉覆盖子句以隔离冲突 | 通过 | Lean 未通过，长度至少 2 时线程 0 与 1 会冲突 |
| 分支增加 `idx > 0` | 通过 | Lean 未通过，输出 0 缺少覆盖见证 |
| 去掉 `disjoint_writes(c)` 且无替代子句 | 拒绝 | 宏先拒绝未满足要求的 `&mut [f32]` |
| 手写 `unsafe` 块进行指针写入 | 拒绝 | 宏先拒绝手写的不安全块 |
| 独立内核 `converge(_n: u32)` 无条件执行 `sync_threads()` | 通过 | `uniform_barriers` 通过 |
| 改成只有 `threadIdx_x() < 128` 的线程执行屏障 | 通过 | Lean 未通过，`cfgBarriers_valid` 无法成立 |

**数值反例可直接复核。** 加、减两份生成文件的 SHA-256 均为 `604fc66c73d6c0caf7b6306f0517ef037833fc722c450ac081c07fa7bd134cdc`。两份 PTX 只有第 48 行不同。以 `a[0] = 3.0`、`b[0] = 1.0` 为例，预期的两个结果分别是 4 和 2，安全定理无需改变。

```diff
- add.f32  %r5, %r3, %r4;
+ sub.f32  %r5, %r3, %r4;
```

**同步回归**使用上游 [check-sync-bugs.py](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/check-sync-bugs.py#L186) 对 `sm_100a` 生成 NVVM IR。脚本要求进程成功且出现验证通过消息，不能把每个失败都归因于 Lean 找到了反例。[逐项记录](sync-results.csv)的 45 对内核中，41 对正确版通过、错误版拒绝，4 对两版都拒绝，没有两版都通过或仅错误版通过。另有 10 个独立样例，1 个正例通过、9 个负例被拒。全部符合脚本预期。两版都拒绝的四对是 `dsmem-ring-signals-wrong-peer`、`fence-in-inline-ptx-ok`、`tma-reuse-fence-missing-behind-inline-ptx`、`tmem-release-arrive-before-alloc-phase-observed`。这些用例揭示支持范围，不能据此声称能识别所有相应缺陷。

## 6. 把 NoTe 放进同一内核

### 6.1 同一个线程布局，三种 Rust 表达

在隔离工程里依赖本地 `noodte 0.1.0`，`src` 与 `dce348b` 相同。使用 `-Znext-solver=globally` 处理该 crate 的泛型约束。保持前面的 256 线程、切片和长度条件，令 `tx` 为块内线程号，`bx` 为块号，二者均为 `usize`。先只请求边界与互斥，再加入 `writes_all_elems(c)` 重跑三种表达，结果一致。

| 表达 | 正式构建 | 验证器实际看到的内容 |
| --- | --- | --- |
| 手写 `bx * 256 + (tx / 8) * 8 + tx % 8` | 通过 | 除、乘、余数、加法及后续访存 |
| [`Layout::call`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/layout.rs#L464) 在 `const` 中计算步幅，代入同一公式 | 通过 | 步幅已折叠成常量 8，[生成文件](StaticLayout.lean#L40)与手写版本逐字节相同 |
| 运行时传入 `(tx / 8, tx % 8)` 给同一个静态形状的布局 | 翻译拒绝 | `mir.call: unmodeled function call`，残留 [`IndexToCoord::index_to_coord`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/shape/coord.rs#L296)，尚未产生 Lean 证明 |

下面是通过的内核索引片段，保持其余逻辑不变。

```rust
let tx = thread::threadIdx_x() as usize;
let bx = thread::blockIdx_x() as usize;
let pitch = const {
    let layout = Layout::new(
        int_tuple![Int::<32>, Int::<8>],
        int_tuple![Int::<8>, Int::<1>],
    );
    layout.call(int_tuple![1i32, 0i32]) as usize
};
let idx = bx * 256 + (tx / 8) * pitch + tx % 8;
```

动态版本把相同的 `let layout = ...` 放到 `const` 块外，使用 `let idx = bx * 256 + layout.call(int_tuple![(tx / 8) as i32, (tx % 8) as i32]) as usize;`。形状和步幅仍然都是静态的，变化的是坐标求值时机。仅在临时副本把元组实现标为 `#[inline(always)]`，报错会移到尾元组的同名调用。另试全局提高 MIR 内联阈值时先遇到依赖的 LTO 位码错误，关闭 LTO 后仍有尾元组调用。不能凭诊断中建议内联就断言该方法可以解决问题。本仓库的 Rust 源码保持原样。

完整三种性质下，静态版和手写版生成文件的 SHA-256 均为 `64a7101bc19f80e627a505e9036a1da9366e0db0f0416f39ef189898b0938409`。这只说明这次具体实例被翻译成相同的安全模型。编译期为什么得到 8、其他形状与有符号溢出的行为仍要靠 [NoTe 的独立定义与代码对应证明](../README.md)回答。

### 6.2 超出内置属性，直接证明元素对应关系

以逐元素加法为例，即便没有越界，也可能读错位置。本次对通过的静态版只改一处，把 `a[idx]` 换成 `a[0]`。两个版本在实际后端都证明了全部内置请求，且各删除两个断言。只要写分支生效，就有 `0 < c.len() ≤ a.len()`，所以读取下标 0 确实安全。

在独立的 [ExpectedIndex.lean](ExpectedIndex.lean#L26) 里导入真实生成的 [StaticLayout.lean](StaticLayout.lean)，添加一条用户定理，未修改 cuda-oxide。对任意合法输入、线程和该程序发出的任意访存事件，证明

$$
e.\mathrm{index}=256\,t.\mathrm{bx}+t.\mathrm{tx}.
$$

证明首先展开 `symMemEvents`，用 `mir_vc` 检查所有符号访问均为单元素、换算因子为 1，并满足期望下标。再由 `emitsEvent_mem_collect` 把任意可达事件映射到其中一项。由于范围只有一个元素，事件内部的偏移只能为 0，于是得到实际事件的下标等式。该定理在固定版本 Lean 上通过，依赖 `propext`、`Classical.choice` 和 `Quot.sound`。把导入改成 [Broadcast.lean](Broadcast.lean#L42) 重跑，`omega` 无法证明该等式。

自动化失败本身不能证明命题为假。因此另写了 [WrongRead.lean](WrongRead.lean#L57)，**正面证明存在错误读取**。三个切片长度都取 2，块号为 0，线程号为 1。从入口依次证明基本块 0 到 15 可达，验证块 15 的条件寄存器为假，沿界内分支到 16，再到 17。执行该块产生输入 0 的全局读事件，其元素下标为 0，期望下标为 1。这里使用与内置验证完全相同的 `Reachable` 和 `EmitsEvent` 语义。

| 生成程序 | 内置边界、写入互斥、覆盖 | 独立的线程与元素对应规格 |
| --- | --- | --- |
| [静态布局逐元素读](StaticLayout.lean#L42) | 全通过 | [`NoTe.expectedIndex`](ExpectedIndex.lean#L26) 证明所有可达访存符合规格 |
| [同一布局广播输入 A 的首元素](Broadcast.lean#L42) | 全通过 | [`NoTe.wrongRead`](WrongRead.lean#L57) 证明存在违反规格的可达访存 |

这两条定理单独重放，当前 `#[verify]` 不会自动调用它们。正例只约束已经发生的访存下标，不保证某次读取一定发生，也未规定操作数配对和最终内存内容。负例针对逐元素加法的规格，若算子的本意就是广播，规格也需要相应调整。

### 6.3 对 NoTe 的验证分工

1. **库级数学**。以独立偏移函数为规格，证明坐标展开、内积、静态分派及运行期 `int` 溢出语义。选择 Charon 是为了获取结构化 Rust 表示，Aeneas 可将支持的借用程序转成 Lean 函数，hax 提供 Cargo 入口。上级报告的[实测版本](../README.md#L166)中，hax 的 Lean 路径也用到前两者，同一提取瓶颈会影响多条调用路径。
2. **内核级安全**。用 cuda-oxide 验证访问边界、写入归属、覆盖及具体同步协议。优先让静态布局在编译期求值。动态坐标要重新检查真实 PostMem2Reg，确认调用可翻译且溢出路径未丢失。
3. **内核级数学**。把 `expectedIndex` 推广为按缓冲区、读写方向和线程分片参数化的映射。COPY 需要源、目标以及读写版本的对应。GEMM 还需要每个输出的归约维覆盖、规约顺序、初值、乘加和舍入语义。当前 `.opaqueVal` 的抽象已丢弃浮点算子信息，证明结果值必须扩展程序与状态模型，或建立与保留数值计算的另一份语义之间的对应。

## 7. 复现与排查

### 7.1 只重放本目录的证据

准备上述提交的 `cuda-rust` 源码、固定版本 Lean 和 Lake。先在 **NoTe 仓库根目录** 记录本目录的绝对路径，再进入上游证明库。以下为 Linux 命令，`CUDA_RUST` 指向固定提交的 `cuda-rust` 根目录。此过程不需要 CUDA 设备。

```bash
set -eu
proofs="$PWD/verification/lean/cuda-oxide-0.5.0"
cd "$CUDA_RUST/cuda-oxide/oxide-proofs-preview"
out="$(mktemp -d)"
lake build CudaOxide
lake env lean "$proofs/VecAdd.lean"
lake env lean "$proofs/Sync.lean"
for module in StaticLayout Broadcast; do
  lake env lean -R "$proofs" -o "$out/$module.olean" "$proofs/$module.lean"
done
export LEAN_PATH="$out:$(lake env printenv LEAN_PATH)"
lean "$proofs/ExpectedIndex.lean"
lean "$proofs/WrongRead.lean"
```

四份生成物共用 `CudaOxide.Generated` 下的定义名，要分进程检查，避免同一 Lean 文件同时导入两个同名程序。`StaticLayout` 和 `Broadcast` 分别只导入到对应的手写定理文件。四个生成文件均保留编译器原文，[vecadd.mir](vecadd.mir) 取自仅导出模式，去掉包裹标题和行尾空白。重放只能验证已保存文件上的命题，更新 Rust 代码后应重新导出。

### 7.2 从 Rust 重新生成

在上游 `cuda-oxide` 目录按其[工具说明](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/oxide-proofs-preview/README.md#L96)准备 Rust 组件和对应后端，确保 `lake` 在 PATH 中。以下命令沿用上一节的环境变量和临时输出目录，建议使用新的构建目录以确保重新生成。上游 `safe_vecadd` 包含多个内核，`--function` 用于筛选要查看的单个导出结果。

```bash
cd "$CUDA_RUST/cuda-oxide"
export CUDA_OXIDE_NO_LEAN_CACHE=1
cargo oxide lean-export safe_vecadd --arch sm_89 --function vecadd_mut_slice
cargo oxide build safe_vecadd --arch sm_89
python3 oxide-proofs-preview/check-sync-bugs.py --jobs 3 --json-out "$out/sync.json"
```

本次为了逐字节对照，在隔离工程里只保留第 1 节的内核。工程依赖固定提交下的 `cuda-device`、`cuda-host`、`cuda-core`，用 `cuda_device::{cuda_module, kernel, launch_contract, thread, verify}` 导入宏和设备操作。正式构建使用相同源码编译的 `librustc_codegen_cuda.so`，通过 `CUDA_OXIDE_BACKEND` 指定。在这种单一目标的工程目录运行

```bash
cargo oxide lean-export --arch sm_89 > "$out/vecadd.bundle"
CUDA_OXIDE_NO_LEAN_CACHE=1 CUDA_OXIDE_DUMP_LEAN="$out/actual.lean" \
  cargo oxide build --arch sm_89
```

`CUDA_OXIDE_DUMP_LEAN` 是单一路径，多内核或分片验证时可能相互覆盖。NoTe 变体另加本地 `noodte` 路径依赖和 `use noodte::{int_tuple, integer::Int, layout::Layout};`，在 crate 头启用 `const_trait_impl, min_generic_const_args, generic_const_args, macroless_generic_const_args`，在 `.cargo/cuda-oxide.toml` 设置 `extra-rustflags = ["-Znext-solver=globally"]`。若需要行号，用 `--lineinfo`。[完整设备变量调试](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/cuda-oxide/crates/cuda-oxide-codegen/src/prep.rs#L104)与此版本验证所需的 mem2reg 不兼容。

排查失败时先看哪一层停止。宏诊断说明属性或接口不合规，`unmodeled` 说明翻译器尚未接受程序，`omega could not prove` 需要检查算术命题和近似，`cfgBarriers_valid` 失败需要检查同步控制流。最终应确认实际构建输出出现对应内核的 `[lean-verifier] Verified kernel`、预期性质和断言数量。
