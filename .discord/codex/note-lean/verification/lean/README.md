# 用 Lean 4 验证 NoTe 的布局数学

研究对象为 [`noodte`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/Cargo.toml) 在 `dce348bd8bac2305ea5ec3623c9da96468019aea` 的实现。本文把“符合数学定义”拆成三个可单独审查的问题。

1. 数学定义是否准确表达用户能观察到的结果？例如扩展域上，最后一个大小为 1 的维度仍然可能改变偏移。
2. 在什么前提下，每一步机器运算都能给出数学结果？中间乘法可能先于最终求和溢出。
3. 当前 Rust 代码经过常量求值、trait 分派和单态化后，是否实现了这个运算？要拿实际构建产生的程序来证明这一点。

**建议维护一套独立的数学定义，用证明连接算术和布局，再让具体 Rust 入口逐个接入。** 首批值得验收的路径是 `floor_divmod → idx2crd → inner_product → Layout::call`。它同时支撑合并、组合、切片和访存。现阶段已经接入了部分实际编译器中间表示（MIR），还有三个通用布局定理可用于后续工作。

## 1. 现有证据和复现

| 目标 | 本次实际通过的检查 | 还缺的连接 |
| --- | --- | --- |
| [`floor_divmod_values`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/integer/ops.rs#L216) | 从原 crate 构建 Debug 和 Release，各抽取运行时与常量求值（CTFE）两个函数体。四份翻译的结果对所有 `i32` 输入对都等于 `spec`，覆盖失败分支 | MIR 打印与专用翻译器属于信任基础 |
| [`floor_div`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/integer/ops.rs#L820)、[`floor_rem`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/integer/ops.rs#L856) | [两个真实公开调用](public.rs) 在具体类型 `(int, int)` 下内联。Lean 证明各自输出和失败情况分别等于规格的两个投影 | 只覆盖指定优化参数下的动态单态实例。组合接口 `floor_divmod`、其他类型和静态报错的完整分派尚未提取 |
| [`evaluate_spec`](NoTe.lean#L392) | 任意长度正尺寸整数布局，合法索引且有符号上下界可表示时，带逐步检查的参考求值器一定成功且等于数学偏移 | 参考求值器用了已证明的除法模型。其余部分仍需连接 Rust 的树遍历、标量乘加和边界实现 |
| [`coalesces_sound`](NoTe.lean#L198) 与 [`merged_axis`](public.rs#L26) | 任意合法合并步骤序列保持大小与规定域上的取值。对一个静态实例还读取了 Rust 编译期输出，验证它对所有整数索引保持数学偏移 | 仍需证明 Rust 每次选择的步骤合法、处理层次结构正确，并检查机器运算 |
| [`distribute`](NoTe.lean#L305) | 在不连续的边界上满足无进位条件时，左布局可分配到任意多个带符号的右侧贡献 | 仍需证明 `max_residue`、`integer_carries`、单模式组合等实现满足定理前提 |
| 动态、混合、静态、异常行为 | [7 个 Rust 例子](public.rs) 各跑 Debug 和 Release，另跑了仓库 33 组共 392 个单元和集成测试 | 有限测试用于互证与回归，不能替代全称定理 |

### 在仓库根目录运行

验证环境为 Linux x86-64、Python 3.12、仓库锁定的 Rust 1.99.1 和 [Lean 4.37.1](https://github.com/leanprover/lean4/releases/tag/v4.37.1)。脚本需要 Python 3.11 以上的 `tomllib`。`lean` 可由 elan 在本目录按 [lean-toolchain](lean-toolchain) 选择，也可直接使用相同版本的二进制。工具链备齐后，主实验无需网络、Lake 依赖、Mathlib、hax 或 GPU。

```sh
python3 verification/lean/check.py
python3 verification/lean/check.py --show --replay
cargo test --locked --offline --tests
```

`--show` 同时打印六个从 MIR 生成的函数、一个静态布局结果及对应定理，便于检查翻译。`--replay` 还会用同一工具链的两个检查器重放临时生成的 `NoTeAll.olean`。单看数学证明可以在 `verification/lean` 下运行 `lean -DwarningAsError=true NoTe.lean`，这一步不会读取 Rust。实验没有修改生产代码、`Cargo.toml`、Rust 工具链或原有 CI。

[check.py](check.py) 使用独立临时目录，运行 `cargo rustc --locked --offline --lib -- --emit=mir` 及其 Release 版本。它跟踪可达基本块、分支、断言、标量赋值和返回值。遇到未知操作、循环、未紧接断言的带溢出标志算术或缺少除法保护时停止。公开入口用 `-O -Zmir-opt-level=4 -Zinline-mir` 并提高内联阈值，保留仓库的 `-Znext-solver=globally`。如果得到残留函数调用，翻译会失败。

共 12 个入口的 `#print axioms` 输出都只含 `propext`、`Classical.choice` 和 `Quot.sound`。脚本拒绝缺失的公理报告、其他公理和 Lean 警告。另用 `leanchecker` 和 `leanchecker-paranoid` 重放了完整证明。Lean 内核检查的是形式陈述与证明，仍需人工审查陈述的含义和导入程序。参见 [Lean 的证明审查指南](https://lean-lang.org/doc/reference/4.37.1/ValidatingProofs/)。

### 信任边界

- **数学层**依赖定义、Lean 内核、标准库及列明的公理。没有 `sorry`、自定义公理、`native_decide` 或外部求解器结论。
- **MIR 层**还信任 rustc、具体编译选项、函数选择、[专用 Python 翻译](check.py) 对无副作用的整数临时值及分支的解释。`none` 统一观察到失败，不区分消息、展开、终止或诊断代码。`Div` 和 `Rem` 在通过保护后按有符号截断解释。带溢出标志的值只在断言成功后使用。Release 的普通加减通过 `Int32.ofInt` 解释，证明同时给出修正值可表示。此处未验证 rustc、目标机器码或任意 MIR 解释器。
- **回归层**在临时 MIR 中分别改变符号判断、余数修正、除零检查和分支方向，均未通过。未知操作也被拒绝。此实验可以发现这几类偏差，不能证明翻译器本身正确。[Rust 编译器指南](https://rustc-dev-guide.rust-lang.org/mir/index.html) 明确提示文本格式会变。专用翻译只用于这个小实验，扩大覆盖时应优先使用结构化前端。

## 2. 数学定义怎样落在代码上

规格的外部依据可以从 Cris Cecka 的 [CuTe Layout Representation and Algebra](https://arxiv.org/abs/2603.02298) 第 2、3 节和 [CUTLASS 布局代数文档](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html) 开始。扩展域与尾部单位维可对照 [PyCuTe 的布局定义](https://github.com/NVlabs/CuTe/blob/main/docs/03_layout.md) 和 [coalesce 与 coalesce_z 的约定](https://github.com/NVlabs/CuTe/blob/main/docs/04_layout_algebra.md)。[Categorical Foundations for CuTe Layouts](https://arxiv.org/abs/2601.05972) 给出了可处理布局类上的结构与组合条件，可作为后续构造可组合子集的依据。每条外部性质都要映射到 NoTe 的输入域，尤其要单独检查负数、零尺寸、稀疏基和二元多项式。

### 除法约定决定负索引的意义

[`int` 和 `uint`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/integer.rs#L88) 分别为 `i32`、`u32`。Lean 中用无界 `Int` 表述数学等式，`Fits` 约束每个有符号机器值。Rust 代码继续使用原来的位宽。不能让 Lean 的全函数自动替 Rust 决定失败语义。

| 算式 | 商和余数 | `7, -3` | `-7, 3` |
| --- | --- | --- | --- |
| Rust 原生 `/`、`%` | `Int.tdiv`、`Int.tmod`，朝零截断 | `(-2, 1)` | `(-2, -1)` |
| NoTe `floor_divmod` 的目标 | `Int.fdiv`、`Int.fmod`，向下取整 | `(-3, -2)` | `(-3, 2)` |
| Lean `Int` 默认 `/`、`%` | 欧几里得除法，余数非负 | `(-2, 1)` | `(-3, 2)` |

对应定义见 [Rust 运算符规范](https://doc.rust-lang.org/reference/expressions/operator-expr.html#arithmetic-and-logical-binary-operators) 与 [Lean 整数参考](https://lean-lang.org/doc/reference/4.37.1/Basic-Types/Integers/)。对非零除数，目标商余数满足

$$
q=\lfloor a/b\rfloor,\qquad a=bq+r,\qquad
\begin{cases}0\le r<b& b>0,\\ b<r\le0& b<0.\end{cases}
$$

[`spec`](NoTe.lean#L19) 单独指定 `b = 0` 及 `(a,b) = (i32::MIN,-1)` 失败。Rust 即使关闭普通溢出检查，仍会检查有符号除法和余数的这一溢出对，见 [Rust 溢出规则](https://doc.rust-lang.org/reference/expressions/operator-expr.html#overflow)。

证明从 `tdiv/tmod` 开始。若截断余数非零且与除数异号，就把商减一、给余数加上除数。[`rounding`](NoTe.lean#L44) 证明修正对应向下取整。[`truncationFits`](NoTe.lean#L69) 和 [`resultFits`](NoTe.lean#L23) 覆盖修正前后范围。对负除数在数学域把两个参数同时取负，再用正除数的不等式证明，避免要求 Rust 能计算 `-i32::MIN`。最后 [`flow_spec`](NoTe.lean#L119) 覆盖两种溢出策略。脚本生成的四个内部函数以定义相等接入该定理，两个公开函数再按分支证明输出投影。

### 区分域、结构和求值

整数布局按树的叶序写成 $L=[(s_0,d_0),\dots,(s_{k-1},d_{k-1})]$，第一个叶子变化最快。定义 $p_j=\prod_{t<j}s_t$。当每个 $s_j>0$ 时，

$$
|L|=\prod_j s_j,\qquad
c_j(i)=
\begin{cases}
\lfloor i/p_j\rfloor\bmod s_j & j<k-1,\\
\lfloor i/p_j\rfloor & j=k-1,
\end{cases}
\qquad L(i)=\sum_j c_j(i)d_j .
$$

[`offset`](NoTe.lean#L154) 用递归除法表达同一求值规则。正尺寸使 Lean 默认的欧几里得除法和向下取整一致。Rust 中的 [`IndexToCoordCarry`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/shape/coord.rs#L319) 跳过没有叶子的子树，最后一个**实际叶子**保留整个有符号商。[`Layout::call`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/layout.rs#L464) 随后调用 [`inner_product`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/stride/product.rs#L121)，按从头至尾的顺序累加。单独的 `row_major_idx2crd` 使用末维最快顺序和无符号索引。

- `Nil` 对应空乘积 1、唯一自然坐标和偏移 0。含零尺寸的形状则没有域内坐标，[`linear_bounds`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/stride/codomain.rs#L1465) 返回 `None`。本原型把零尺寸排除在 `Axis` 外。应另证空域分支，禁止在不存在的正基数上做除法。
- `Layout::new` 只要求类型满足结构约束。负的动态尺寸在形状查询等实际检查点失败。[`Shape::size`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/shape.rs#L193) 还会先检查零尺寸。生成一个值、求总大小、给定索引求偏移是三种不同契约。
- `PartialEq` 比较形状与步幅结构。普通等价要求大小相同并在 $0\le i<|L|$ 上逐点相等。扩展等价把逐点等式提升到整数域。按模式操作还要保留指定的树边界和坐标映射。仅验证展平后的一维函数无法证明 `slice` 或 `compose_tile` 正确。

## 3. 已证明的三个布局性质

### 3.1 用两个端点保证每次乘加可表示

给第 $j$ 个叶子记 $t_j=(s_j-1)d_j$。整数步幅的两个端点为

$$
\ell=\sum_j\min(0,t_j),\qquad u=\sum_j\max(0,t_j).
$$

这对应 [`LinearBoundsAcc::push_integer_span`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/stride/codomain.rs#L1336) 与 [整数叶遍历](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/stride/codomain.rs#L1403)。合法数字的贡献 $c_jd_j$ 介于本叶的两个端点之间。任一部分和都可以看成把未参与求和的数字设为 0。由于每个叶的区间都包含 0，单项乘积和任何前缀和都在 $[\ell,u]$ 内。

[`evaluate_spec`](NoTe.lean#L392) 用归纳法同时维护剩余叶子的预算与已经累加的偏移。若各输入叶、索引和两个端点能表示为 `i32`，且索引合法，则 `evaluate xs i 0 = some (offset xs i)`。这比“假设每次乘加都安全”更有用，调用者只需提供两个端点。对单个索引求值无需假设总尺寸能放进 `i32`。使用 `size()`、`coordinates()` 或分配存储的地方需另证。

这个证明尚未给出 Rust `linear_bounds` 返回值与公式的一致性，也没有证明某个 accessor 可以解引用。下一步可独立证明区间算法，随后针对切片访问加上 $0\le base+\ell$ 和 $base+u<len$，再检查实际计算基址、索引转换和所有权的前提。

### 3.2 将合并算法变成可检查的步骤

[`Coalesces`](NoTe.lean#L176) 记录允许的数学操作。它允许保留现状、合并连续相邻维、删除非末尾单位维、在前面加同一维，以及串联多个步骤。只有普通模式允许删除末尾单位维。这样可以同时容纳静态和动态策略。

设相邻两维为 $(s,d),(t,e)$。若 $e=sd$，令 $q=\lfloor i/s\rfloor$、$r=i\bmod s$，在末尾有 $rd+qe=(r+sq)d=id$。后面还有维度时，用混合基数恒等式

$$
i\bmod(st)=(i\bmod s)+s\bigl(\lfloor i/s\rfloor\bmod t\bigr),\qquad
\lfloor\lfloor i/s\rfloor/t\rfloor=\lfloor i/(st)\rfloor
$$

保证合并后传给后缀的索引不变。[`coalesces_sound`](NoTe.lean#L198) 把局部等式提升到任意长的有限步骤序列，并证明扩展模式保留有没有实际叶子的区别。

实际 [`prepend_action`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/coalesce.rs#L298) 依赖静态知识，[`coalesce`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/coalesce.rs#L637) 从尾向头折叠。全动态 `(3,2):(1,3)` 可以保留两维。验收时应检查合法变换和可观察结果，单独讨论最小秩。

原型还检查了一个**真实的静态输出**。[`merged_axis`](public.rs#L26) 在 Rust `const` 块内执行静态 `(3,2):(1,3)` 的 `coalesce_extended()`，并读出结果的形状和步幅。脚本从优化 MIR 读取返回的常量对 `(6,1)`。生成的 `merged_spec` 用 `Coalesces.join` 检查这一步，推出大小相等和任意整数索引上的数学偏移等式。把输出改成 `(6,2)` 会使证明失败。需人工核对 Rust 样例和 Lean 中的固定输入相同。此方法可推广到更多实际输出，证明泛型算法仍需对分派归纳。

两个已在 Rust 和 Lean 中重现的例子说明了定理前提的重要性。

| 布局和索引 | 原布局 | 合并后 | 解释 |
| --- | --- | --- | --- |
| 静态 `(2,1):(1,7)`，动态 `i=2` | 7 | 普通模式 2，扩展模式 7 | 普通模式只承诺索引 0 和 1 |
| 静态 `(3,2):(1,3)`，动态 `i=i32::MIN` | 第二项乘法 panic | 扩展合并成 `6:1`，得到 `i32::MIN` | 商为 −715827883，余数为 1。第二项为 −2147483649，最终数学和却可表示 |

第二个例子的索引在普通域外。扩展域上的无界整数等式仍成立。若优化还要求保留失败行为，需要为两边的机器执行另证成功域相同，或把调用限制在双方都能安全求值的域内。用更宽的 Rust 中间类型会改变仓库的算术约定。

### 3.3 组合何时能分配到多个模式

设正尺寸左布局为 $A$，右布局各维在一个输入点上的整数贡献为 $x_j$。按右侧模式分别组合再拼接，需要证明

$$
A\bigl(\sum_j x_j\bigr)=\sum_j A(x_j).
$$

[`expand`](NoTe.lean#L242) 将任意非空左布局展开为

$$
A(i)=d_0 i+\sum_{k=1}^{m-1}
\bigl(d_k-s_{k-1}d_{k-1}\bigr)\lfloor i/p_k\rfloor .
$$

在连续边界，括号内的系数为零，进位不会改变结果。其余边界只需 $\sum_j(x_j\bmod p_k)<p_k$，此时商对这组贡献可加。[`distribute`](NoTe.lean#L305) 证明这个**充分条件**，支持负贡献。它没有宣称每一个被拒绝的组合都不存在等价布局。

例如 [编译失败样例](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/tests/diagnostics/composition_carry.rs) 中 $A=(3,2):(1,8)$，右侧两项为 1 和 2。余数和刚好为 3，$A(3)=8$，但 $A(1)+A(2)=3$。把 8 改成 3，边界系数就消失了。这也是 [动态组合测试](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/tests/test_composition.rs#L416) 中拒绝和接受两个例子的分界。

要连接 [`integer_carries`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/composition.rs#L217)，令第 $j$ 个右侧模式为 $(n_j,w_j)$。先证明 [`max_residue`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/integer/ops.rs#L296) 返回 $\max_{0\le c<n_j}(cw_j\bmod p_k)$，再证明逐次从 $p_k-1$ 扣减这些上界的检查蕴含 `NoCarry`。无回绕分支、完整周期分支与剩余循环分别用单调性、最大公约数和循环不变量处理。还需处理三个实现细节。

- 内部单位维应先消去或证明可以跳过。Rust 保留最外层单位维，不能把所有单位维都删除。
- 前缀乘积将超过 `int::MAX` 时，需要另证提前返回路径。使用“所有非负贡献之和可表示”这个假设前，要从调用条件推出它。
- 对每个单模式还要验证 [`DivideOut` 和 `KeepShape`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/composition.rs#L297) 与 [动态数组求解器](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/composition.rs#L828)。目标是接受时大小、域内偏移、必要的层次结构都正确。拒绝条件的完备性是另一个问题。

## 4. 两条 Rust 提取路径的实测结果

### 4.1 主实验为何从 rustc MIR 入手

原仓库对 [Rust 版本](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/rust-toolchain.toml)、[trait 求解器](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/.cargo/config.toml) 和 [语言特性](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/lib.rs#L114) 都有明确依赖。直接使用这个编译器可以先对照同一份源码和编译选项检查一个小函数，保留生产代码中的分派、溢出检查和常量求值函数体。当前专用翻译器只支持一小段无循环整数代码。

例如，公开商函数的目标是 `∀ a b, Fits a → Fits b → quotient a b = (spec a b).map Prod.fst`。左侧由 MIR 生成，右侧只引用数学规格。对这段代码，把流程归约到 `flow` 就能复用对所有输入的证明。若 rustc 改变基本块顺序或消除重复守卫，即使含义没变，也可能需要重新证明两段流程相同。

对 `floor_divmod(a,b)` 整体和固定形状的 `Layout::call` 尝试同样的内联，仍遇到 `Arithmetic::apply`、`IndexToCoordCarry` 和 `InnerProduct` 调用。不能把残留调用当作满足规格的黑盒。后续应按函数生成定理并在调用点应用，改用结构化 MIR 或 LLBC 处理跨函数调用。继续扩充文本正则到整个 crate 会让信任基础很难审查。

### 4.2 Charon、Aeneas 和 hax

[Charon](https://github.com/AeneasVerif/charon/blob/main/docs/usage.md) 使用对应 nightly 的编译器接口，将 Rust 转换到 LLBC。[Aeneas 的设计](https://arxiv.org/abs/2206.07185) 通过借用分析把一类 Rust 程序翻译成功能式程序，见[工具概述](https://github.com/AeneasVerif/aeneas/blob/main/documentation/aeneas-overview.md)与[支持范围](https://github.com/AeneasVerif/aeneas#targeted-subset-and-current-limitations)。在本次版本中，[hax 的 Lean 后端](https://github.com/pereq-dev/hax#for-the-lean-backend) 也调用 Charon 和 Aeneas。`cargo hax into -v lean` 的日志可见两个命令，所以这两种调用方式共享下面的限制。

使用 [hax 0.5.1](https://github.com/pereq-dev/hax/releases/tag/cargo-hax-v0.5.1)、Charon `nightly-2026.12.03`（`0.1.333`，提交 `49d0b6b`）、Aeneas `build-cfd79c8` 和 Rust `nightly-2026-11-25`。hax 项目指定 Lean 4.36.0 和 hax-lean-lib v0.3.46。下表只报告提取结果，没有构建该 Lean 项目或用它完成证明。第 1 节独立通过的证明使用 Lean 4.37.1。

| 输入与动作 | 实际结果 | 对验证范围的影响 |
| --- | --- | --- |
| 原始 crate 在提取所需 nightly 上执行 `cargo check --lib` | `E0557`，三个 generic const 特性自 1.100 起更名 | 在处理具体函数前就会失败 |
| 在隔离副本仅更换三个特性名 | Rust 1.100.0 和该 nightly 都有 7 处 `E0275`，涉及 [composition](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/composition.rs#L975) 与 [greatest_common_domain](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/greatest_common_domain.rs#L907) 中数组展平后关联类型的约束求解 | 这是 trait 求解溢出。`--start-from` 无法免除 crate 类型检查 |
| 只复制原始 `integer` 模块，替换 crate 头部的三个特性名，选内部 `floor_divmod_values` | Charon 与 Aeneas 直接运行成功，生成 1 个有实现的函数，0 个不透明函数。用 hax 默认工具版本复跑也生成 `Extraction/Funs.lean` | 有机会把标量证明迁到通用后端 |
| 同一隔离模块，入口改为调用 `floor_divmod` 的动态包装 | Charon 生成 LLBC，Aeneas 报 `Unsupported constant expression type`，涉及 `ARITH_DISPATCH`、`Arithmetic::apply` 等 | 保留泛型常量分派时仍然阻塞。`--consts values` 和优化 MIR 两种尝试也失败 |
| 尝试 Charon `--monomorphize` | 与 `--preset=aeneas` 启用的 `--no-gen-tuple-structs` 冲突。去掉 preset 可生成 LLBC，但该版本 Aeneas 拒收 | 不能据此声称已打通单态化路径 |

直接生成的 Lean 定义含 `(a : Std.I32) (b : Std.I32) : RustM (Std.I32 × Std.I32)`，依次执行除法、求余和带失败的修正。迁移时先证明有效输入一定返回成功值，再证明无效输入进入对应错误，并把 `Std.I32` 的值投影到 `Int`。需审计所有外部模板和算术模型。使用 `--sysroot default` 时尤其要检查外部依赖是否只有签名。若将来使用借用、循环或外部函数，需另外处理终止性、内存效果和外部契约。

#### 复现提取实验

在仓库根目录执行。先准备上述 nightly、相应的 rustc-dev 组件和 `cargo-hax`，由 `cargo hax tools install` 准备匹配的工具。下列命令只在新临时目录生成实验 crate。原始整数模块与仓库文件逐字节相同，头部替换只用于诊断提取兼容性。

```sh
tmp=$(mktemp -d)
mkdir -p "$tmp/src"
cp -R Cargo.toml Cargo.lock rust-toolchain.toml .cargo "$tmp/"
cp -R src/integer.rs src/integer "$tmp/src/"
sed -n '/^#!\[no_std\]/,/^#!\[allow(incomplete_features)\]/p' src/lib.rs |
  sed -e 's/min_generic_const_args/gca_min_const_items/' \
      -e 's/macroless_generic_const_args/gca_macroless_args/' \
      -e 's/generic_const_args/gca_const_items/' > "$tmp/src/lib.rs"
cat >> "$tmp/src/lib.rs" <<'RS'

pub mod integer;

pub fn dynamic_floor(a: integer::int, b: integer::int) -> (integer::int, integer::int) {
    integer::floor_divmod(a, b)
}
RS
cd "$tmp"
cargo +nightly-2026-11-25 check --offline --lib
cargo hax tools show
cargo hax into -v lean --charon-args="--sysroot default --start-from noodte::integer::ops::floor_divmod_values"
grep -A15 'def integer.ops.floor_divmod_values' proofs/lean/Noodte/Extraction/Funs.lean
cp proofs/lean/Noodte/Extraction/Funs.lean success.lean
# 下一条预期报错
cargo hax into -v lean --charon-args="--sysroot default --start-from noodte::dynamic_floor"
```

如果已将匹配版本的 `charon` 和 `aeneas` 放入 `PATH`，在同一临时目录也可直接运行以下命令，便于定位问题发生在哪一步。

```sh
charon cargo --preset=aeneas --sysroot default \
  --start-from noodte::integer::ops::floor_divmod_values --dest-file original.llbc
aeneas -backend lean -dest original original.llbc
```

## 5. 怎样把覆盖扩展到 NoTe

### 5.1 每个接口先写四个可检验的命题

设 $x$ 同时包含 Rust 类型信息和运行时数据，$E(x)$ 擦除静态标记，保留值和树结构。$f$ 是数学规格，$P$ 是它的定义域，$B$ 约束这个算法实际执行的机器步骤。`run` 表示一个可编译实例的执行。建议分别维护以下命题。

1. **结果正确**。`run x = ok y` 推出 $P(E(x))$ 且 $E(y)=f(E(x))$。例如组合成功后，须对每个输入 $i$ 证明 $C(i)=A(B(i))$，还要证明输出结构。
2. **成功和终止**。对承诺支持的输入，证明 $P$、$B$ 和结构条件蕴含存在成功返回值。只证上一条会允许一个总是失败的实现。循环应给出递减量和不变量。
3. **失败和分派正确**。可静态判定的非法实例应在所需的类型检查或常量求值位置被拒绝。留给运行时检查的非法值，在相应分支触发 panic。单独记录确定失败的阶段。`Option` 适合本原型，区分具体失败原因时可用带错误类型的 `Except`。
4. **信息保持**。约定结果应为静态类型时，检查关联类型中的数值。约定保留模式时，检查输出的结构。算法还承诺“最大”“最小”或“能处理全部合法输入”时，需要专门的最优性或完备性定理。

例如 [`Integer`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/integer.rs#L136) 已封闭到 `int` 和 `Int<N>` 两类。Lean 可用 `Option Int` 表示已知信息 $k$，用 `Fits v ∧ (∀ n, k = some n → v = n)` 联系数值 $v$。对 [`arith_dispatch`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/integer/ops.rs#L389) 逐项分类。

| 分派 | 应验证的实例 | 需要的证明 |
| --- | --- | --- |
| `Static` | 两个静态操作数，`0 * x`，`x % 1`，静态除零 | 常量相等或强制求值时报错。证明化简对每个未知实参都成立 |
| `StaticCheckedDiv` | 静态 0 除以动态 `b` | 成功时类型为 `Int<0>`，即便输出恒定也必须验证 `b ≠ 0` |
| `Dynamic` | 两个动态操作数等 | 用具体 Rust 函数体证明值和 panic 的充要条件，分别检查两种构建配置 |

对一个抽象分派函数做归纳，不能自动推出 rustc 会选择同样的关联类型。建议从同一批实例同时生成下游 Rust 类型断言、强制求值的 `const` 项、预期失败编译样例以及待验证的 Lean 项。现有 [诊断测试](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/tests/test_diagnostics.rs) 可继续检查 `E0080`、`E0277` 等真实报错。要声称覆盖任意实例，还需有可信的分派提取与对应性证明。

### 5.2 第一条完整路径的验收顺序

**第一步，给整数树建模。** 按 [`tuple`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/tuple.rs) 定义叶子和有序子树，允许空子树。定义依赖形状的自然坐标，叶子用 `Fin s`，内部节点按子树构造积。扩展坐标中最后一个实际叶子用 `Int`，其余叶子仍受各自基数约束。先证明按已知结构重新装配和展平互逆，再证明 `Nil`、单叶子、嵌套的尾部空元组分别如何传递剩余索引。

**第二步，验证 [`idx2crd`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/shape/coord.rs#L635) 与 [`crd2idx`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/shape/coord.rs#L232)。** 对处理前缀的遍历维护 $i=\sum_{j<k}p_jc_j+p_kq_k$，其中 $q_k$ 是剩余商。非末叶调用除法定理更新等式，末叶直接取商，空子树保持商不变。于是正尺寸下域内有 `pack (unpack i) = i`，合法自然坐标有 `unpack (pack c) = c`。对 Rust 的反向打包再检查实际子树大小和乘加的可表示性。不能从单点解包定理直接推得打包也能执行。

**第三步，验证 [`inner_product`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/stride/product.rs) 与 [`Layout::call`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/layout.rs#L464)。** 对任意起始累加器，证明遍历一棵树和遍历其叶序产生相同的一系列乘加。用 `evaluate_spec` 消掉域内逐步溢出的证明义务。最终验收应能从一个具体生成的 Rust 入口推出下式，其中 $L$ 为整数叶子布局，$E$ 同时擦除静态标记并按序展平。

$$
\operatorname{ValidTree}(L) \land \operatorname{Positive}(L)
\land \operatorname{Fits}(i) \land 0\le i<|L|
\land \operatorname{Fits}(\ell) \land \operatorname{Fits}(u)
\Rightarrow
\operatorname{runCall}(L,i)=\operatorname{ok}(\operatorname{offset}(E(L),i)).
$$

这是**后续验收目标**。目前在这个等式中已经证明的是带检查的平坦参考求值器。Rust 侧先覆盖静态、混合、动态各一种，特意选择有负步幅、广播、空子树和总大小超出 `int` 的样例。扩展域需要按索引重建乘加安全条件。

**第四步，单独处理布局变换。** 对具体静态结果，生成归纳证明所需的局部证据。例如合并给出相邻维及连续性，组合给出每个不连续边界的余数上界，切片给出重建原坐标的函数。Lean 复算等式和界，核对实际输出。对动态求解器，用同样的关系证明每轮循环都维持合法性。优先验证“成功时正确”和项目承诺支持的输入集。

### 5.3 其余模块的数学模型和验收条件

下表为待证明的目标。应让上层直接使用已验证的底层定理，避免为每个模块重新建一套算术。

| 层 | 建议的 Lean 模型与优先命题 |
| --- | --- |
| [integer](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/integer/ops.rs) | 数值和大小用 `Int`、`Nat` 加位宽约束。移位、掩码和符号位用 `BitVec 32`。按 Rust 定义检查大移位、负移位、`MIN`、`gcd(0,0)` 和中间溢出。为 [`integer_product_eq`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/integer/ops.rs#L252) 证明即使乘积不能表示也能正确判等 |
| [f2](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/f2.rs) | 非负 31 位值嵌入 $\mathbb F_2[X]$。逐位证明 XOR 是系数相加，`clmul` 是无进位卷积，成功时高位全零。长除法保持 $a=bq+r$，非零余式的次数递减。不要假设每个非零多项式都可逆 |
| [tuple](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/tuple.rs)、[array](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/array.rs)、[slice](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/slice.rs#L284) | 验证叶数、路径选择、拼接和数组往返的值语义。数组往返可能丢失静态类型。对正负步长分别证明 `resolve` 的长度、首位和第 $k$ 个位置与规范一致，单列空区间 |
| [basis](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/basis.rs) | 路径到系数的有限支撑函数。证明稀疏合并对每个路径等于逐项运算，且排序严格、路径无前缀冲突、静态零被移除。动态零可继续占据结构位置 |
| [shape](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/shape.rs)、[stride](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/stride.rs)、[layout](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/layout.rs) | 按 5.2 验证整数求值，再分开证明前缀与后缀乘积、行主序、边界、基向量和 F2 版本。切片要求原偏移等于视图起点与局部偏移按对应代数的和。F2 的和为 XOR |
| [swizzle](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/swizzle.rs#L65) | 写成 $S(x)=x\oplus T(x)$，$T$ 为掩码和移位。非空位段需满足宽度限制。若两段分离则 $T(T(x))=0$，故 $S(S(x))=x$。空位段为恒等。合法的零位移可能消位，见 [`is_involution`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/swizzle.rs#L386) |
| [nullspace](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/nullspace.rs)、[inverse](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/inverse.rs) | 先证 $L(N(i))=0$。只收集静态零步幅会漏掉动态零和不同维之间的抵消。整数右逆在规定前缀上证 $L(R(i))=i$，左逆先证 $L(R(L(i)))=L(i)$，再以单射性推出恢复原坐标。最大前缀另证 |
| [complement](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/complement.rs)、[logical_divide](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/logical_divide.rs)、[logical_product](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/logical_product.rs) | 验证排序、补集的单调性和正索引像集不相交。检查整除链和广播后再证覆盖与唯一性。分别证明 $A\circ(B,B^*_{\rm ext})$ 和 $(A,A^*\circ B)$，分块有余量时在访问前谓词过滤 |
| [greatest_common_domain](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algebra/greatest_common_domain.rs) | 每个因子的起点按两个前缀的最小公倍数对齐，终点落在两端各自同一叶内。证明剩余因子递减和输出可组合，再精确定义比较候选公共域的偏序并证明最大性 |
| [tensor](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/tensor/accessor.rs)、[paged](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/tensor/paged.rs#L79) | 对切片建模为有界存储和基址。分页成功时证明行数为请求数、剩余长度与页内余量三者的最小值，且物理行在界内。把 `Cell` 的共享可变状态和 `Ptr::from_raw` 的有效性、对齐、生命周期、别名作为独立义务 |
| [algorithm](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algorithm/reference.rs) | 先证参考实现，再证布局变换、线程与寄存器分配保持访问集合和必要顺序。依赖标量算子、内存和并发契约，单靠布局等式无法推出算法正确 |

### 5.4 用 COPY 和 GEMM 检验下层定理是否够用

以 [`copy`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algorithm/copy.rs) 为例，先给初始存储 $M$ 和最终存储 $M'$ 定义 $M'[D(i)]=M[S(i)]$，并要求未写位置不变。对源、目标共享内存的情况，需要证明读到的是预期版本。可以先约束两者不重叠、读取稳定、写入无额外副作用。随后分三步。

1. 证明 [`compatible_aliases`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/layout/alias.rs) 成功蕴含 $D(i)=D(j)\Rightarrow S(i)=S(j)$，分开证明步幅快速判断和逐对检查。这使目标去重具有明确语义。
2. 证明公共域划分覆盖原索引，`nullspace` 只删除同值写，置换与向量化保持剩余的读写对应关系和边界。
3. 证明最终状态与 [参考 COPY](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algorithm/reference.rs#L148) 一致。若移到多个线程执行，还需证明同步、可见性和无竞争。两个线程写同一个值本身不足以说明并发写合法。

对 [参考 GEMM](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algorithm/reference.rs#L15)，先证明每个 $(m,n,l)$ 按规定的 $k$ 顺序，读取 $A[m,k,l]$ 与 $B[n,k,l]$，以 $C[m,n,l]$ 为初值做折叠。[`UniversalFma`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/algorithm/atom/mma.rs#L168) 写的是 `a * b + c`。验证实数恒等式、验证实际浮点舍入顺序、验证硬件融合指令及误差界，需要不同的标量模型。第一阶段可让标量步骤保持抽象，只证每个元素和依赖顺序都正确。

## 6. 维护方式与本次实验记录

建议在[现有 CI](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/.github/workflows/ci.yml) 旁增加独立验证任务。先让下面三类失败可区分，再把稳定的模块设为合入条件。本次没有改动工作流。

| 检查 | 输入与通过条件 | 失败时先看哪里 |
| --- | --- | --- |
| 数学定理 | 固定 Lean 版本，检查全部入口及传递依赖的公理。禁止未完成证明，保留完整声明供审查 | 定义域、结论是否变弱，有无新增假设或占位证明 |
| 代码对应 | 从当前提交重新提取，记录编译器、目标、配置、公开入口、类型实参、可达函数与外部假设。逐个重新检查定理 | 函数是否遗漏，是否退化成外部假设，是否只发生了等价的控制流变化 |
| 边界和回归 | 同跑静态诊断、Debug、Release 和少量已知错误的变体。要求有效实例通过，错误变体触发预期失败 | 区分编译期拒绝、panic、算错值与工具失配 |

迁到 Charon 或结构化 MIR 时，保留 `spec`、`offset` 和关系定理。对同一内部函数并排运行两个后端，分别证明结果投影到这些规格。待结构化后端可以处理仓库实际的泛型常量和失败语义，再移除专用翻译器。任何含 `unsafe`、共享可变状态或外部算子的证明，在外部假设得到验证前都应标明条件。

### 实验记录

1. 从仓库源码、诊断测试、CuTe 定义和 Rust 运算规则提取契约，检查哪些输入有意义。先在 Lean 中尝试三个错误推论，分别由负除数、尾部单位维和跨模式进位推翻。
2. 将整数证明和布局证明分层，用 [Rust 对照例子](public.rs) 复现边界。新增的 [TODO](../../TODO.md) 记录了合并和 swizzle 两处需要收窄的文档承诺。
3. 从两种构建的原始 MIR 生成证明目标，接入两个公开动态入口和一个静态输出，改变守卫、修正、分支和输出值检查失败路径。完整证明经 Lean 检查及两种检查器重放。
4. 在隔离副本对比原 crate、仅更新特性名的副本、只含整数模块的副本。用 Charon 与 Aeneas 直接运行及 hax 默认配置复现提取结果，区分 Rust 类型检查失败和后端翻译失败。
5. 运行 `cargo fmt --all -- --check`、`rustfmt --edition 2024 --check verification/lean/public.rs` 和 `cargo test --locked --offline --tests`。33 组共 392 个 Rust 测试通过，另有验证脚本的 7 个例子在两种配置下各通过一次。此统计没有包含 doctest。

下一项最有价值的工作是让 [`IndexToCoordCarry`](https://github.com/KEVINtoto/noodle-cute/blob/dce348bd8bac2305ea5ec3623c9da96468019aea/src/shape/coord.rs#L319) 的一个具体实例与 5.2 中的前缀不变量直接对应。它能检验静态分派、末叶规则、无效输入和跨函数调用能否被同一条提取路径保留。

## 7. CUDA 内核中的 NoTe

[cuda-oxide 0.5.0 的验证机制与实测](cuda-oxide-0.5.0/README.md)跟踪了 `#[verify(...)]` 从宏、GPU MIR 到 Lean 的全过程。对一个静态步幅实例，内置安全验证接受逐元素读取和误读首元素两个版本。用上游固定的 Lean 4.33.1 分别[证明了正确版的下标等式](cuda-oxide-0.5.0/ExpectedIndex.lean#L26)和[错误版中可达的错误读取](cuda-oxide-0.5.0/WrongRead.lean#L57)。动态坐标的 `Layout::call` 在该版本仍遇到未建模的函数调用。
