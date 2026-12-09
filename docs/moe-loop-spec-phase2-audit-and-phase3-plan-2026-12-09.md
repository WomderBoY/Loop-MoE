# Looped MoE 投机解码：阶段性结论整理、第二阶段冷静审计与第三阶段攻坚计划

日期：2026-12-09

主要模型：Inkling-2-Mini（$R=3$，6P + 12×3 Core + 6C，128 选 8 NVFP4/MXFP8，含官方 DSpark 草稿头）  
深循环模型：IFM Ouro（$R=4$，28×4 Core，25 选 2 BF16）、IFM Huginn（$R=8$，8P + 12×8 Core + 8C，25 选 2 BF16）

> **文档分工与整理说明（解决原单文档臃肿问题）**：
> - **[自投机观察与实验设计（2026-12-05 / 12-08）](moe-loop-spec-observations-and-experiments-2026-12-05.md)**：作为**第一阶段立项归档**保留（完整保存 E1–E8 原始假设、Phase 1 实测复盘 §15、Phase 2 初始计划 §16 及 Phase 1 代码审计红线 §17，内容零删减）。
> - **本文档（2026-12-09）**：作为当前**主工作文档**，负责：（1）把 Phase 1 与 Phase 2 的全部实验结论精炼去水，区分“已立住 / 已证伪 / 半成品”；（2）如实记录 Phase 2 结果与代码中的 **4 项关键隐患与审计结论**（绝不报喜不报忧）；（3）给出聚焦落地的 **Phase 3 第一步与第二步执行方案**（第三步标准大规模评测与 Offload 扩展暂缓置后）。

---

## 1. Phase 1 & Phase 2 客观结论总盘点（去水精简版）

经过两阶段在 `pku_pro5000`（RTX PRO 5000 Blackwell 72GB）上的跨三模型实测，所有假设已清晰分化为以下三类：

### 1.1 ✅ 已立住的核心科学发现与系统机制

| 维度 | 核心事实与硬数据 | 物理与方法学意义 |
| --- | --- | --- |
| **物理瓶颈（H1 + Cold-L2 标定）** | 256 MiB Cold-L2 冲刷下，`T=8` 边际专家斜率：Inkling 轻层 `5.35–5.43 µs/专家`（比 Warm 高 `1.20×`），**重 Coda 层（`L20/L23`）高达 `8.89–8.91 µs/专家`（轻层的 `1.66×`）**；IFM Ouro/Huginn 为 `20.2–20.5 µs/专家`。Inkling 单步验证中 Stage A（Prelude + Loop 1）仅占 `31.9%` 时间，**Stage B（Loop 2/3 + 重 Coda）占 `68.1%`**。 | 证明单请求/小批解码确受 HBM 专家权重读取主导，且绝大部分代价集中在 Loop 1 之后的深层循环与重 Coda，为“Loop 1 后中途砍废枝”提供了坚实的物理空间。 |
| **机理突破：Loop-1 隐态线性可分流形（P0-A / P2）** | 严格剔除上游拒绝污染槽位（$1 \le j \le \min(k, \text{acc}+1)$）后，仅读取浅层 Loop 1（或 Huginn Loop 2）相邻隐状态对 $(h_{j-1}, h_j, h_j - h_{j-1})$ 的微秒级线性探针（无需 `lm_head`、无需路由 Hook），在留出集取得跨架构高判别力：<br>• **Inkling ($R=3$, Loop 1)**：Clean AUROC **`0.9277`** / Causal **`0.9614`**（纯隐态零挂钩部署版 `0.9155 / 0.9559`，耗时 `33.8 µs`）；<br>• **IFM Ouro ($R=4$, Loop 1)**：Clean **`0.9721`** / Causal **`0.9913`**（省剩余 75% 深度）；<br>• **IFM Huginn ($R=8$, Loop 1 / 2)**：Clean **`0.9352 / 0.9469`**，Causal **`0.9835 / 0.9868`**（省剩余 82% / 71% 深度）。 | 错误草稿在跑完第一轮核心循环后，已在隐状态残差流形上表现出强线性可分的“离流形偏移”，显著优于仅看草稿器置信度 `draft_prob_only`（Inkling Clean `0.8458`，Huginn `0.7371`）或仅看父节点特征（`0.8359`），甚至优于易过拟合的 60 万参数 MLP。 |
| **vLLM 两阶段分桶 CUDA Graph 与无损砍枝（P0-B1 / B3）** | 在 vLLM `0.35` 上将 `Inkling2LoopModel` 拆分为 `Stage A (q_A=8)` + 图内探针 + `Stage B (q_B ∈ {1,2,4,8})`，拆图数值误差 `parity_max_diff = 0.0`，分段同步总开销仅 `~70 µs/步`（`0.46%`）。在 48 条留出集 `B=1` 上，**相对官方未砍枝 `dspark_k7` 达到 `48/48` 请求、`6,144/6,144` token（100.0%）逐位一致**，且 7 个工作点（`cs ∈ [0.75, 1.60]`、`τ ∈ [0.05, 0.25]`）全部稳定击败 `dspark_k7`（`+2.09% ~ +3.10%`）与静态 `dspark_k4`（`+3.58%`），而同样拆图架构下的 `draft_prob_trunc` 净收益仅 `+0.07%`（与零无异）。 | 证明真机 FULL CUDA Graph 下“Loop-1 中途物理砍枝”工程可行、相对未砍枝基线完全无损，且性能增益确实来自 `h_loop1` 隐态探针而非静态缩短草稿或草稿概率阈值。 |
| **`T > 0` 随机采样无损定理与实机正反对照（§17.1 / P0-B2-Gumbel）** | `T=0.6` 实机对照直接验证了 §17.1 红线：vLLM 默认残差拒绝采样在数据相关中途砍枝下破坏输出分布（相对未砍枝仅 `22/48` 一致）；切换为 **Coupled Position-Fixed Gumbel-Max** 后，**砍枝方案与未砍枝 `dspark_k7_gumbel` 恢复 `48/48`（100.0%）逐 token 一致**，并实现 `+3.28%` 实机提速（`5.327` vs `5.507 ms/tok`）。 | 从理论与实机两端堵死了审稿人对“依赖内部隐状态剪枝会改变 `T > 0` 采样分布”的数学质疑。 |
| **深循环步宽对齐符号翻转与寄生自草稿规律（P2 / E8-1）** | • Huginn ($R=8$) 上，无剪枝时 `k=8 (sw=2)` 比 `k=7 (sw=1)` 多 `12.4%` 专家装载且更慢；叠加 Loop-2 砍枝后发生**符号翻转**，`k=8` 反而装载更少（`-3.5%`）、实机纯验证更快（`91.61` vs `98.77 ms/tok`）。<br>• 寄生自草稿（E8 Part 1）在 Ouro/Huginn 全部 8 组松弛度对比中证实 **`NoRen`（保留原路由权重、越界走残差）8/8 全面优于 `Renorm`**，且显著高于同池宽随机对照 `Shuffled Pool Control`（`+13.2 ~ +16.6 pp`）。 | 揭示了中途砍枝如何解锁深循环的阶段步宽对齐红利，以及上下文主干专家池存在真实的语义局部性（适合后续 Offload 扩展）。 |

### 1.2 ❌ 已证伪并果断关闭的探索分支（不再投入实验算力）

1. **在线步内候选词路由选词（E3 / E8 Part 2 $\to$ P1 完美 Oracle 止损关闭）**：
   - 即使假设拥有**零延迟、100% 预知未来全部层真实专家路由的完美 Oracle**，在 Cold-HBM/E1 标定下，三模型链式近并列重排与小树（`W=2..4`）的端到端净墙钟收益天花板全部 **`≤ +1.06%`**（Inkling 链式仅 `+0.43%`，小树 `W=4` 仅 `+1.06%` 且 95% CI 跨零 `[-0.32%, +2.09%]`）。原因在于草稿词接受率与专家重叠度弱相关，单个近并列词的路由差额不足整步耗时的 1%。**结论：永久关闭在线步内选词，仅保留 `L17` 跨轮路由转移矩阵修复（召回率 `14.1% -> 38.0%`）作为离线机理分析。**
2. **入场前熵刹车（Stage-1 Pre-Entry Adaptive Brake $\to$ P0-B1 实机证伪关闭）**：
   - 离线模型曾乐观估计 `+5.7%`，但实机 `pre_entry_brake_only` 反而比不刹车**变慢 `-4.74%`**（叠加砍枝的 `two_stage_full` 也比纯砍枝慢 `5.1%`）。原因在于 200K 大词表实时 `fp32` 熵同步本身有 `~0.15–0.20 ms/tok` 固定税，且入场前仅 `0.708` AUROC 的低精度预判一旦误刹会白白丢掉 `~2.5` 个可接受草稿——当已有 `0.956` AUROC 的 Loop-1 砍枝兜底时，直接放行进 Stage A 是严格占优策略。**结论：彻底移除 Stage-1 入口刹车及为其妥协的同步调度配置。**
3. **重度 Prelude+Coda 架构上的斜向 WaveFront（E6 Inkling）与验证前近似路由重算（E5）**：
   - Inkling 的 6 层 Prelude + 6 层重 Coda 无法跨轮折叠，斜向混跑还会拆碎主干核并行度；近似路由筛查后的精确重算税直接吃穿省下的专家带宽。**结论：维持关闭。**

### 1.3 ⚠️ 仅在受限口径成立、尚未完成端到端闭环的半成品

- **IFM Ouro ($R=4$) / Huginn ($R=8$) 的端到端加速**：目前仅在**扣除草稿耗时的“纯验证（verify-only）”口径**下，`Lockstep + Shed` 实机击败了 `Lockstep`（`+5.2% / +6.6%`）和普通 AR（`1.25× / 1.17×`）；一旦算上当前浅层自草稿耗时，总延迟比普通 AR 慢 `3～4` 倍。
- **Inkling `B >= 2` 的自适应中途砍枝**：当前 `B=2..16` 的 `two_stage_batch_aware` 实际上在 `B >= 2` 时退化成了静态 `DSpark k=4`，尚未在多请求并发批内跑通真正的异构长度探针砍枝。

---

## 2. Phase 2 冷静复盘：四大关键隐患与代码审计结论

为了把论文打磨得经得起最严苛的顶会审稿推敲，我们对 Phase 2 暴露出的不理想结果与实现细节进行了逐行代码与运行日志审计，确认以下 **4 个核心隐患** 必须在 Phase 3 优先解决：

### 2.1 【隐患一：深循环模型草稿器死结】IFM 浅层自草稿开销巨大，仅补 CUDA Graph 仍绝对无法超过 AR

- **实测暴雷数据**（`phase2_live_bench_ifm_{ouro,huginn}.json`，18 条请求，Eager PyTorch CUDA Event）：

  | 模型 | 普通 AR (`ms/tok`) | 普通投机验证 + 草稿 (`ms/tok`) | 其中：纯草稿 / 纯验证 (`ms/tok`) | WaveFront + 中途裁剪 + 草稿 (`ms/tok`) | 每步平均提交 token (`1 + acc`) |
  | --- | ---: | ---: | :---: | ---: | ---: |
  | **IFM Ouro ($R=4$)** | **85.77** | 334.56 (`0.26×`) | **262.20** / 72.36 | 362.78 (`0.24×`) | `1.634` (`acc ≈ 0.63`) |
  | **IFM Huginn ($R=8$, `k=7`)** | **86.14** | 259.14 (`0.33×`) | **180.64** / 78.50 | 281.18 (`0.31×`) | `1.502` (`acc ≈ 0.50`) |

- **根因算术审计（为什么只加 CUDA Graph 救不回来）**：
  1. Ouro 与 Huginn 预训练时**仅在末轮 Loop 施加语言建模 Loss**，浅层 Loop 不具备校准的词表读出能力，官方也无配套轻量草稿模型。
  2. `ifm_phase1.py:draft_shallow_rollout` 采用 `draft_loops=3` 串行自回归生成 `k=7` 个草稿词：Ouro 每步草稿需串行执行 `7 × (3 × 28) = 588` 次 MoE 层访问（是普通 AR 生成 1 个词 `112` 次访问的 **`5.25×`**）；Huginn 每步草稿需串行执行 `7 × (8 + 3×12 + 8) = 364` 次层访问（是普通 AR `112` 次的 **`3.25×`**），换回的接受长度却仅 `0.50 ~ 0.63` 个词。
  3. **硬算术结论**：即便补齐理想 CUDA Graph 将 112 层 AR 从 Eager 的 `86 ms/tok` 压至 Cold-L2 物理极限 `~24.3 ms/tok`，串行跑 7 步 84 层的浅层草稿仍至少耗时 `7 × (84/112) × 24.3 ≈ 127 ms`，加上验证 `~20 ms`，除以每步提交 `1.63` 词，端到端仍需 **`~90 ms/tok`（比 AR 慢近 4 倍）**。
- **审计裁决**：在 IFM 上绝不能继续沿用多轮浅层主干滚动自草稿；若要在论文中呈现令人信服的深循环模型端到端加速，**必须将草稿单步延迟压至 `< 2.5 ms` 且提升接受率**（即冻结 IFM 主干蒸馏一个极轻量 1～2 层 Dense 草稿头，并辅以零训练 N-gram/后缀检索草稿器作为无参数对照）。

### 2.2 【隐患二：基线对齐漏洞】为什么“未砍枝 DSpark vs AR”只有 `38/48`（贪心 `39/48`）？——纠正原报告归因并定位评测脚本 Bug

- **异常现象**：在 Phase 2 中，`我们的中途砍枝方案 vs 未砍枝 DSpark` 在贪心（P0-B1）和 `T=0.6` Gumbel（P0-B2-Gumbel）下均为 **`48/48`（100.0%）完全一致**；但 **`未砍枝 DSpark vs AR` 却只有 `39/48`（贪心 `81.25%`）和 `38/48`（`T=0.6` `79.17%`）**，且 Phase 2 中 `ar_greedy` 的延迟为 `9.517 ms/tok`（比 Phase 1 E1 的 `8.868 ms/tok` 慢了 `7.3%`）。
- **推翻原报告的不准确脚注**：Phase 2 报告曾将其归咎于“解码期 `q=8` GEMM 与 `q=1` GEMV 的 `bf16` 浮点归约近并列差异”。**经交叉核对，该解释不成立**：
  1. 在 Phase 1 `inkling_e1.py`（`e1_summary.json`）中，同一台机器、同一套权重与提示集下，`dspark_k7`、`k4`、`k2`、`k1` 与 `ar` 的整句一致率全部是 **`96/96`（`1.000` = 100.00%）**！
  2. 在 Phase 2 `p0b1_summary.json` 中，解码期使用不同 query 长度的 **6 个投机变体**——`dspark_k7`（`q=8`）、`dspark_k4`（`q=5`）、`pre_entry_brake_only`（16.3% 步跑 `q=1`、83.7% 步跑 `q=8`）、`mid_loop_shedding_only` / `draft_prob_trunc` / `two_stage_full`（混合跑 `q_B ∈ {1,2,4,8}`）——**互相之间 `6,144/6,144` 个 token 100.00% 一字不差**！这直接证明解码期 `q=1, 2, 4, 5, 8` 并非导致 `9/48` 分叉的原因。
- **代码与日志定位的真正根因（`loop_spec/phase2/inkling_two_stage_engine.py:1533-1551, 1649` 及运行日志 `0411bce2`）**：
  1. **漏传显式统一的 `cudagraph_capture_sizes` 导致 Prefill 路径不对称（主因）**：
     - Phase 1 `inkling_e1.py:92-111` 向 `ar` 和所有 `dspark_*` 显式传入了相同的 `compilation_config={"cudagraph_capture_sizes": [1, 2, ..., 64, 80, 96, 128, 160, 256]}`，两边 Prefill 走完全一致的 Padding 分桶 `PIECEWISE` 图。
     - Phase 2 `inkling_two_stage_engine.py` 漏传了该项！运行日志 `0411bce2` 显示：所有带 `speculative_config` 的 worker（1～6 号）自动将 `prefill_cudagraph_capture_token_sizes` 扩至 **`[1, 2, ..., 32, 40, 48, ..., 288]`**（提示词被 Pad 到 8 的倍数跑图）；唯独不带 `speculative_config` 的 7 号 worker（`ar_greedy` / `ar_gumbel`）默认只捕获到 **`[1, 2, 4, 8, 16, 24, 32]`**！导致所有长度 `> 32` 的提示词在 `ar` 下退回无 Padding 的 Eager Prefill（并在推理期首次触发 `_expert_gemm`、`_mxfp8_gemm`、`_attn_res_kernel` 等 6 个 Triton 核 JIT 编译），在 Step 0 Prefill 写入的初始 KV / `sconv` 状态上产生 `~1e-3` 尾差。
  2. **三项叠加的不当 `LLM(...)` / `SamplingParams` 参数**：
     - `enable_chunked_prefill=False`（第 1539 行）：vLLM 在日志 `arg_utils.py:3125` 明确打印警告 *`This model does not officially support disabling chunked prefill. Disabling this manually may cause the engine to crash or produce incorrect outputs.`*
     - `ignore_eos=True`（第 1649 行）：强迫模型在输出 `<|im_end|>` 终止符后继续硬生成满 128 token，终止符后的平坦垃圾续写区极易将 Prefill 的微小浮点尾差放大为 argmax 翻转。
     - `async_scheduling=False`（第 1540 行）：原本只为配合 `Pre-Entry Brake` 同步生效而关闭，却**人为将原生 `ar_greedy` 从 `8.868 ms/tok` 拖慢至 `9.517 ms/tok`（`+7.3%`）**，使报告中相对 AR 的加速比（`1.880×` vs 真实最快 AR 基线下的 `1.752×`）偏乐观。
- **审计裁决**：我们的两阶段砍枝引擎自身实现无误（相对同配置的官方 `dspark_k7` 100.0% 逐位无损），但**评测框架必须立即修复上述 4 项基线配置**，在最快原生 AR（`~8.87 ms/tok`）与统一 Prefill 图配置下重新验明 `Ours == 未砍枝 DSpark == 原生 AR` 的三方一致性。

### 2.3 【隐患三：多批自适应退化】`B=2..16` 下“当前自适应方案”实为静态 `DSpark k=4` 切换，且矩形分桶存在批内“木桶效应”

- **实测暴雷数据**（`p0b2_summary.json`，每提交 token 平均解码耗时 `decode_ms_per_committed_tok`，单位 `ms/tok`，数值越小越快）：

  | Batch (`B`) | `DSpark k=7` (`ms/tok`) | `DSpark k=4` (`ms/tok`) | 当前自适应方案 `two_stage_batch_aware` (`ms/tok`) | 审计真相 |
  | ---: | ---: | ---: | ---: | --- |
  | **1** | 4.382 | 4.578 | **4.166** | 真正执行了 Loop-1 探针中途砍枝（赢 `k=7` `+5.2%`、赢 `k=4` `+9.9%`） |
  | **2** | 4.955 | **4.545** | 4.553 | 未跑砍枝，静态退化为 `k=4`（与 `DSpark k=4` 持平/略慢 `0.2%`） |
  | **4** | 2.626 | 2.649 | **2.522** | 满批步实为静态 `k=4`；微小差异仅来自尾步剩单请求时回落 `(1,8)` 砍枝及波动 |
  | **8** | 1.674 | 1.613 | **1.609** | 未跑砍枝，静态退化为 `k=4`（与 `DSpark k=4` 实质相同，仅相差 `0.2%`） |
  | **16** | 1.111 | **1.019** | 1.030 | 未跑砍枝，静态退化为 `k=4`（比原生 `DSpark k=4` 略慢 `1.1%`） |

- **代码审计真相（`inkling_two_stage_engine.py:1526-1530, 1603-1607, 1350-1372`）**：
  1. 在 `two_stage_batch_aware` 模式下，第 1604 行硬编码了 `shed_capture_bs = (1,)`（**只为 `B=1` 捕获了 Stage-A / Stage-B 两阶段 CUDA Graph**），同时第 1527 行设置 `num_speculative_tokens_per_batch_size = [[1, 1, 7], [2, 16, 4], ...]`。
  2. 因此，只要当前并发请求数 `B >= 2`，`key = (B, 5)` 不在 `ctrl.stage_a_graphs` 中，代码直接走第 1372 行 `orig_run_fullgraph(desc)`——**100% 等价于跑原生未砍枝的 `DSpark k=4`（零探针调用、零中途砍枝）**！这也是 `p0b2_summary.json` 中 `bucket_counts` 总步数仅 `414` 步（恰好只有 `B=1` 阶段步数）的原因。
  3. **为什么当时没有在 `B >= 2` 开矩形分桶砍枝？** 因为第 222 行定义的矩形批分桶 `q_b_scalar = keep_k.max() + 1` 存在严重的**“批内木桶效应（Straggler Effect）”**：在统一矩形 `(B, q_B)` 图下，只要批内**任意 1 条**请求（例如一条代码或数学请求）预测需要保留全部 7 个草稿，整个 Batch 的所有其他请求就必须全部填充陪跑 `q_B = 8`，探针在其他请求上识别出的废草稿完全省不下计算与带宽！
- **审计裁决**：绝不能在论文中将 `B=2..16` 静态切 `k=4` 的结果包装成“Loop-1 探针自适应砍枝在全批大小生效”。对于小批场景（`B=2, 4`，专家并集尚未完全饱和），必须改用**按批内保留总有效 token 数 $T_B = \sum_{b=1}^B (1 + \text{keep\_k}_b)$ 分桶的 Ragged 扁平化紧凑 Stage-B 图**消除木桶效应，正面检验能否击败静态 `DSpark k=4`；对于大批场景（`B >= 8`，专家并集已近饱和），应诚实界定为静态小草稿/AR 占优区。

### 2.4 【隐患四：浅循环赢面偏薄与硬件/浮点边界】Inkling `B=1` 仅 `+3%` 净赢面及 IFM 跨形状 `bf16` 归约差异

1. **Inkling `B=1` 净赢面偏薄（整体 `+2.86% ~ +3.28%`，其中 Math `+0.8%~+2.3%`、Code `+2.3%`、Text `+4.6%~+5.4%`）**：
   - 物理上 Inkling 仅 $R=3$ 轮循环，且当前 Stage B 仅有 `{1, 2, 4, 8}` 四个粗桶：当探针决定保留 `keep_k=2`（`q=3`）时被迫进 `q_B=4`，决定保留 `keep_k=4, 5`（`q=5, 6`）时被迫进 `q_B=8`，白白吃掉了大量中间档位的剪枝收益；此外 `_build_compact_input_batch` 中逐张量 Python 切片拷贝仍有优化空间。
2. **IFM Eager WaveFront 核发射墙与 `bf16` 批大小非不变性**：
   - 斜向 WaveFront 在无融合多轮 Attention + CUDA Graph 的 Eager PyTorch 下将单步拆为 `R+k-1` 次串行发射，纯验证反而比 Lockstep 慢约 `2×`；
   - IFM 的 Sync-Free Triton MoE 在 `N=1`（AR）与 `N=8`（并行验证）下存在 `bf16` 累加归约顺序差异，导致**即便未砍枝的 `lockstep_live` 相对 `ar_live` 在贪心下整句一致率也只有 Ouro `61.1%`（11/18）、Huginn `33.3%~50.0%`**。因此评测 IFM 无损性时，必须同时报告 **`Shedding vs Unpruned Lockstep`（同草稿同引擎下的剪枝无损率）** 与 **`vs AR`（并行验证浮点尾差）**。

---

## 3. 第三阶段（Phase 3）聚焦执行计划：先做第一步与第二步

依据“先排雷立信、再攻克深循环端到端闭环”的原则，当前集中精力推进 **第一步** 与 **第二步**；**第三步**（标准大规模 Benchmark 准确率评测与 Offload 寄生自草稿系统落地）暂缓置后，待前两步核心指标验收达标后再启动。

---

### 第一步（排雷与深挖主模型 Inkling）：基线三方对齐、细粒度 `q_B` 分桶与 `B=2..4` Ragged 扁平化砍枝

**目标**：彻底修干净 `DSpark vs AR` 的 `38/48` 基线漏洞与 `async_scheduling=False` 拖慢问题；通过细粒度 `q_B` 桶和零冗余切片把 `B=1` 净赢面继续推高；用 Ragged 总 Token 分桶在 `B=2, 4` 上真正靠探针正面击败静态 `DSpark k=4` 和 `k=7`。

#### 1.1 修复评测基线与三方严格对齐（必过红线）
1. **统一 Prefill 与 Decode 图捕获表**：在 `inkling_two_stage_engine.py` 中，对 `ar`、`dspark_k7`、`dspark_k4` 与 `mid_loop_shedding` **显式传入完全一致的 `compilation_config={"cudagraph_capture_sizes": ...}`**（覆盖 `[1..288]` 的全部 8 倍数 Prefill 分桶与目标 Decode 分桶），消除 `ar` 在 `prompt_len > 32` 时退回无 Padding Eager Prefill 的不对称。
2. **移除已废弃的入口刹车妥协项**：彻底删去 `Pre-Entry Brake` 分支，恢复 vLLM 官方默认支持的 **`enable_chunked_prefill=True`** 与 **`async_scheduling=True`**，消除 `arg_utils.py:3125` 警告，让 `ar` 基线回到最快的原生 **`~8.87 ms/tok`**（严禁在被拖慢到 `9.52 ms/tok` 的 AR 上虚报加速比）。
3. **双停止口径配对验收**：同时评测 `ignore_eos=False`（自然生成至 `<|im_end|>`，贴近真实用户请求）与 `ignore_eos=True`（定长 128/256 token 压力测试），在 `T=0` 与 `T=0.6`（Position-Fixed Gumbel-Max）下同时核验：
   - `Ours vs 未砍枝 DSpark` 一致率（要求维持 **`100.0%` 逐位一致**）；
   - `未砍枝 DSpark vs 原生 AR` 及 `Ours vs 原生 AR` 一致率（预期在自然 EOS 与对齐 Prefill 图后恢复至 Phase 1 E1 的 **`100%` 或近 `100%`**，若有极个别残余分叉必须逐条定位分叉位置与 top-1/top-2 logit margin）。

#### 1.2 `B=1` 细粒度 Stage-B 分桶与上下文长度扩展
1. **扩充 Stage-B 桶至全关键档位**：将 `STAGE_B_KEEP_BUCKETS` 从 `(0, 1, 3, 7)`（即 `q_B ∈ {1, 2, 4, 8}`）细化为 **`(0, 1, 2, 3, 4, 5, 7)`（即 `q_B ∈ {1, 2, 3, 4, 5, 6, 8}`）**：
   - 仅新增 `q_B ∈ {3, 5, 6}` 三张单请求 Stage-B 小图（显存开销 `< 0.1 GiB`）；
   - 同步更新 `ZeroOverheadLoop1Probe.decide_buckets` 中的 `bucket_keep_k` 与 Cold-L2 实测校准的 7 档 `bucket_step_cost_ms`，使 Bayes 最优期望 TPOT 决策能够精确落在 `keep_k = 2, 4, 5` 而不再被迫向上取整。
2. **精简 Stage-A $\to$ Stage-B 切片开销**：将 `_build_compact_input_batch` 中对 `stack_0`、`prelude_partial`、`prelude_dests`、`bank`、`aux_a` 的多次 Python 循环切片整合为预分配索引拷贝（`B=1` 时前缀 `[0 : q_B]` 在内存上本来就是连续前缀！**`B=1` 下甚至无需拷贝到 `_sb_*` 缓冲，直接将 `Stage-B (1, q_B)` 图绑定到 `_carry_*[:q_B]` 即可实现零激活拷贝！**）。
3. **补充上下文长度敏感度（`L ∈ {256, 1024, 2048, 4096}`）**：检验随着 KV 上下文变长（Paged Attention 访存比重上升，Stage B 中 30 次层访问同样省去废草稿 Attention 读开销），`B=1` 相对 `dspark_k7` 的净提速变化。

#### 1.3 攻克 `B=2, 4`：批内异构长度扁平化 Stage-B 图（Ragged Token-Bucket Compaction）
1. **核心设计（彻底消除 `max_b(keep_k)` 木桶效应）**：
   - 对小并发批 `B ∈ {2, 4}`，测试两种起始提案宽度 $q_A \in \{5\ (k=4),\ 8\ (k=7)\}$：
     - **Stage A** 仍跑整齐的 `(B, q_A)` FULL CUDA Graph，图内 `ZeroOverheadLoop1Probe` 独立算出每条请求各自的最优保留草稿数 `keep_k[0 .. B-1]`（对应每请求有效长度 $q_b = 1 + \text{keep\_k}[b] \in [1, q_A]$）。
     - **Stage B 改为按 `(B, T_B)`（固定请求数 `B`、总有效 token 数桶 $T_B$）捕获 FULL CUDA Graph**！其中 $T_{\text{active}} = \sum_{b=0}^{B-1} q_b$，向上取整到最近的紧凑总 token 桶 $T_B$：
       - `B = 2`：$T_B \in \{2, 3, 4, 5, 6, 8, 10, 12, 16\}$（当 $q_A=5$ 时仅需 $\{2, 3, 4, 5, 6, 8, 10\}$ 共 7 张小图）；
       - `B = 4`：$T_B \in \{4, 6, 8, 10, 12, 16, 20, 24, 32\}$（当 $q_A=5$ 时仅需 $\{4, 6, 8, 10, 12, 16, 20\}$ 共 7 张小图）。
   - **异构元数据精确构造（严格遵守 §17.4 四项状态不变量）**：
     - 若 $T_{\text{active}} < T_B$，仅将差额 $\Delta = T_B - T_{\text{active}}$ 个填充槽位追加在**最后一条请求（$b = B-1$）末尾**（即 $q'_{B-1} = q_{B-1} + \Delta$），并将其 `input_ids` 设为 `-1`（确保 `RejectionSampler` 100% 强制拒绝并由 `post_update` 自动回滚其 KV 与 `sconv` 状态）；
     - 用单个预计算的 1D 收集索引 `gather_idx [T_B]` 一次性把 `_carry_*`、`positions`、`input_ids`、`slot_mappings` 压紧到 `[T_B]`，并按真实异构长度 `[q_0, q_1, ..., q'_{B-1}]` 原地更新 `query_start_loc`（前缀和）、`seq_lens`（每请求各自减去被砍草稿数 `q_A - q_b`）、`expanded_idx_mapping`、`expanded_local_pos` 以及 `InklingSconvMetadataBuilder` 的 `seq_idx_buffer[:T_B]` 和 `query_start_buffer[:T_B]`！
     - **关键优势**：vLLM 的 FlashAttention 变长 `query_start_loc`、Triton MoE token 路由核与 `INKLING_SCONV_SWA` 卷积核在静态 `T_B` 图内**全部天然支持动态读取设备侧 `query_start_loc` / `seq_lens` / `seq_idx_buffer` 张量内容**！因此只要 `(B, T_B)` 形状固定，图内各请求的实际长度 `[q_0, ..., q'_{B-1}]` 每步任意变化都无需重捕获 CUDA Graph！
2. **硬验收标准**：
   - 在 `B=2` 和 `B=4` 上，Ragged 扁平化砍枝必须实现与未砍枝基线 **100.0% 逐位一致**，且实机吞吐/延迟**同时正面击败静态 `DSpark k=7` 和静态 `DSpark k=4`**（特别重点验证 **`q_A=5 (k=4) + Loop-1 Ragged Shedding` vs 原生 `DSpark k=4`**，直接把 `B=2, 4` 从“退化持平”变成真正在线加速！）。

---

### 第二步（攻坚深循环模型 IFM Ouro $R=4$ / Huginn $R=8$）：轻量草稿头 + 分桶 CUDA Graph 端到端闭环

**目标**：彻底解决图 1 中 IFM `180~278 ms/tok` 的草稿器死结与 Eager 发射开销，让 $R=4$ 和 $R=8$ 的深循环 Looped MoE 真正跑出**大幅超越普通 AR 和普通未砍枝投机解码的端到端墙钟加速**，撑起论文的上限。

#### 2.1 替换慢速浅层自草稿：冻结主干蒸馏极轻量 Dense 草稿头（+ 零训练 N-gram 对照）
1. **主力方案：Frozen-Backbone Lightweight Draft Head（对齐 DSpark / EAGLE-2 极简架构）**
   - **完全冻结 Ouro / Huginn 主模型全部参数**（主模型行为与分布 100% 不变）；
   - **极简快速草稿头结构**：
     - 输入：主模型末轮归一化隐状态 $h_{\text{final}, t} \in \mathbb{R}^D$ 与当前已采样/已草拟词的冻结词嵌入 $e(y_t) \in \mathbb{R}^D$，经线性融合层 `fc_fuse(2D -> D)`；
     - 主体：**1 层（对照 2 层）标准因果 Dense Transformer 解码层**（无 MoE 路由、无多轮循环，维护极小的单层草稿 KV Cache）；
     - 输出：**直接共享复用主模型已冻结的 `lm_head` 权重矩阵**（零词表参数膨胀，天然对齐输出空间）；
     - 参数量与延迟预算：单层草稿头新增可训练参数仅 `~35M–50M`（BF16 仅 `~70–100 MB`），在单张 CUDA Graph 内串行自回归生成 `k=7/8` 个草稿词的总耗时预算 **`< 1.5 ~ 2.5 ms/步`**（相比当前 `180–278 ms/tok` 降低 **两个数量级**）。
   - **严格防数据泄漏的蒸馏训练协议**：
     - **训练语料物理隔离**：仅从公开训练集（如 GSM8K `train` split、MBPP `train` split、Dolly/ShareGPT 非评测子集）抽取主模型自生成或前向教师轨迹 `(h_final, target_logits / top-K teacher logprobs)`，与现有 `prompts_expanded.jsonl`（全部来自 `test` split / 留出集）及后续所有测试集做**精确字符串 + n-gram 去重校验，确保 0% 重叠**；
     - **损失函数**：前向 KL 蒸馏损失 + Top-1 交叉熵联合训练（类似 EAGLE，支持多步自回归特征展开训练 `3~5` 步以抗暴露偏差），在单张空闲 `pku_pro5000` 或 `pku_A800` 上控制在 **2～4 小时内**完成训练；
     - **草稿器独立验收线**：进入系统测速前，先在留出集验收草稿质量——要求 `k=7` 平均接受长度 **`acc_len >= 1.8 ~ 2.5` tokens**（比原 3-loop 浅层自草稿的 `0.50~0.63` 提升 `3~4×`），且单步草稿 CUDA Graph 耗时 **`<= 2.5 ms`**。
2. **零训练补充基线：Prompt-Lookup / N-gram 后缀草稿器**
   - 同步提供零额外参数的上下文/历史 N-gram 匹配草稿器（CPU/GPU 查表耗时 `< 0.1 ms`），用于在代码/数学多步推导任务上展示：**即便在完全不训练任何草稿权重的条件下，只要草稿器本身廉价，我们的 Loop-1/2 Mid-Loop Shedding 同样能带来端到端净加速**。

#### 2.2 构建 IFM 两阶段分桶 CUDA Graph 推理引擎（优先打通 `Lockstep + Shedding`，客观评估 `WaveFront`）
1. **静态 KV 缓冲与全图捕获基础（消除 Eager `86 ms/tok` 发射墙）**：
   - 将 `FastIFMPhase2Engine` 的动态列表 `cat` KV Cache 升级为**预分配静态容量 KV Cache 缓冲 `[max_seq_len, ...]`**（通过设备侧张量 `cache_position` / `attn_mask` 原地写入与回滚，零动态内存分配、零 `.item()` / `.tolist()` 同步），同时用单张 FULL CUDA Graph 捕获：
     - **原生 `AR (q=1)` 图**（验收单步延迟从 Eager `86 ms` 降至接近物理标定的 `~22–28 ms/tok`）；
     - **草稿头 `Draft-k` 图**（`k=7`，Huginn 同时支持 `k=8`）；
     - **未砍枝 `Lockstep (q=1+k)` 单体图**；
     - **两阶段 `Lockstep + Mid-Loop Shedding` 分桶图**：
       - **Ouro ($R=4$)**：`Stage A` = Loop 1（`visits 0..27`，`q_A = 8`）+ 图内 Coda-Bypass 线性探针 $\to$ 4 字节 pinned 同步 `q_B` $\to$ `Stage B` = Loop 2..4（`visits 28..111`，分桶 **`q_B ∈ {1, 2, 3, 4, 6, 8}`**）；
       - **Huginn ($R=8$)**：`Stage A` = Prelude + Loop 1..2（或 Loop 1，可对比 `cut_loop ∈ {1, 2}`，`q_A ∈ {8, 9}`）+ 图内线性探针 $\to$ `Stage B` = 剩余 6～7 轮 Core + Coda（分桶 **`q_B ∈ {1, 2, 3, 4, 6, 8, 9}`**，同步在真机 CUDA Graph 下复现 `k=7 (sw=1)` vs `k=8 (sw=2)` 的步宽对齐翻转！）。
2. **关于斜向 `WaveFront + Shedding` 的冷静工程处理**：
   - 若稳态对角波前步（每轮活跃槽位数分桶固定）能低成本封装为静态 CUDA Graph，则加入同台真机 CUDA Graph 对比；
   - 若斜向波前因每轮切片重排与分步 KV 索引导致 CUDA Graph 后仍慢于 `Lockstep + Shedding`，**绝不强行凑数，而是将其作为核心系统发现如实写入论文**——即证明在真实 GPU 算子与 CUDA Graph 执行模型下，*“横向 `Lockstep` + Loop-1/2 分桶中途砍枝”既保留了批内算子融合度，又砍掉了 40%+ 的深层废草稿专家装载，在端到端墙钟上严格支配斜向 WaveFront*。
3. **硬验收标准与端到端真加速目标**：
   - **禁止只报 `pure_verify_ms_per_tok`**：所有主表必须报告包含“草稿头前向 + Stage A + 探针同步 + Stage B + 采样验证 + KV 回滚”在内的**真实端到端解码延迟 `total_decode_ms_per_tok`（单遍 CUDA Event 计时）**；
   - **目标胜率**：在 Ouro ($R=4$) 与 Huginn ($R=8$) 上，`轻量草稿头 + Lockstep + Mid-Loop Shedding` 必须**端到端显著大幅击败普通 CUDA-Graph AR（目标 `>= 1.5× ~ 2.0×`）**，且**相对同一轻量草稿头下的未砍枝 `Lockstep` 取得显著高于浅循环 Inkling 的净提速（目标 `+8% ~ +18%`）**，形成 *“循环越深（$R=3 \to 4 \to 8$），中途砍废枝救回的深层专家带宽与端到端净收益越大”* 的完整跨架构证据链；
   - **无损性双账本**：在 `T=0` 和 `T=0.6`（Position-Fixed Gumbel-Max）下，完整报告 `Shedding vs Unpruned Lockstep` 的一致率以及 `vs AR` 的浮点尾差统计。

---

### 第三步（当前暂缓置后，待前两步验收通过后再启动）

> *按当前推进节奏，以下工作明确留到第一步与第二步的端到端延迟和一致性全部打铁后再展开：*
> 1. **标准下游基准全量准确率与长生成评测**：在 GSM8K、HumanEval / MBPP、MT-Bench 全量测试集（正常 `ignore_eos=False`）上同时报告端到端 TPOT 与任务准确率（Exact Match / Pass@1 / Judge Score），彻底打消对 `bf16/fp4` 微小浮点尾差的顾虑。
> 2. **显存受限 / PCIe Expert-Offload 场景下的寄生自草稿（`NoRen`, $\delta_b = 1..2$）系统闭环**：将 Phase 2 已验证的 `34%–48%` 草稿期独特专家削减落地到真实 CPU-GPU 专家驻留/传输引擎中，形成场景扩展章节。

---

## 4. 代码开发前的自检清单（Checklist）

在后续动手写 Phase 3 代码并上服务器（`pku_pro5000` 或 `pku_A800` 空闲卡）跑实验前，逐条核对以下 6 条硬约束：

- [ ] **Inkling 基线配置**：`ar` 与所有 `dspark` / `shedding` 模式是否显式共享同一份 `cudagraph_capture_sizes`？是否已去掉 `enable_chunked_prefill=False` 和 `async_scheduling=False`？原生 `ar` 是否已恢复至 `~8.87 ms/tok`？
- [ ] **Inkling 三方一致性**：自然 EOS（`ignore_eos=False`）与定长（`ignore_eos=True`）下，`Ours vs DSpark` 是否 100.0% 逐位一致？`DSpark vs AR` 是否已消除 `38/48` 的 Prefill 不对称分叉？
- [ ] **`B=2, 4` 真探针生效校验**：`bucket_counts` 是否在 `B=2, 4` 运行期间真实递增（拒绝任何落回静态 `k=4` 的假自适应）？填充尾部槽位是否显式写入 `input_ids = -1` 并验证 `sconv` / KV 回滚零污染？
- [ ] **IFM 草稿头零泄漏**：蒸馏草稿头的训练样本是否与评测提示集 100% 物理隔离并留存哈希校验记录？
- [ ] **IFM 端到端全账本计时**：IFM 所有对比是否在预分配静态 KV + CUDA Graph 下使用单遍 CUDA Event 测量**含草稿生成在内**的 `total_decode_ms_per_tok`（严禁只拿 `verify-only` 充当端到端加速）？
- [ ] **共享服务器规范**：上机前是否先执行 `nvidia-smi` 检查计算进程与显存，严格避开他人已占用显卡，并在网络受限时使用镜像源？
