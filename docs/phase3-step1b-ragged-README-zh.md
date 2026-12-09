# Inkling Phase 3 Step 1.3 v2：B=2/4 Ragged 零重建与精确成本决策

本分支仅准备代码与 CPU 单元测试，不启动远程作业。本地通过不能证明真实 CUDA Graph、KV/sconv 闭环一致性或端到端净加速；服务器运行还必须通过严格启动自检与逐 token 验收。

## 入口、配置与工作量

新阶段为 `phase3_step1b_ragged`。`configs/experiment.json` 与 `configs/loop_spec/phase3_step1b_ragged.json` 相同，继续沿用现有固定运行命令、Python 3.12 锁定环境和模型下载流程。远程空闲 PRO5000 上的已有入口为：

```bash
CONFIG_PATH=configs/loop_spec/phase3_step1b_ragged.json bash scripts/run_loop_spec.sh
```

不在 Mac 执行这个模型命令；GPU 可见性、检查与锁沿用原预约器。启动前确认配置中的 `inkling_trace_dir`、`p0a_summary_path` 和模型缓存可读。

阶段顺序为 `setup → train_probe → eval_modes → summarize`。只在 calib 无污染槽位上训练一次共享线性探针，然后启动 11 个隔离 worker，每个 worker 只加载一次 vLLM：

- 贪心：AR、静态 k=4、静态 k=7、Ragged k=4、Ragged k=4 cost_scale=1.25、Ragged k=7、Uniform k=4。
- Gumbel：静态 k=4 与 Ragged k=4，T=0.6，精确 Position-Fixed Gumbel 验证。
- 跨 tile 诊断：仅 B=4，静态 k=3 与 Ragged k=3，各 8 条问题、1 次重复、EOS/fixed 两口径；q_A=4、解码 T 上界为 16。该对照检验 tile 边界假设，不把 k 的变化单独当作硬件因果证明。

每个贪心模式使用相同 24 条 eval 问题（每域 8 条，按 math/code/text 交织）；分别跑 B=2、B=4，2 次重复，固定 128 token 与自然 EOS 两种口径。每个模式共 72 个 timed batch。Gumbel 快检取前 8 条，1 次重复，同样覆盖两个 B 与两种停止口径，每个模式 12 个 timed batch。所有计时 `logprobs=None`，每条请求 seed 为固定 prompt 索引对应的 `seed+17*i`，模式间、batch size 间保持一致。

## 安全填充与 metadata

Stage A 保持完整 `(B,q_A)` 图，q_A=5 或 8。探针对每个请求独立输出 keep_k，D2H 一次拷贝 `[sum(1+keep_k), keep_k...]`。Stage B 根据总有效 token 数向上取桶，避免由单个请求的最大保留长度支配全批。

填充从最后一条请求往前分配，每条最多补到 q_A。禁止把全部差额直接塞给已满的最后一条请求。例如 q_A=5、keep=(0,2,3,4) 时，真实长度 `(1,3,4,5)` 总和为 13，向上取 T=16；填充结果为 `(1,5,5,5)`，不是越界的 `(1,3,4,8)`。

启动时预计算全部 keep 向量的 CPU layout 表，放在一个 pinned buffer 中。每步查表后只传输一个小的 int32 metadata 包到预分配 GPU buffer；carry、positions、IDs、slot mappings 通过同一个 gather 索引压紧。重叠的 token/slot 输入先进入独立 scratch，避免原地 index_select 覆盖尚未读取的源。

填充槽的 input_ids 显式置 -1，其余 positions/slots/carry 仍来自真实 Stage-A 槽位。GPU seq_lens 每条减 `q_A-q_pad[b]`，qsl 为 q_pad 前缀和；sconv 的 seq_idx/query_start 逐 token 更新。采样使用完整一致的 logits_indices、expanded_idx_mapping、expanded_local_pos、cu_num_logits；若总草稿数大于 0，num_draft_tokens_per_req 始终是含零的数组，全批 q=1 时才为 None。

v2 不重建每步 attention metadata。若所有请求保留完整 q_A，在 graph_hook 内直接回放 full_stage_b_graphs，零压紧、零 H2D layout 传输、零执行状态替换。其余步骤只压紧、回放 Stage B、替换 InputBatch 与 hidden/aux，保留原生状态的 attn_metadata/slot_mappings 对象。即使 T 向上取到满桶，只要有任一被砍槽位，仍必须压紧并写 -1，不能误走满桶快路径。tiny GPU scratch 都预分配，CPU q_drop/draft 数组预缓存，CPU seq_lens 上界也用预分配 out buffer。回滚恒等式为 `q_A-q_pad + (q_pad-num_sampled) = q_A-num_sampled`；原生 post_update 实际通过 compact qsl 增加 `q_pad-num_rejected = num_sampled` 个 computed tokens，不会重复扣除 q_drop。

## 固定 vLLM 源码核对

按 vLLM commit `7cc0ac0135df0ec20c72bbc1819e8c8e8bcb9480` 源码核对：

- `gpu/input_batch.py:InputBatch.make_dummy` 会把 `T%B` 余数分配给最后几条请求，支持不能整除的 T。捕获 max_query_len 使用 `min(q_A,T-(B-1))`，覆盖桶内任意合法单请求长度。
- `gpu/cudagraph_utils.py:prepare_inputs_to_capture` 通过该 dummy 与 model_state.prepare_attn 构建 metadata；没有使用假定整除的自定义近似。任一桶构建失败都会带 B/T/max_q 明确报错，不会静默丢桶。
- `InklingSconvMetadataBuilder.build` 返回持久 seq_idx/query_start buffer 的视图，允许在回放前更新成真实 Ragged 内容。图捕获保留每桶 max_query_len 上界；每步只更新持久 qsl/seq_lens/sconv buffer，不重建 metadata。启动自检也走该零重建路径。
- 原生 RejectionSampler 按每条请求的 cu_num_logits 范围验证，num_rejected 取该范围长度减 num_sampled；支持一条 0-draft、另一条多 draft 的组合。-1 尾槽被强制拒绝。
- 真正的 Inkling2 类位于 `vllm.models.inkling2.speculator.Inkling2DSparkSpeculator`，不是通用 DSpark 类本身。它继承 DFlash 的 propose；该函数完全不读取传入的 target attn_metadata/slot_mappings 参数，而是从 InputBatch 和共享 BlockTables 构建自己的 draft metadata。后者读取每条请求自己的 query_start_loc，并按 num_rejected 截断有效 context。Inkling2.prepare_context_anchor 使用 `qsl_end-num_rejected-1` 选择 f_rnn 的最后有效行，支持异构长度。

## 启动自检与实时校准

每个 `(B,T)` 图捕获后，立即比较 Ragged Stage-B 与同一 Stage-A 的完整未剪枝 Stage-B：只取每条请求真正存活的 token，hidden 与全部 aux 最大差异必须恰好为 0。每桶测试两个边界布局，另含 `(0,3)`、`(0,0,1,3)`、`(0,1,2,3)` 等异构回归用例；任何差异（含 NaN）都会明确报出 B/T/keep/q_pad 后停止。

启动自检使用安全 padding fixture；真实请求的 Attention/KV 历史覆盖仍由生成逐 token 验收。v2 的自检不调用 metadata 重建，与新的真实解码路径一致。

Cold-L2 先运行两批不同真实问题的 untimed warmup，对每个 B 采集最多 4 次真实 Stage-A carry RMS，至少需要 2 次。随后为每个 token 独立生成按各 carry RMS 缩放的正态激活，覆盖 stack_0、prelude_partial、prelude_dests、bank 和全部 aux。相同 B/q_A 的不同 T 使用共同随机数和嵌套前缀，减少 T=16/20 比较中的无关路由波动。记录种子、真实 RMS、生成后的 RMS 与跨行方差；不把未测量的 expert union 数量或 HBM 归因写成事实。该标定仍使用 dummy attention metadata，测得的是匹配真实激活尺度的多样化路由代理曲线，不是真实长上下文 TPOT。

每个 B 独立测 Stage A 及所有 Stage-B 总 token 桶；每次回放前在计时间隔外清零 256 MiB，3 次预热、15 次计时。线性拟合只作诊断和显式 legacy policy 的参照；默认 exact_bucket_tpot 直接使用完整实测曲线：

`C(T)=draft_ms+stage_a_ms+sb(B)+cost_scale*(sb(T)-sb(B))`。

对任意非负且逐请求单调递减的 survival 矩阵，固定保留 m 个草稿时，最大的 m 个 survival 给出最大的期望提交 token 数。稳定降序排序使并列值保留同一请求早槽在前的顺序，因此精确前 m 个排名自动形成合法前缀。每个桶内补满容量不会增加该桶成本、也不会减小期望收益，所以只需对每个已捕获 T 评估 `C(T)/(B+top_(T-B)_survival_sum)`，即可覆盖所有 keep 向量的全局最优值。这对任意离散、非单调或有 kernel cliff 的成本表成立；不能用 `survival>=threshold` 重建结果，否则并列概率可能超出名额。实现用精确词典序 rank、前缀和与名额 mask，没有 GPU→CPU 决策同步。当前 B*k 最大为 28，用固定大小的两两比较计算 rank（最多 784 对，O((B*k)^2)），不调用 sort/argsort/CUB，也不加可能翻转相邻 float32 概率大小关系的 epsilon 偏移。并列时按原槽位编号排序，严格保留前缀合法性。GPU 动态下标统一用 index_select，绝不使用 tensor[0-d GPU tensor]；decide_buckets 中的 buffer 行号只来自静态 Python shape 整数。

这个精确性是相对于给定 survival 估计和指定成本公式，不等于对未建模的 CPU 调度/压紧成本或未知真实接受率精确。支持 cost_scale=1 与 1.25 两个 operating point；survival_threshold、per_request_bayes 和 marginal_batch_tpot 作为显式对照保留。Python policy 分支在捕获前确定，实时标定只更新被图引用的成本 buffer。Uniform k=4 使用相同 keep 决策与精确成本标定，只把每条请求扩为 max(keep)+1。

## 验收、输出与本地测试

固定与自然 EOS、B=2 与 B=4 都分别保存：Ragged k4 vs 静态 k4、Ragged k7 vs 静态 k7、各模式 vs AR 的 exact prompt/token parity；decode TPOT、吞吐及相对静态 k4/k7 的净增益；真实 `(B,T)` 桶计数与内部桶步数。任一目标 B 完全没有实际 Ragged 步会报错，不会把静态回退当成砍枝成绩。

mixed prefill/decode、EOS 后 B=1/3 尾批及不足 q_A 的尾步可安全回到原生图，旁路计数同时标记实际请求数与 descriptor 请求数，避免误认为完整 B=2/4 仍在静态运行。硬验收指标要求同宽度投机逐 token 100% 一致、内部桶确有执行，且同时正面击败静态 k4 和 k7；未通过也保留全部负结果。

`phase3_step1b_ragged_summary.json` 保存详细统计。完成前 stdout 还打印一行完整紧凑 JSON，包含两种 B、两种停止口径的所有模式延迟与增益、桶分布、逐桶 Cold-L2 中位数与拟合、启动每案例差异及所有 exact prompt/token parity，确保每个表格单元均进入运行日志。raw Cold-L2 15 次样本另存在详细 JSON。

本机沿用已授权的 CPU-only 测试环境，不安装或修改 conda：

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/torchcode/bin/python -m unittest tests.test_phase2_p0b tests.test_phase3_step1a tests.test_phase3_step1b_ragged -v
/opt/homebrew/Caskroom/miniconda/base/bin/python3 -m py_compile loop_spec/cli.py loop_spec/phase3/ragged_engine.py loop_spec/phase3/inkling_step1_ragged.py tests/test_phase3_step1a.py tests/test_phase3_step1b_ragged.py
```

单测对全部 4,810 种主实验布局检验非线性/非单调/并列成本的选择器最优性，并检验 gather、反向安全补齐、pad=-1、qsl/sconv、seq_lens 与回滚数学；还检验精确 Gumbel callable 的变长分支、满桶零拷贝与带 mask 满桶分流、真实 RMS 标定/多样化生成、metadata 对象保留顺序、配置及日志汇总。

自然 EOS 完全保留 Phase 1/Step 1A 的原生停止规则，不添加 stop_token_ids。每批显式保存实际 ignore_eos、finish_reason、stop_reason 和 token 长度；汇总记录 tokenizer.eos_token_id、<|im_end|> ID、停止原因计数与完整生成长度分布。如果 EOS/fixed 都达到 128，日志将能分辨原生停止未触发与参数传错，而不是推测原因。视图省略无量纲的 unit 属性，并把 probe_clean_auroc 加为 headline fallback。

CUDA capture 回归检查：CPU TorchDispatchMode 禁止策略调用标量回读、动态 advanced indexing、nonzero 或 sort/topk，覆盖 exact、legacy marginal、per-request Bayes、threshold 四个分支；测试还确认旧的 tensor[scalar_tensor] 写法确实会被拦截。该检查不能替代远程 CUDA capture 复验，但可阻止本次 cuStreamSynchronize 根因再次进入代码。
