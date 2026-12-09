# Inkling Phase 3 Step 1.3：B=2/4 Ragged Token-Bucket

本分支仅准备代码与 CPU 单元测试，不启动远程作业。本地通过不能证明真实 CUDA Graph、KV/sconv 闭环一致性或端到端净加速；服务器运行还必须通过严格启动自检与逐 token 验收。

## 入口、配置与工作量

新阶段为 `phase3_step1b_ragged`。`configs/experiment.json` 与 `configs/loop_spec/phase3_step1b_ragged.json` 相同，继续沿用现有固定运行命令、Python 3.12 锁定环境和模型下载流程。远程空闲 PRO5000 上的已有入口为：

```bash
CONFIG_PATH=configs/loop_spec/phase3_step1b_ragged.json bash scripts/run_loop_spec.sh
```

不在 Mac 执行这个模型命令；GPU 可见性、检查与锁沿用原预约器。启动前确认配置中的 `inkling_trace_dir`、`p0a_summary_path` 和模型缓存可读。

阶段顺序为 `setup → train_probe → eval_modes → summarize`。只在 calib 无污染槽位上训练一次共享线性探针，然后启动 8 个隔离 worker，每个 worker 只加载一次 vLLM：

- 贪心：AR、静态 k=4、静态 k=7、Ragged k=4、Ragged k=7、Uniform k=4。
- Gumbel：静态 k=4 与 Ragged k=4，T=0.6，精确 Position-Fixed Gumbel 验证。

每个贪心模式使用相同 24 条 eval 问题（每域 8 条，按 math/code/text 交织）；分别跑 B=2、B=4，2 次重复，固定 128 token 与自然 EOS 两种口径。每个模式共 72 个 timed batch。Gumbel 快检取前 8 条，1 次重复，同样覆盖两个 B 与两种停止口径，每个模式 12 个 timed batch。所有计时 `logprobs=None`，每条请求 seed 为固定 prompt 索引对应的 `seed+17*i`，模式间、batch size 间保持一致。

## 安全填充与 metadata

Stage A 保持完整 `(B,q_A)` 图，q_A=5 或 8。探针对每个请求独立输出 keep_k，D2H 一次拷贝 `[sum(1+keep_k), keep_k...]`。Stage B 根据总有效 token 数向上取桶，避免由单个请求的最大保留长度支配全批。

填充从最后一条请求往前分配，每条最多补到 q_A。禁止把全部差额直接塞给已满的最后一条请求。例如 q_A=5、keep=(0,2,3,4) 时，真实长度 `(1,3,4,5)` 总和为 13，向上取 T=16；填充结果为 `(1,5,5,5)`，不是越界的 `(1,3,4,8)`。

启动时预计算全部 keep 向量的 CPU layout 表，放在一个 pinned buffer 中。每步查表后只传输一个小的 int32 metadata 包到预分配 GPU buffer；carry、positions、IDs、slot mappings 通过同一个 gather 索引压紧。重叠的 token/slot 输入先进入独立 scratch，避免原地 index_select 覆盖尚未读取的源。

填充槽的 input_ids 显式置 -1，其余 positions/slots/carry 仍来自真实 Stage-A 槽位。GPU seq_lens 每条减 `q_A-q_pad[b]`，qsl 为 q_pad 前缀和；sconv 的 seq_idx/query_start 逐 token 更新。采样使用完整一致的 logits_indices、expanded_idx_mapping、expanded_local_pos、cu_num_logits；若总草稿数大于 0，num_draft_tokens_per_req 始终是含零的数组，全批 q=1 时才为 None。

先重建 compact attention metadata，再回放 Stage B，最后替换 ExecuteModelState 的 input_batch、hidden/aux、attn_metadata 与 slot_mappings_by_layer。采样器和草稿器拿到同一布局。回滚恒等式为 `q_A-q_pad + (q_pad-num_sampled) = q_A-num_sampled`；原生 post_update 实际通过 compact qsl 增加 `q_pad-num_rejected = num_sampled` 个 computed tokens，不会重复扣除 q_drop。

## 固定 vLLM 源码核对

按 vLLM commit `7cc0ac0135df0ec20c72bbc1819e8c8e8bcb9480` 源码核对：

- `gpu/input_batch.py:InputBatch.make_dummy` 会把 `T%B` 余数分配给最后几条请求，支持不能整除的 T。捕获 max_query_len 使用 `min(q_A,T-(B-1))`，覆盖桶内任意合法单请求长度。
- `gpu/cudagraph_utils.py:prepare_inputs_to_capture` 通过该 dummy 与 model_state.prepare_attn 构建 metadata；没有使用假定整除的自定义近似。任一桶构建失败都会带 B/T/max_q 明确报错，不会静默丢桶。
- `InklingSconvMetadataBuilder.build` 返回持久 seq_idx/query_start buffer 的视图，允许在回放前更新成真实 Ragged 内容。FlashAttention 等 metadata 同样在 Stage B 前依据 compact batch 重建，保留该桶捕获时的 max_query_len 上界。
- 原生 RejectionSampler 按每条请求的 cu_num_logits 范围验证，num_rejected 取该范围长度减 num_sampled；支持一条 0-draft、另一条多 draft 的组合。-1 尾槽被强制拒绝。
- 真正的 Inkling2 类位于 `vllm.models.inkling2.speculator.Inkling2DSparkSpeculator`，不是通用 DSpark 类本身。它继承 DFlash 的 propose；后者读取每条请求自己的 query_start_loc，并按 num_rejected 截断有效 context。Inkling2.prepare_context_anchor 使用 `qsl_end-num_rejected-1` 选择 f_rnn 的最后有效行，支持异构长度。

## 启动自检与实时校准

每个 `(B,T)` 图捕获后，立即比较 Ragged Stage-B 与同一 Stage-A 的完整未剪枝 Stage-B：只取每条请求真正存活的 token，hidden 与全部 aux 最大差异必须恰好为 0。每桶测试两个边界布局，另含 `(0,3)`、`(0,0,1,3)`、`(0,1,2,3)` 等异构回归用例；任何差异（含 NaN）都会明确报出 B/T/keep/q_pad 后停止。

启动自检与 Cold-L2 使用安全 padding fixture，不承诺真实请求的 Attention 性能或 KV 历史覆盖；后续真实生成逐 token 比较负责验收完整 KV/sconv/采样闭环。所有 live 校准样本、中位数、拟合残差都保存。

每个 B 独立测 Stage A 及所有 Stage-B 总 token 桶；每次回放前在计时间隔外清零 256 MiB，3 次预热、15 次计时。拟合 `t_B(T)=intercept+c_tok*T`，令 `F=2.74+stage_a+intercept`，用 `TPOT=(F+c_tok*T)/expected_committed` 决策。默认在 GPU 图内枚举排序 survival 前缀的总保留数，找到该线性成本模型的最优 TPOT，然后逐请求用 `tau_B=c_tok/TPOT` 决定连续 keep 长度。该优化对拟合线性模型精确，不把非线性离散桶曲线当成已被精确优化。

支持 `cost_scale`、显式 `survival_threshold` 和 `per_request_bayes`。Python policy 分支在捕获前确定，实时校准只原地更新被图引用的成本 buffer。Uniform k=4 对照使用相同独立 keep 决策和相同 live 标定，只把所有请求长度扩为 `max(keep)+1`，量化木桶效应。

## 验收、输出与本地测试

固定与自然 EOS、B=2 与 B=4 都分别保存：Ragged k4 vs 静态 k4、Ragged k7 vs 静态 k7、各模式 vs AR 的 exact prompt/token parity；decode TPOT、吞吐及相对静态 k4/k7 的净增益；真实 `(B,T)` 桶计数与内部桶步数。任一目标 B 完全没有实际 Ragged 步会报错，不会把静态回退当成砍枝成绩。

mixed prefill/decode、EOS 后 B=1/3 尾批及不足 q_A 的尾步可安全回到原生图，旁路计数同时标记实际请求数与 descriptor 请求数，避免误认为完整 B=2/4 仍在静态运行。硬验收指标要求同宽度投机逐 token 100% 一致、内部桶确有执行，且同时正面击败静态 k4 和 k7；未通过也保留全部负结果。

`phase3_step1b_ragged_summary.json` 保存详细统计。完成前 stdout 还打印一行完整紧凑 JSON，包含两种 B、两种停止口径的所有模式延迟与增益、桶分布、逐桶 Cold-L2 中位数与拟合、启动每案例差异及所有 exact prompt/token parity，确保每个表格单元均进入运行日志。raw Cold-L2 15 次样本另存在详细 JSON。

本机沿用已授权的 CPU-only 测试环境，不安装或修改 conda：

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/torchcode/bin/python -m unittest tests.test_phase2_p0b tests.test_phase3_step1a tests.test_phase3_step1b_ragged -v
/opt/homebrew/Caskroom/miniconda/base/bin/python3 -m py_compile loop_spec/cli.py loop_spec/phase3/ragged_engine.py loop_spec/phase3/inkling_step1_ragged.py tests/test_phase3_step1a.py tests/test_phase3_step1b_ragged.py
```

单测穷举全部 4,810 种 B/q_A/keep 组合，检验 gather、反向安全补齐、pad=-1、qsl/sconv、seq_lens 与回滚数学；还检验精确 Gumbel callable 的变长分支、线性成本模型最优性、metadata 替换顺序、配置及日志汇总。
