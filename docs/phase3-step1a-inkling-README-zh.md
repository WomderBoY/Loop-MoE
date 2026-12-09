# Inkling Phase 3 Step 1.1 / 1.2 运行说明

本分支只实现基线对齐、`B=1` 七桶砍枝和上下文扫描。真实 GPU 延迟、跨引擎逐 token 一致率以及原生 AR 是否回到约 8.87 ms/tok，都必须在服务器实测；本地单元测试不能证明这些结果。

## 入口与配置

固定运行入口继续读取 `configs/experiment.json`，内容与 `configs/loop_spec/phase3_step1a_inkling.json` 相同。无需修改已有环境、模型下载或固定运行命令。

在远程已准备好的、完全空闲的 PRO5000 GPU 上，现有入口为：

```bash
CONFIG_PATH=configs/loop_spec/phase3_step1a_inkling.json bash scripts/run_loop_spec.sh
```

环境沿用 `requirements-loop-spec-inkling.lock.txt` 的 Linux / Python 3.12 锁定依赖。不得在 Mac 上执行上面的模型运行命令。已有 GPU 预约器负责限制可见设备、检查占用并持锁。

两个既有输入路径由配置显式指定：`inkling_trace_dir` 是 Phase 1 无污染探针训练轨迹，`p0a_summary_path` 提供离线 Cold-L2 参照。启动前确认服务器仍能读取这两个目录/文件与模型缓存。

## 实际工作量

1. `setup`：读取 96 条跨域 prompt，核对恰好 48 条 eval；保存 prompt/config 快照与离线标定。
2. `train_probe`：只用 calib 有效前缀槽位训练线性探针，calib 请求分组交叉验证选择正则和温度；eval 仅汇报质量。
3. `eval_modes`：8 个隔离子进程顺序运行，每模式只初始化一次 vLLM。5 个贪心模式分别评测 48 条自然 EOS、48 条固定 128-token 生成，以及 4 个长度 × 6 条上下文请求。3 个 Gumbel 模式各评测两种停止口径，共 96 条请求。
4. `summarize`：四种停止/温度口径的三方一致率、四个上下文长度的速度与一致率、分叉验尸与 headline 指标。

阶段名与 `phase3_step1a_plan.json`、`phase3_step1a_view.xml` 一致。AR 在每个温度族的其他模式完成后运行，利用同一个已加载模型执行最多 10 个不同 `(regime, request_id, mismatch_pos)` 的非计时分叉诊断。

## 公平性与诊断

所有模式显式共享图捕获表、`max_model_len=4608`、`gpu_memory_utilization=0.78`、chunked prefill 和原生 async scheduling；后者可在 `phase3_step1a.async_scheduling` 配置。AR 的 `speculative_config=None`，k=7 使用原生 DSpark 配置，k=4 仅增加 batch-size 范围的 4-draft 上限，没有入口刹车或 0-draft 范围。

所有 Gumbel 模式共享 `seed + prompt_index * 17`，AR 和投机模式都关闭 FlashInfer sampler；投机验证沿用精确 Position-Fixed Gumbel callable 包装器。自然停止使用模型原生 EOS；固定长度忽略 EOS。

计时采用单次生成 CUDA Event，分开 prefill 与 decode，所有计时的 `logprobs=None`。分叉诊断在该 AR 模式的全部计时结束后，重放原始 prompt、seed、温度与停止规则，使用 `logprobs=5`，同时捕获该位置的原始 top-2 logits。返回的 logprob margin 可能受温度影响，因此同时保存原始 logit margin，并记录重放 token 前缀是否与计时 AR 一致。若重放本身不同，不能把该 margin 当成原计时轨迹的确定证据。长度分叉发生在 AR 已停止的位置时，明确记录 margin 不可用。

`exact_token_match_rate` 为对应位置相同 token 数除以两条输出长度的最大值；缺失/多余 token 都计为不匹配。请求 ID 集合不同直接报错，不会静默取交集。吞吐净增益为 `baseline_ms_per_tok / ours_ms_per_tok - 1`；另存延迟降幅，避免混用两个百分比。

## 图与零拷贝边界

七桶为 `keep_k=(0,1,2,3,4,5,7)`，对应 `q_B=(1,2,3,4,5,6,8)`，粗桶作为独立对照。默认探针也支持 `draft_k=4` 的五桶。

`B=1` 的所有 Stage-B 图直接绑定 `_carry_*` 的 token 前缀。运行时只调整 GPU `seq_lens` 与 `query_start_loc`，使用预分配 numpy 元数据和原始 expanded mapping 的前缀视图；不会复制 carry、token/position、slot mapping 或 sconv 元数据。bank 等张量保留原有跨行 stride，启动测试覆盖全部桶以核验内核支持。

启动自检分为：`q_A` 单体 eager 与 eager Stage-A/B 分解严格比较；每个 `B=1` 桶的 Stage-B graph 与同形状 eager Stage-B 严格比较（含 auxiliary states）；每桶 sconv 前缀全 0 不变量。要求最大差异恰好为 0。后续实际生成的三方逐 token 比较负责检验真实 KV/sconv 与采样闭环。

图捕获后立即对 Stage A 与所有 Stage-B 桶分别做 Cold-L2 标定：每次回放前在计时间隔外清零 256 MiB `uint8`，3 次预热 + 15 次计时，保存原始样本和中位数；`fixed_step_ms=2.74+live_stage_a_ms`。离线标定只作参照，不伪造新增桶成本。标定使用 padding fixture，不代表某个真实上下文的 Attention 延迟；上下文影响由独立 L 扫描测量。标定实际墙钟耗时也会保存，约 2 秒是目标而非硬件保证。

mixed prefill/decode 在调度器边界绕过砍枝，图钩子还要求 decode-only uniform descriptor，返回后再检查 `input_batch.has_prefill`。只在 `execute_model` 已构造状态后，才压紧 batch、回放 Stage B 并以 `_replace` 替换不可变状态供 `sample_tokens` 使用。回滚恒等式为 `q_drop + num_rejected = q_A - num_sampled`。

## 输出与验收

`phase3_step1a_summary.json` 包含每种 regime 的延迟、桶分布、`Ours vs k7` / `k7 vs AR` / `k4 vs AR` / `Ours vs AR`，以及每个 L 的同类统计。每模式 JSON 还保存启动 parity、逐桶 Cold-L2 曲线、离线曲线和上下文来源清单。上下文前缀仅取 calib 文本 token，保留完整 eval chat 在尾部；每个 L 使用相同的 2 math + 2 code + 2 text 请求，token 总长度精确相等。

上机验收先看全部七桶启动自检为 0、真实解码 `shed_steps_total` 与桶计数非 0，再看四种口径及每个 L 的三方一致率。不要仅因自检通过就认定生成闭环正确。私有 vLLM 调度输出字段或执行状态接口漂移应直接修复，不能通过静默禁用砍枝完成实验。

## 本地轻量检查

本机 base Python 3.13 没有 numpy/torch，父聊天已授权使用现有 torchcode Python 3.11 做 CPU-only 单测，不安装或修改环境：

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/torchcode/bin/python -m unittest tests.test_phase2_p0b tests.test_phase3_step1a
/opt/homebrew/Caskroom/miniconda/base/bin/python3 -m py_compile loop_spec/cli.py loop_spec/phase2/inkling_two_stage_engine.py loop_spec/phase3/__init__.py loop_spec/phase3/inkling_step1.py tests/test_phase3_step1a.py
```
