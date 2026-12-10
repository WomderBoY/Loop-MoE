# Inkling WaveFront / LoopSpec 适配进度

本子实验继承 B1 正确基线 f770a77，尚未运行模型。已提供**可执行的全前缀诊断**，尚未完成可用于速度主表的增量后端。没有把 DSpark 或通用 draft wrapper 当作两篇原方法。

## 实现与接口

`loop_spec/comparison/inkling_baselines.py` 直接加载固定官方调度源码，并对所有实际导入文件校验 SHA256。WaveFront 调用 `generate_wavefront_dynamic`；LoopSpec 调用 `continue_pipelined`，保留 q1/q2 分支来源、选择与拒绝逻辑。清单见同目录 `inkling_baselines_manifest.json`。

共享 B1 harness 可调用：

```python
oracle = VLLMFullPrefixOracle(model_path, max_model_len=1024)
row = generate_reference(
    'loopspec', oracle, prompt_token_ids,
    upstream_root=Path('/data/home/wangbangyuan/loop-compare-a800/upstream'),
    draft_depth=1, second_step=2, max_new_tokens=16, eos_token_id=eos,
)
```

`method` 为 `ar`、`wavefront` 或 `loopspec`。WaveFront 提议深度可取 1、2；LoopSpec 的 R=3 仅允许 K=1，可选 X=2。WaveFront 深度 2 会按作者实现提示非整除但继续运行；LoopSpec K=2 必须拒绝。

Oracle 使用一个 eager、进程内、无 prefix caching 的原生 vLLM Inkling 模型。每次读出临时设定 `num_loop_passes` 并重算完整前缀，运行完整 coda；捕获实际 logits 并检查其 argmax 与原生采样结果一致，异常也恢复原深度和 hook。每次为新请求，attention/sconv 的生命周期均由原生引擎管理。分支保存不可变 token 前缀；拒绝时官方调度器选择剩余分支，下一次读出重建原生请求，不裁剪或复用可能污染的物理 cache。

**这一诊断并非原方法完整移植**：浅层读出时 prompt 和已提交 token 也按浅层重算，而作者使用一次完整深度 prefill，并保留各 token 的增量进度。它验证逻辑控制、分支与完整深度提交，不证明作者 KV 语义、实际增量数值或加速。所有输出 `formal_speed_eligible=false`，时间字段仅为 `diagnostic_wall_s`。随机采样未实现，勿据相同 seed 推断无损。

## A800 检查命令（由主聊天通过统一运行入口执行）

```sh
source scripts/a800_compare_env.sh
use_inkling_compare_env
"$INKLING_PYTHON" -m loop_spec.comparison.inkling_baselines \
  --upstream-root "$LOOP_COMPARE_ROOT/upstream" --check-sources
"$INKLING_PYTHON" -m loop_spec.comparison.inkling_baselines \
  --upstream-root "$LOOP_COMPARE_ROOT/upstream" \
  --model "$MODEL_DIR/Inkling-2-Mini" --prompt-ids /path/to/token_ids.json \
  --method loopspec --draft-depth 1 --second-step 2 \
  --max-new-tokens 16 --eos-token-id EOS_ID --parity \
  --output /path/to/output/reference.json
```

`token_ids.json` 是使用同一 tokenizer/chat template 得到的非空整数数组；EOS_ID 使用该配置的真实值。WaveFront 使用 `--method wavefront` 并去掉 `--second-step`。命令不会自动选择 GPU；必须由统一运行入口取得空闲卡锁后调用。不得直接裸 SSH 启动。自然 EOS 与 fixed length 分开测（不传 EOS 即固定长度）。`--parity` 使用同一 oracle 跑全前缀 AR，有分叉则保存结果并以退出码 2 结束。

本分支未修改 `scripts/run_experiment.sh`，不改变固定运行命令。主聊天可将上述 Python 调用放进其已有 A800 tracked runner 的 method dispatch；不能把本节点直接按旧配置启动后当成新比较。

## 必须补齐的增量后端

以下路径均相对于 A800 `/data/home/wangbangyuan/loop-compare-a800`。

1. 官方 WaveFront `upstream/wavefront/src/decoding/blocks.py:43-117` 要求 P、单次 R 与任意深度 C；`scheduler.py:135-231` 每 tick 推进各 token，最终深度验证后级联回滚。现有项目 `loop_spec/phase2/inkling_two_stage_engine.py:711-852` 只把首轮和剩余轮+coda 分开，不能用它替代单次递归执行。
2. 官方 LoopSpec `upstream/loopspec/sglang_recurrent/loopspec/pipeline.py:132-139` 定义整除约束；`:257-450` 管理 q1/q2 分支、接受来源和保留后代。`executor.py:329-417` 执行 grouped pre/core/post，并保留 state-bank slots。需在 Inkling 补齐实际 state bank 和 branch-local timelines，不能只保存输出 token。
3. 本机环境 `envs/inkling/lib/python3.12/site-packages/vllm/models/inkling2/nvidia/loop.py:202-255` 的 `_run_layer` 使用 scalar `pass_idx`，选择 `conv_states[pass_idx]`，attention 也接受该标量。可先按 pass 分组串行执行，不必先改内核；但必须 gather/scatter 不同 token 的持久 AttnRes 状态。
4. 同文件 `:349-374` 每轮恢复 prelude partial/dests，并携带前一轮消息 bank；不可把单一 hidden tensor 当作完整 recurrent state。需要提取 prelude、one-pass、coda 原语，精确保留 stack、num_blocks、bank、inputs 和 aux。
5. Inkling coda 含 attention 和 sconv，必须按作者的 coda timeline 语义适配。已核对 WaveFront Parcae `parcae_blocks.py:475-506` 共享 coda（按位置顺序读写）；LoopSpec `request.py:292-330` 的 post 则按 endpoint_stages 与 branch 分流。此前统一要求 depth 隔离过于笼统。`nvidia/sconv.py:127-143,176-190` 使用 forward-context 的 cache metadata、query_start 等。要实现分支 fork、提交和拒绝的 KV+sconv 回滚，并用 greedy 与原生 AR 逐 token 验收。完成前不得宣称正式 WaveFront/LoopSpec 基线可运行。
6. 增量 eager 验收后，先给相同后端的 AR/DSpark/当前方法控制，再考虑 CUDA Graph。全前缀诊断时间不能进入速度排名。

## 已做的验证

本机只做纯 Python 控制流和静态检查：5 项测试通过，覆盖官方 source fingerprints、LoopSpec 整除约束、q1 接受/拒绝、q2 接受后选择正确后代、自然 EOS、长度预算和 WaveFront 非整除调度。WaveFront 测试对 torch/tensor 使用测试替身，只执行作者调度控制流，不是数值测试。未加载权重，未运行训练/推理，未启动实验。A800 的真实 vLLM 动态深度前缀诊断尚需主聊天运行验证。

```sh
LOOP_COMPARE_UPSTREAM=/path/to/pinned/upstream \
  python3 -m unittest discover -s tests/comparison -p test_inkling_baselines.py -v
```

## 已抽取的原生执行原语

`loop_spec/comparison/inkling_recurrent_primitives.py` 进一步提供 `InklingRecurrentPrimitives(loop_model).prelude(positions, embeds)`、`advance(carry)`、`coda(carry)`。它们真实调用原生 `_run_layer`；`advance` 每次只执行一个同深度 token 组的一轮，`InklingCarry.clone/select` 复制或选择完整 AttnRes carry（stack、prelude、bank、inputs），并非仅复制 hidden。coda 在复制的 carry 上执行，不破坏 recurrent continuation。

这些原语必须在正确配置的原生 vLLM forward context 中调用。它们不负责分配/分叉/回滚物理 KV+sconv，也没有集成成完整增量生成器。每轮末预先生成 coda-ready mix，下一轮恢复 prelude_dests，因此只改变原生中随后被丢弃的 mix；这点仍需远端数值验收。没有宣称本机静态检查等价于数值通过。

## 增量后端开发

`loop_spec/comparison/inkling_incremental.py` 新增 `NativeB1CacheContext` 和 `IncrementalWavefrontBlocks`，以原生缓存页构造真实 B1 metadata，直接执行 prelude / 单次循环 / coda，按官方 WaveFront 的共享 coda 因果顺序读写并清除拒绝后缀。可调用 `generate_incremental_wavefront` 与相同 context 的 `generate_incremental_ar`。这是实际增量执行代码，尚未经过 A800 数值验收，仍标记 `formal_speed_eligible=false`；使用期间禁止并发调用同一 LLM 的原生请求。metadata 对布局与页数严格检查，不支持的布局明确失败。

### 稀疏分支 LoopSpec

同模块新增 `generate_incremental_loopspec(runner, prompt_ids, upstream_root=..., draft_depth=1, second_step=2或None, max_new_tokens=8, capacity=256)`。每个分支 `BranchNode` 保存当前 token 的实际 KV/sconv 行和完整 AttnRes carry；每次角色执行前，从真实父链恢复该角色/深度的祖先缓存，执行后只保存当前 token 行。prompt 前缀不再重算；q1/q2/final post timelines 分别保存。官方调度器选择分支后，保留仍有物理依赖的祖先并丢弃其他分支。该版本为低风险 eager 验收实现，祖先行复制开销仍包含于墙钟。尚未做 GPU 数值验收。

统一 smoke CLI（通过主聊天 tracked runner 调用）：

```sh
"$INKLING_PYTHON" -m loop_spec.comparison.inkling_incremental \
  --model "$MODEL_DIR/Inkling-2-Mini" --prompt-ids /path/to/token_ids.json \
  --upstream-root "$LOOP_COMPARE_ROOT/upstream" \
  --max-new-tokens 8 --capacity 256 --output /path/to/incremental-smoke.json
```

按 native AR、matched incremental AR、incremental WaveFront d1、LoopSpec q1、LoopSpec q1+q2 顺序执行。每完成一种即保存原始 token，出现分叉以退出码2停止，不运行后续模式。8项 CPU 检查现已通过（含深度覆盖恢复、稀疏祖先保留和 post 深度隔离）；这不替代 GPU 验收。

## 固定 teacher 前缀的 q-path 诊断

`loop_spec/comparison/inkling_qpath_diagnostic.py` 使用一次原生 monolithic prompt prefill 的实际 KV/sconv 快照，对完全相同的 teacher token 前缀比较四条路径：q1 monolithic、q8 原生 metadata 路由、q8 强制 decode threshold=8、q1 prelude/单轮/coda 原语。每步保存实际 positions、seq_lens、query_start_loc，以及每类 attention/sconv metadata 的 slot_mapping、seq_idx、query_start 和 decode/prefill 计数。prefix 不包含任何已经分叉的模型生成 token。

输出逐位置的 top-2 margin、teacher token logit、候选 token logit/差值、相对 q1 的最大 logit 差，以及首个分叉位置。它帮助区分 query 长度、backend 路由和 forward 拆分三个因素；不能单凭小 margin 就把分叉归因于 BF16。此 eager 诊断尚不复现 CUDA Graph 和 DSpark scheduler 的全部 metadata，若 eager 不复现分叉，还需在真实 graph cached-prefix 上加同样的记录。

```sh
"$INKLING_PYTHON" -m loop_spec.comparison.inkling_qpath_diagnostic \
  --model "$MODEL_DIR/Inkling-2-Mini" --prompt-ids prompt.json \
  --teacher-ids ar-token-ids.json --candidate-ids dspark-token-ids.json \
  --capacity 512 --output qpath.json
```

所有输入 JSON 均为 token ID 数组。通过主聊天统一运行入口调用，不直接裸 SSH 启动。代码仅静态检查；真正执行结果由主聊天记录。

## 恢复后的最小执行顺序（仅由主聊天启动）

以下命令是已取得空闲卡锁、完成 exact model-process CUDA UUID 核验后的 **worker dispatch**，不是直接 SSH 启动命令。保持 root 配置的 1–2 张解码卡池及训练/解码合计不超过 4 张；本 delegate 不分配卡、不启动模型。

1. 先用已保存的小 math prompt 跑真实增量 8-token 验收：

```sh
"$INKLING_PYTHON" -m loop_spec.comparison.inkling_incremental \
  --model "$MODEL_DIR/thinkingmachines__Inkling-2-Mini" \
  --prompt-ids "$PILOT_PROMPT_IDS" --upstream-root "$LOOP_COMPARE_ROOT/upstream" \
  --max-new-tokens 8 --capacity 256 --output "$OUT_DIR/inkling_incremental_pilot.json"
```

该入口把 full-prefix native AR 仅作诊断参照；实际被验收的 matched AR、WaveFront 和 LoopSpec 均为真正增量后端。必须取得四个 `native_ar_parity=true` 且无 metadata/layout 错误；这仍仅是小 pilot。

2. 在同一卡池串行诊断原始 64-token text 分叉。新 CLI 直接使用保存的原始 gate，而非另外生成短 token 串：

```sh
"$INKLING_PYTHON" -m loop_spec.comparison.inkling_qpath_diagnostic \
  --model "$MODEL_DIR/thinkingmachines__Inkling-2-Mini" \
  --saved-run "$LOOP_COMPARE_ROOT/runs/6ec876ac-0edb-4cc8-b499-01f768be112a" \
  --request-id expanded-text-001 --capacity 256 \
  --output "$OUT_DIR/text-001-qpath.json"
"$INKLING_PYTHON" -m loop_spec.comparison.inkling_qpath_diagnostic \
  --model "$MODEL_DIR/thinkingmachines__Inkling-2-Mini" \
  --saved-run "$LOOP_COMPARE_ROOT/runs/6ec876ac-0edb-4cc8-b499-01f768be112a" \
  --request-id expanded-text-003 --capacity 256 \
  --output "$OUT_DIR/text-003-qpath.json"
```

CLI 从 frozen prompt、AR token 和 DSpark token 重建输入，使用相同 prompt formatter 并检查原始文本哈希、保存的 prompt 长度与轨迹长度；输出新 token-ID 哈希。原 gate 未保存旧 prompt token-ID 哈希，因此长度检查不能证明旧 token-ID 完全相同，这项限制一并记录。

两请求各应保留全部 64 个预测位置、一次原始 prefill、四条 q-path 及真实 metadata。重点检查原始首处分叉附近的 candidate gap，不把第一次分叉之后的 DSpark token 当作相同 prefix 下原先采样的证据。q1 primitive 若不同于 q1 monolithic，先查拆分；q8 auto 和 forced-decode 若不同，先查路由；eager 未复现原 graph 分叉时，仍需给真实 graph cached-prefix 加同类记录。以上均不能进入正式速度表。

原生源码复核：`vllm/v1/worker/utils.py:400-435` 明确 packed kernel view 可横跨其他层页；新增 `validate_kernel_page_stride` 在任何缓存写入前拒绝 interleaved stride，仅接受未映射或自然连续 stride。`CommonAttentionMetadata` 的 CPU seq-len upper bound、query_start、slot mapping 与原生 Inkling builder 接口一致；未执行模型，实际 API 验收仍以 root 正确绑定后的运行日志为准。10 项 CPU 测试通过。

## 原生 cache 逻辑轴修正

A800 的真实构造错误揭示此前将 attention 视作 `[B,N,H,C]` 的假设错误。安装版本 `vllm/v1/kv_cache_interface.py:299-315` 的 `compute_layer_kv_cache_shape_bytes` 定义逻辑 `[B,H,N,C]`，`:359-367` 的 `create_kv_cache_views` 对每层都返回该逻辑 view；LBNHC 是物理 stride 排列，不能据此改变逻辑索引。Inkling `nvidia/attention.py:360-369` 仅在派生内核 K/V view 时 transpose(1,2)。sconv `nvidia/sconv.py:256-274` 的 fallback cache 同样为 `[B,H,N,C]`。

因此 native attention、额外 pass cache 与 sconv 全部使用 token_axis=2，按 owner 的 heads/packed-width 和 block_size 严格验证，不根据尺寸猜轴（heads==block_size 时也不会歧义）。独立的 interleaved kernel-page stride guard 保持生效。运行输出新增每层 shape、stride、token_axis、kernel block stride 记录。

统一的 `cache_token_row` 与 `clear_cache_rows` 用于 sparse snapshot/hydrate 和 WaveFront rollback。新增 CPU 坐标存储测试覆盖显式 BNHC/BHNC 两种 helper 布局，真实 snapshot 不别名、祖先恢复、跨块 suffix 清零与 cutoff 前所有 head/channel 保留。native 构造仅接受已由安装源码确认的 BHNC；12 项纯 Python 测试通过，远端数值验收待 root 重新运行。

## Shared-pool 页覆盖修复

安装版 `vllm/v1/kv_cache_interface.py:631-641` 明确不同 KV cache group 的 tensor view 可以覆盖同一字节，前提是同一个物理 block ID 同时只属于一个 group；`v1/core/kv_cache_utils.py:1150-1154` 确认所有设备 group 从一个共享池取 ID。此前每组都使用从 0 开始的 block table 会破坏此前提，产生跨层/跨组缓存覆盖。它与 BHNC 逻辑轴是否正确是两个不同问题。

新的 `reserve_group_pages` 按真实 `kv_cache_group_id` 分配互不重叠的 manager block 区间，同一 group 的所有 owner 共用该区间。区间从 1 起步，保留原生 `block_pool.py:161-165` 的 null block 0。按 manager block_size 与 kernel block_size 的整除比例转换 kernel page 基址，slot mapping 使用 `base_kernel * kernel_size + absolute_position`。构造时检查共享池总容量及各 owner view 的实际 page 上界，原 interleaved-stride guard 保留。

reset、后缀回滚、稀疏 `_row`/hydrate/snapshot 和 q-path prefix 快照/恢复全部使用实际基址；不再操作 tensor 的前若干页。输出记录 group ID、manager/kernel 区间、形状与 stride。q-path metadata audit 还记录真实 block table。未修改 recurrent primitives。

14 项 CPU 测试通过，其中新增共享存储测试让两个 group view 故意引用同一字典坐标页，检查 group 写入/重置/快照恢复/后缀回滚互不覆盖、null page 保留、manager→kernel 比例映射与物理容量越界。修复是否恢复真实生成一致性仍待 root 在正确绑定的 GPU 上验收；本 delegate 未启动模型或 CUDA。

## LoopSpec 每个 endpoint 的 prompt post 时间线

已按固定作者 `request.py:111-182` 修正：prelude 与所有 core pass 对 prompt 各执行一次，q1、可选 q2 和 final 处分别对该深度 carry 执行 coda，并仅保存 post owner 的 prompt KV/sconv 页。首个 token 取 final 读出。每次 post hydrate 必须先恢复该 endpoint 的 prompt 页，再恢复分支祖先行，最后清除当前行；顺序不能颠倒，因为 prompt 的末页可能也覆盖生成 token 槽位。WaveFront 的共享 coda 时间线不变。

`cache.snapshot_prefix(length, names=None)` 与 `restore_prefix(snapshot, names=None)` 支持显式、校验过的 owner 子集，避免复制无关的 pre/core 缓存。缺失 endpoint 或选中 owner 时直接失败。同步包含 root 已确认的 `layer.attn` 模块访问修正，没有重复添加其 constructor 测试。

17 项 CPU 检查通过，新增实际 prefill 控制流和实际 post hydrate 测试，验证三种 prompt 深度区别、q1/q2 endpoint 集合、一次 prelude/各 core 执行次数、恢复先于祖先行、快照不别名以及缺失 endpoint 不写缓存。未运行模型或 CUDA；数值正确性由 root 后续验收。

## 同请求 64-token 扩测

短检查通过后，`inkling_author_evaluation.py` 读取当前方法运行的冻结原始请求、文本哈希和 AR/当前方法输出；只取原来 6 条 eval 请求，不使用 calibration 请求。复用同一 formatter，校验原有 prompt 长度，并保存新 token-ID 哈希。原运行未保存 token-ID 哈希，因此这项历史身份限制仍会记录。

WaveFront 测 depth1/2，LoopSpec 测 q1-only/q1+q2；各自包含原生 eager 增量 AR 与同算子 primitive AR。采用 checkpoint 原生 EOS200006 和64-token上限。每次完成生成就写文件，保留首处分叉、token流、拒绝次数与实际生成 wall time。新的生成总耗时包含 cache metadata 和 prefill；不能与现有 CUDA graph 当前方法的 decode-only 指标直接做正式加速比。

入口使用共享 `workloads` 调度器和 `bound_worker` 身份核验；配置任务名 `inkling_author_eval`，不创建新环境、不训练草稿头、不运行 DSpark。固定物理 GPU3/4/6 白名单保持不变，每个进程只看见其中一张已验证空闲的卡。
