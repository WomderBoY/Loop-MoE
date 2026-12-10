# IFM A800 对比适配器

本目录把 IFM Ouro/Huginn 的 AR、同草稿头 Lockstep、当前中途裁剪，以及固定作者版本的 WaveFront / LoopSpec 放在可审计的调用接口下。此轮只支持 B=1、greedy；DSpark 是 Inkling 专用基线，不套用到 IFM。LoopAhead 由另一个适配器使用本目录的增量后端。

## 环境与运行

只在空闲 A800 上执行。Mac 只做代码与 CPU 合成测试。源码由实验快照分发，不从 GitHub 运输计算任务。

```bash
source scripts/a800_compare_env.sh
use_ifm_compare_env

# 先做严格生成诊断；Huginn 改模型/头路径，cut-loops 可用 1 2。
"$IFM_PYTHON" -m loop_spec.comparison.ifm_baselines \
  --model ifm_ouro \
  --model-path "$MODEL_DIR/IFM__LoopedLM-P1-moe-ouro-500b" \
  --xllm-loop-dir "$XLLM_LOOP_DIR" \
  --draft-head "$STORAGE_BASE/phase3_draft_heads/ifm_ouro/best_draft_head.pt" \
  --out-dir "$OUT_DIR" --task diagnostic --backend graph \
  --requests 3 --max-new-tokens 32 --q-values 1 2 3 4 6 8 --cut-loops 1

# 真正的增量作者调度器：2 math + 2 code + 2 text，最多 32 token。
# 同一 eager 后端运行 AR / Lockstep / 作者 WaveFront / 作者 LoopSpec。
"$IFM_PYTHON" -m loop_spec.comparison.ifm_baselines \
  --config configs/comparison/ifm_ouro_author_pilot.json --out-dir "$OUT_DIR"

# Huginn：LoopSpec 的 q1/q2/final 使用各自 post-attention 时间线与 prompt KV。
"$IFM_PYTHON" -m loop_spec.comparison.ifm_baselines \
  --config configs/comparison/ifm_huginn_author_pilot.json --out-dir "$OUT_DIR"

# 对相同 F.linear 输入行改变矩阵宽度，并定位首次 hidden/route 分叉。
# same-full-prefix 的原生模型对照单独输出，不能混作原生 incremental AR。
"$IFM_PYTHON" -m loop_spec.comparison.ifm_baselines \
  --config configs/comparison/ifm_ouro_author_pilot.json \
  --task localize --native-reference --requests 3 --out-dir "$OUT_DIR"
```

`OUT_DIR` 由运行器提供。CLI 每个请求、每个方法都打印进度，并原子保存 JSON；程序本身不分配 GPU、不下载模型。`--fixed-length` 关闭自然 EOS 供单独诊断。输入保留 token IDs、稳定请求 ID 与哈希。expanded prompts 已参与历史方法选择，只能作为开发诊断输入。

## 正确性与结果解释

`diagnostic` 独立记录完整前缀与分块、宽块与逐 token、同宽/缩宽拆图、KV 污染后回滚、Huginn 绝对位置初始化，以及自然 EOS/固定长度生成的首个分叉。所有 top-1 和序列一致性直接报告，不以放宽 logit tolerance 替代。

`localize` 在 eager 路径执行三个固定输入实验：宽块、单行、宽 Stage A + 单行 Stage B。它逐 visit 记录 attention、expert、hidden、路由的差异；每次 F.linear 都附加一次相同输入第一行的 M=1 计算，原始输出保持用于后续计算。`--linear-mode rowwise` 是受控干预，只覆盖 F.linear；不能预先宣称已修复全部算子或原生模型保真。

`--native-reference` 调用原生 `model(..., cache=None)`，与动态 KV 执行器和静态执行器在同一完整输入上比较。原生 IFM `generate_native` 重新计算完整前缀；Huginn 的原生 forward 并非可用的逐 token cache 接口。因此本对照与 incremental 的生成一致性必须分开解读。

`generate` 的作者方法直接使用本地固定源码的未修改控制逻辑：

- WaveFront：`434520932897fcc1e26898891c7e2feaa6ab099f`，`src/decoding/scheduler.py::generate_wavefront_dynamic`。P/R/C 增量推进，浅层原生 readout 产生下一 token，旧 token 持续递归；拒绝后按作者调度回滚。Huginn 共享 coda 时间线。
- LoopSpec：`41aa710ed7c9ce908cffa03597be5d1df19d7b56`，`sglang_recurrent/loopspec/pipeline.py::continue_pipelined`。保留 K 整除 S 的约束、q1、可选 q2、分支后代选择和逐 token 最终提交。Huginn 按作者 request.py 的 endpoint-specific post 语义独立 prefill/维护各 readout 深度的 coda KV。

运行前校验 HEAD 和控制源码无修改。不加载作者 dense checkpoint，不混装 SGLang/FA4 作者环境。这里是将算法移植到 IFM MoE 与统一算子的版本，不是作者 dense 模型原表复现。

历史 `StaticKVWaveFrontEngine` 先取得完整草稿块，再做对角验证，不能标为作者的在线 WaveFront；新接口不把它作为该基线。作者方法保留自身的浅层草稿机制。Lockstep/current 单独共享现有蒸馏草稿头，用来隔离裁剪收益。

`ComparisonIFMBackend` 的每个 token 保留自己的 sparse KV 行和父节点。访问某个逻辑 visit 前，恢复该分支祖先行；同一位置的 q1/q2 候选不会共享可写状态。已完成全深度的输入通过 `commit_through` 晋升为公共不可变前缀。coda 在 recurrent hidden 的副本上运行，不能把浅层 coda 输出继续送入 core。混合深度 token 共用物理层的 MoE 调用。

所有方法都要计入草稿、所有循环、采样、CPU 控制、KV 恢复/提交和同步的实际 decode 墙钟。返回值还包括请求总时间、TTFT、已提交 token 数和 CUDA Event 区间；prefill 的首个 token 不计入 decode token 分母。作者源码校验/导入属于准备阶段，不混进模型延迟。

当前后端标为 `eager_sparse_branch_reference`，包含显式 sparse 行复制的参考实现开销。只能与同类 `generate_matched` AR/current 对比。不得将作者 eager 参考对照 Phase3 graph 裁剪，解释为算法加速。正式主表还需要同等后端优化、warmup、交错至少五次、同 GPU UUID 和逐请求配对区间。

`current` 必须提供 A800 校准的已训练 probe；CLI 的 checkpoint 结构为 `{"config": IFMInGraphLoopProbe 构造参数, "state_dict": ..., "calibration": 校准来源}`。`--force-q-b` 只运行标有 `current_forced_qN_diagnostic` 的固定桶诊断。历史代码没有保存可直接复用的 IFM probe，因此不会用随机 probe 或 PRO 5000 毫秒常数替代当前方法。

## 共享调用 API

```python
backend = ComparisonIFMBackend(engine)
reference = generate_matched(backend, prompt_ids, method="ar", max_new_tokens=32)
wf = generate_author(backend, prompt_ids, method="wavefront",
                     author_root=upstream_root / "wavefront", draft_depth=1,
                     max_new_tokens=32, eos_ids=eos_ids)
ls = generate_author(backend, prompt_ids, method="loopspec",
                     author_root=upstream_root / "loopspec", draft_depth=1,
                     second_step=2, max_new_tokens=32, eos_ids=eos_ids)
```

底层接口：`prefill(ids) -> last_logits`；`prelude(token, absolute_position, parent) -> IFMLane`；`advance(lanes, ticks)` 更新各自 depth；`readout(lanes) -> logits列表`；`commit_through(fully_verified_lane)`。`backend.prompt_r1_hidden[L,D]` 是 prefill 中 post-core R1 的未归一化状态，供其他头适配器施加经过核验的目标 norm。首个生成位置的 parent 为 None，prompt KV 隐含在不可变前缀中。

本实验子分支保留父节点固定运行契约，未修改公共 `scripts/run_experiment.sh`。协调器需把本 CLI 接入其已授权的比较 workload，再启动对应子节点；不能直接沿用旧 Phase3 config 来声称运行了本对比。

## CPU 检查

```bash
OMP_NUM_THREADS=1 python -m unittest tests.test_ifm_comparison -v
# 如已把上述固定作者控制源码复制到本机临时目录，可额外运行原控制器：
IFM_AUTHOR_TEST_ROOT=/tmp/ifm-author OMP_NUM_THREADS=1 \
  python -m unittest tests.test_ifm_comparison -v
```

合成模型测试覆盖两种拓扑、所有桶、EOS、尾段、KV 污染/分支切换、浅层 recurrent 继续、完整提交和作者控制器的 q1/q2/深度约束。临时源码测试只绕过复制目录缺失的 Git 元数据；生产 CLI 始终校验固定 HEAD。CPU 测试不能证明 A800 集成、真实 BF16 路由、完整生成正确或加速比；这些必须由 GPU 日志验收。
