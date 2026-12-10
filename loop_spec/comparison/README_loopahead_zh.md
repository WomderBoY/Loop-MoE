# LoopAhead 适配：训练优先，调度接入单独验收

固定官方提交 `562719e77e944e9e3df2365a98dcd54c3b8cf51c`，论文 <https://arxiv.org/abs/2610.21594>。
`loopahead_head.py` 两个类与上游 `src/loopspec/drafter.py` 相同，仅内联工具常量；许可证保留。
64 个已提交路径的 normalized R1 状态 + 原生 anchor embedding；两层 causal attention、512 hidden、1536 FFN、8 heads、残差输出、冻结完整词表投影。不是现有 Phase3 自回归蒸馏头。

`loopahead_train.py` 复用原始七位置 greedy CE、三 epoch、每题32 anchors、microbatch8×accum8、AdamW β=(.9,.95)、weight decay .01、clip1、LR2e-4/5% warmup/cosine到2e-5。dev 每500步/末步评估，按三位置含anchor前缀接受长度跨domain均值选头，CE破同分；confirmation只用最终头一次。保留完整词表，不用 KL 或参考答案标签。

明确适配：迁移语料为 math/code/text 三域，源 split 为 train/train_sft；按每域固定随机80/10/10划分，不冒充论文五域9025/782/782。teacher默认prompt左截256、greedy生成最多128、自然EOS；正式可增加至512并记录。IFM使用post-core R1状态经冻结final norm，不运行浅层coda；Huginn这是明确的新架构适配，尚需独立验收。禁止搬用dense作者头。Inkling特征采集尚未接入，不能把IFM头用于Inkling。

## 命令（仅协调者在已分配空闲A800执行）

沿用迁移的IFM环境与xllm源码，无新增依赖。所有命令从此提交源码根目录执行。`ROOT` 指迁移目录，`OUT` 为本次独立运行目录；`EVAL` 是协调者冻结的完整评测/示例/历史prompt合并JSONL（不是少量抽样），也可重复传 `--exclude`，支持 JSON/JSONL/parquet。

```bash
python -m loop_spec.comparison.loopahead_prepare prepare \
  --raw "$ROOT/datasets/ifm_train_only.jsonl" \
  --exclude "$EVAL" --output "$OUT/prepared"
python -m loop_spec.comparison.loopahead_prepare collect \
  --prepared "$OUT/prepared" --output "$OUT/teacher" \
  --model "$ROOT/models/IFM__LoopedLM-P1-moe-ouro-500b" \
  --model-kind ifm_ouro --xllm "$ROOT/xllm-loop"
python -m loop_spec.comparison.loopahead_train \
  --teacher "$OUT/teacher" --output "$OUT/head"
python -m unittest loop_spec.comparison.test_loopahead
```

Huginn更换模型目录和 `--model-kind ifm_huginn`，使用独立OUT。先少量 `prepare --limit-per-domain 20` 验收采集；这是开发配置，不能与完整训练混称。采集暂无断点续传，写入每条记录后保存manifest，未完成manifest拒绝训练。

数据审计复用现有 `build_zero_leakage_audit`，同时审计训练原文与prompt，对所有输入exclusion执行exact/8-word/短prompt核心检查。冻结原始语料、各exclusion文件、最终prompt SHA256；采集时复核文件哈希。排除集合必须由协调者包含GSM8K test、HumanEval、MBPP、MATH500、expanded192、全部few-shot示例和新增text测试。调用方漏传数据不会自动被检测，须在启动配置审查完整清单。

## 推理接入与限制

`loopahead_eval.generate` 直接调用固定官方 `generate_selective`，需要 `engine.recurrences=4`、`prefill/step/readout`、`features`、`capacity/max_seq/tokenizer`，node具有token/slot/prefix/depth；step按当前depth推进一次core，readout不改变node.depth（由调度器推进）。prefix是KV槽位列表，不是token列表。`features[depth,slot,D]`存normalized状态。runner使用上游SelectiveDraftRunner或同语义实现，`propose(prefix_slots,anchor_id)`返回三对(token,confidence)。

默认保留32/执行16、nearest frontier、R2冲突暂停、guard2、三token递归LAD。request词表压缩可传官方OuroCandidateHead；不传必须标注full-vocabulary消融，不能称官方完整默认配置。Huginn R8及Inkling R3的调度仍需审查后移植，当前会明确拒绝，绝不改成lockstep并冠名LoopAhead。

目前只完成静态编译检查；未启动GPU采集、训练或评测。CPU测试由协调者在服务器环境运行。采集成本估计：每个模型每题最多127次完整增量forward，约 $N\times128$ target tokens；训练为 $3\lceil32N_{train}/64\rceil$ optimizer steps，全词表CE显存开销较高。单卡耗时需小样本实测后估计，不能沿用PRO5000的历史时间。
