# A800 对比实验方案与迁移记录

日期：2026-12-10。范围限定为 AR、Inkling 官方 DSpark、WaveFront Decoding、LoopSpec、LoopAhead 和当前的中途裁剪方法。本轮只准备方案、代码快照、环境及数据，并做迁移检查；不运行正式对比、不训练新头。

## 1. 对齐到最新进度

不能用 main 上的 Phase 2 审计文档代替已经完成的 Phase 3 结果。以下为本次直接核对的 PRO 5000 结果，尚不是 A800 结果：

| 路线 | 最新代码 | 实际进度与限制 |
| --- | --- | --- |
| Inkling B=1 | `f770a77`；B1 实现也包含于 `b09303d` | Step 1A 的 greedy EOS/fixed、T=0.6 Gumbel EOS/fixed 三方逐 token 对齐均通过。greedy EOS：AR 8.874、DSpark k7 5.343、七桶裁剪 5.150 ms/token；相对 k7 增益 3.75%，随机采样增益 4.31%–4.64%。 |
| Inkling B=2/4 | `b09303d` | 已真正运行 ragged token 桶，不再是 Phase 2 的静态 k4 切换；但生成正确性未通过。EOS 下 ragged k4 对同宽 DSpark 的请求一致率分别为 50.0%、4.17%；不能据小幅计时收益声称无损加速。 |
| IFM Ouro | `eec6c7a` | 已有蒸馏草稿头、静态 KV、CUDA Graph。AR 25.202、Lockstep 20.172、Lockstep+裁剪 19.211 ms/token（均含草稿）；相对 AR 1.312×、相对 Lockstep +5.00%。greedy 裁剪对 Lockstep 请求一致率仅 58.3%。 |
| IFM Huginn | `142558e` | 相同工程阶段。AR 25.795、Lockstep 20.711、裁剪 20.303 ms/token；相对 AR 1.271×、相对 Lockstep +2.01%。greedy 裁剪对 Lockstep 请求一致率仅 52.8%。 |

IFM 的单步拆图检查通过，不等于完整生成正确；T=0.6 下裁剪对 Lockstep 的请求一致率分别为 Ouro 63.9%、Huginn 50.0%。这些分叉的原因仍需诊断，不能直接归为浮点误差，也不能用放宽启动 tolerance 代替生成验收。

原始证据位于 PRO 5000 `/data1/shared/wangbangyuan/`：

- `runs/d08461e5-2408-4aef-8425-f43db0180fd0/phase3_step1a_summary.json`。
- `runs/177210fc-6e50-4fe4-a7f6-f2dd2c6552d3/phase3_step1b_ragged_summary.json`。
- `phase3_step2_2/{ifm_ouro,ifm_huginn}/phase3_step2_2_*_summary.json`。
- `phase3_draft_heads/{ifm_ouro,ifm_huginn}/best_draft_head.pt` 及训练摘要、去重审计。

## 2. 对比矩阵与移植边界

是的，需要在同一 A800 上重新测量所有主表单元；PRO 5000 的历史数值只用作开发参照。

| 模型 | 必备参照 | 三篇已有方法 | 当前方法 |
| --- | --- | --- | --- |
| Inkling-2-Mini，R=3 | 原生 AR；官方 DSpark 固定 k 网格 | WaveFront / LoopSpec / LoopAhead 的 Inkling 移植版 | B1 七桶裁剪；B2/4 ragged 作为验收后的扩展 |
| IFM Ouro-MoE，R=4 | 原生 AR；同一草稿头的未裁剪 Lockstep | 三篇方法的 IFM-Ouro 移植版 | 最新草稿头 + Lockstep + Loop-1 裁剪 |
| IFM Huginn-MoE，R=8 | 原生 AR；同一草稿头的未裁剪 Lockstep | 三篇方法的 IFM-Huginn 移植版 | 最新草稿头 + Lockstep + Loop-1/2 裁剪 |

Inkling DSpark 是 Inkling 专属基线，不把它直接套用到 IFM。三篇方法的公开实现支持的 dense Ouro/Raven/Huginn 与 IFM 的 MoE checkpoint 是不同模型；不能把两者的 tokens/s 放在主表中直接排名。

作者仓库用于对照算法、调度、采样与默认超参数；正式主表需要将方法接入同一目标模型、同一后端的相同算子。保留各方法自己的草稿机制做完整方法对比；另用相同草稿头、相同 k 的未裁剪版本隔离“中途裁剪”本身的收益。不能强制替换论文草稿器后仍不加说明地称为原方法。

LoopAhead 的预训练头绑定其 dense 目标模型与词表，不能直接用于 IFM/Inkling。后续须按作者方法在对应冻结主干上训练/校准，并记录成本和数据隔离；本次不下载无关 dense 目标权重，不迁移其不适配的预训练头。

官方代码快照：

- [WaveFront](https://github.com/summerbro-hhj/wavefront-decoding)，`434520932897fcc1e26898891c7e2feaa6ab099f`。
- [LoopSpec](https://github.com/kaist-flexml-lab/loopspec)，`41aa710ed7c9ce908cffa03597be5d1df19d7b56`。
- [LoopAhead](https://github.com/zixuan264/LoopAhead)，`562719e77e944e9e3df2365a98dcd54c3b8cf51c`。

这里不引入其他更新方法。仓库更新和论文方法更新分别记录；若需复现论文原表，另固定作者对应版本，不能默认当前 main 就是论文实验环境。

## 3. 统一评测协议

1. **先验收正确性，再比较速度。** 先跑少量跨领域请求，检查 prefill、首个分叉位置、KV/sconv 回滚、动态长度、Huginn recurrent init、EOS 和有效提交 token 计数。greedy 同引擎裁剪对未裁剪应逐 token 一致；发生分叉必须查明原因，尚未通过的配置只记为开发诊断。独立统计“裁剪 vs 未裁剪”和“各方法 vs AR”。
2. **随机采样单独审计。** 主结果先用 greedy；补充 T=0.6、top-p=1。相同 seed 不自动保证不同合法采样算法逐 token 相同；标准残差拒绝采样也不能直接证明数据相关裁剪无偏。对于声称共享 position-fixed Gumbel coupling 的实现，按其设计检查逐 token 对齐；对不同采样实现检查分布推导、固定前缀概率与重复采样统计，不用少量同 seed 一致率替代分布证明。
3. **模型与执行条件固定。** 每个模型内部使用相同权重、tokenizer、chat template、精度、loop 数、attention/KV 类型、TP=1 和最大长度。Inkling 保留原 NVFP4/MXFP8 权重并使用 SM80 支持的算子，IFM 保留 BF16；不把格式转换后的模型当作原 checkpoint。AR 也用充分优化的 CUDA Graph；共同使用一致的 prefill capture 桶。某种方法若只能 eager，必须说明，并提供同后端对照，不能把 eager 基线对 graph 裁剪当作纯方法收益。
4. **调参公平。** 固定 k 在独立校准集扫描 `1,2,3,4,7`，Huginn 增加 k8；LoopSpec 提议深度需满足其整除约束，WaveFront/LoopAhead 按作者推荐范围调参。每模型/每 B 给各方法相同调参预算，冻结后再评测。裁剪桶成本在 A800 重新标定，不能搬用 PRO 5000 的毫秒常数；不能只胜过 k7 而回避更快的 k4。
5. **分阶段扩展负载。** 首先 B=1、自然 EOS、max_new_tokens=128，输入覆盖 math/code/text。再加固定长度诊断、生成上限 512、上下文 L=128/512/1024 和 B=2/4。扩长度前同步增加静态 KV/图缓冲容量，确保 `L + G + k + 1 <= capacity <= 模型允许长度`；当前 IFM 的 1024 静态缓冲不能直接承担所有长上下文组合。
6. **计时包含全部解码工作。** 主指标为实际 decode 墙钟 / 实际提交 token，包含草稿生成、所有 loop、探针、CPU/GPU 同步、采样、回滚及调度；同时报告 CUDA Event 设备时间作为分解。另报含 prefill 的端到端请求时间、TTFT、tokens/s、接受长度、有效桶分布及峰值显存。不能以 verify-only 时间声称端到端加速。
7. **避免测量噪声和调参泄漏。** 相同 GPU UUID，顺序运行方法，不并发占同卡；先充分 warmup/JIT/capture，再以至少 5 次、交错随机顺序测量。保存逐请求原始时间，用配对 bootstrap 给 95% CI。标准计时不主动冲刷 L2；Cold-L2 仅作独立机理分析。

已有 192 条 expanded prompt 可复核历史趋势，但已经参与过方法选择，不能称为从未接触的新测试集。保留原始来源和输入哈希，明确 calibration/eval 分割。正式主表另冻结未用于调参的 GSM8K / MBPP或HumanEval / text 输入；准确率使用原任务标准协议及正常 EOS，不能把路由采样 prompt 的回答后缀当作 benchmark 评分协议。新头沿用 train-only 语料，并对所有评测输入重新做去重审计。迁移现有 21 MB 的 train-split 原始文本供后续适配，训练前仍需运行现有去重流程，不迁移大型 teacher 特征缓存。

## 4. 本次迁移范围与路径

A800 独立目录：`/data/home/wangbangyuan/loop-compare-a800`，不覆盖两台服务器现有 `~/Loop-MoE`、`~/loop-moe-env` 或 `~/inkling-vllm-env`。

| 子目录 | 内容 |
| --- | --- |
| `models/` | Inkling-2-Mini（含 mtp）、IFM Ouro-MoE、IFM Huginn-MoE；每模型仅一份 |
| `envs/ifm/` | 实际 Phase 3 IFM 环境：Python 3.11.18、Torch 2.13.0+cu130、Transformers 5.15.0、Triton 3.7.1 |
| `envs/inkling/` | 实际 Phase 3 Inkling 锁定环境：Python 3.12.3、Torch 2.14.0+cu130、Transformers 5.24.1、vLLM 0.35.0rc1.dev55+g7cc0ac013、Triton 3.8.0 |
| `artifacts/` | 两个 IFM best 草稿头、最新 B1/ragged 探针、prompt 分割、训练审计及必要结果摘要 |
| `datasets/` | 已缓存 GSM8K、HumanEval、MATH500、pinned 评测输入、expanded prompts、MBPP 原始题库和 train-split 原始语料（配去重审计） |
| `xllm-loop/` | IFM 依赖源码 `755c7b3a91081fe0f83500eabd53bd2490b8b745` |
| `upstream/` | 三个对照方法所需源码、配置和安装要求，不下载全部 dense 模型 |
| `code/` | 本仓库的最新 IFM Ouro、IFM Huginn、Inkling 实验分支独立快照，不互相覆盖或草率合并 |
| `migration/` | 文件大小、SHA256、环境版本、检查日志及最终状态 |

不迁移旧路由 traces、全部 runs、训练优化器状态、teacher feature 缓存、其他方向的模型、PRO 5000 的 Triton/CUDA Graph 编译缓存。A800 需为 SM80 重新 JIT。已按原工具链锁下载并校验 Python 3.12 开发头文件，在用户目录解包供 Triton 使用，不修改系统 Python。

### 传输选择

以同一 127.7 MB 草稿头实测两机直传：5.71 秒，约 22 MB/s；A800 从 HF 镜像分段获取同一 IFM shard：20.09 秒约 10.9 MB，约 0.54 MB/s。因此使用临时只读 rsync 授权直接从 PRO 5000 拉取，支持断点续传并并行传输；文件不经过 Mac 中转。后续补查 A800 共享目录，发现 `/data1/models/Inkling-2-Mini` 的主权重和 MTP 与源机 SHA256 完全相同，改为从本机磁盘复制到独立目录，停止其剩余网络传输。最终 IFM 权重直传、Inkling 权重本机复用。完成校验后撤销临时授权和私钥。

IFM 环境优先复用 A800 已有的相同 Torch/Python 文件，并通过 checksum rsync 补齐差异，避免重复传输大型依赖。原有持久 Inkling venv 仍是较旧的 vLLM 0.34 nightly，因此没有照搬它；按最新运行的 resolved requirements，从源机缓存恢复 CPython 3.12 对应的 205 个 wheel 安装快照，再迁移。恢复 wheel 的 console entry points 与 data scripts，并逐一核对 205 个安装版本。保留原 lock 及恢复映射，导入版本与实际 Phase 3 结果一致。

三篇作者环境的依赖版本并不一致；例如 LoopAhead 固定 Torch 2.6 / Python 3.10，LoopSpec 有自己的 SGLang 锁。本轮保留其安装要求和源码，不把这些相互冲突的环境混装进现有主干环境。后续在统一 IFM/Inkling 后端移植算法时补齐所需依赖；官方 dense 原表的独立复现不属于本次最小迁移范围。

### 完成标准

- 所有选定模型与必要 artifact 的 SHA256 与源机一致；safetensors 索引引用的 shard 完整。
- 两个 Python 环境在目标目录可运行，关键导入版本匹配，SM80 CUDA 基础检查通过。
- 最新代码与三份官方源码固定到明确 commit；tokenizer/输入可离线读取。
- 不启动正式 benchmark 或新训练；模型级集成和三种算法的 MoE 移植仍是后续实验工作，不能把“文件与环境已就绪”写成“所有基线已验证可运行”。

实际完成状态、文件统计和迁移后的检查结果见 `migration/verification.json`。

## 5. 迁移验收结果

迁移已完成，正式对比和训练均未启动。

- **文件**：71 个选定文件、55,651,709,566 bytes（约 55.65 GB），大小与 SHA256 全部通过；包含三套模型、MTP、必要头/探针、数据及 Python 头文件包。各 safetensors 索引和数据偏移检查通过。该统计不包含 Python 环境与 Git 源码大小。
- **环境**：IFM 的 159 个、Inkling 的 205 个已安装 distribution 版本均与源机对应 freeze 匹配；关键模块在目标目录导入成功。
- **A800 基础运行**：两个环境均通过 BF16 matmul 与 SM80 Triton JIT 检查。
- **模型加载**：Inkling AR 与官方 DSpark 各 1 条 prompt、最多 4 token 的 eager 检查通过，输出 token 相同；IFM Ouro/Huginn 各通过原生 eager 的 1 token 检查。这些仅验证迁移后的加载与基本执行，不证明完整 CUDA Graph/裁剪/采样正确性或正式加速比。
- **源码**：三种方法、三个最新实验分支与 xllm-loop 的 commit 均核对通过。
- **清理**：已撤销源机临时只读 rsync 授权，删除目标机临时私钥及源机临时恢复环境。原有仓库与环境未覆盖。

留存在 Git 中的验收资料：[完整验收结果](assets/a800-migration-2026-12-10/verification.json)、[资产哈希清单](assets/a800-migration-2026-12-10/asset-manifest.json)、[短检查结果](assets/a800-migration-2026-12-10/smoke-checks.json)。原始检查日志留在 A800 的 `migration/`。

加载路径与环境变量：

```bash
ssh pku_A800
source ~/loop-compare-a800/repo/scripts/a800_compare_env.sh
# 按目标模型选择一个；只配置环境，不启动实验
use_ifm_compare_env
# 或 use_inkling_compare_env
```

后续真正执行本方案时，仍需完成三种方法的 MoE 适配、相应 LoopAhead 草稿头训练、A800 成本重新标定和 §1 中尚未通过的生成正确性排查。本次没有用迁移检查替代这些实验。
