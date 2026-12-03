> 当前为 H2 子实验，用户 `msg_f788a664` 已恢复推进 H2/H3/H5，后置 H6 优化。继承 H4 已验证的分词与轨迹路径，保留 H1/H4/H6 已有结果及其冻结分支。H2 第一轮从固定 revision 的 GSM8K train 和 MBPP train 各取192条，仅用于头训练/门控训练/温度校准；沿用 H4 的64条 GSM8K test/HumanEval 请求作独立评估，绝不用于拟合。每条新增轨迹最多128个生成词，头与门控各训练3轮；这是固定小数据预算的试验，低分不能直接否定更大数据或预训练草稿头。
>
> 固定入口仍为 `bash scripts/run_experiment.sh`。提交的配置 `stage=h2` 自动准备数据、采集、审计请求隔离、训练、校准、评估及单独计时；采集进程完全退出后才启动训练进程，避免主干 KV/权重与优化器争用显存。`inputs.eval_trace_dir` 指向 H4 的持久轨迹目录。生成 `trace_inputs.json`、`head_request_splits.json`、`draft_head.pt`、`h2_eval_predictions.jsonl`、`h2.json` 和两阶段 provenance；逐请求报告真实进度，保留分域结果。训练和评估中每个预测锚点的输入都与候选生成时的固定上下文窗口相同。
>
> H3 随后使用同一草稿源检查 ΔB=0/2/4/full 的保真度；H5 先做共同候选上的接受长度、专家并集与 Oracle 对照。二者均不以 H6 达标为前置条件。完整净加速、防负加速及 Oracle 净收益80%仍需后续真实墙钟和全部开销。官方 DSpark 原始草稿准确率对照尚待单独完成；本次不把随机初始化的小头当作最强草稿基线，也不重新运行 H6。
>
> H2 首次运行在数据准备阶段遇到镜像站元数据 API 的429限流，未加载模型。修复仅改变下载方式：`configs/loop_spec/data.lock.json` 固定同一 revision 下的两份训练 Parquet 文件及官方 LFS SHA256/字节数，直接读取 resolver 链接并以 PyArrow 本地解析，不再进行 Hub 仓库发现。下载有原子缓存、哈希校验和遵守 Retry-After 的重试；镜像不可用时回退官方文件链接。保持样本顺序、训练/校准划分算法和原64条评估请求不变；不调整任何共享限流或账号设置。
>
> 用户 `msg_3e9e7074` 授权有空闲卡就启动；当前 `gpu_index=null` 表示自动挑选完全空闲且满足显存要求的卡，保留 `CUDA_VISIBLE_DEVICES` / `LOOP_GPU_INDEX` 的显式限制及加锁后的二次占用检查，不再仅绑定GPU0。GPU3/5/6/7等已占用卡不会被使用。
>
> 加载主干之前增加 CPU 启动预检：检查非空权重分片及 Safetensors 头、全部64条评估轨迹的轴/标签/词表、384条新请求的划分与互斥性和输出可写性；同时在服务器 CPU 上用极小合成张量串起实际的草稿头训练、门控校准、评估和检查点读回。合成检查的临时文件和分数全部丢弃，不进入实验图表；不使用目标权重或 CUDA，本机 Mac 禁止执行其中的训练检查。成功记录 `readiness.json`，失败在昂贵采集之前暴露，不能替代真实 GPU 内核与显存验收。
>
> CPU 功能检查运行在**全新子进程**，在导入 Torch 之前设置 `CUDA_VISIBLE_DEVICES=""`。固定 Torch2.14 的 AdamW 在 `Optimizer._accelerator_graph_capture_health_check` 中会查询可用加速器当前 stream，即使参数全在CPU上也可能初始化 CUDA；因此仅传 `device="cpu"` 不足以隔离。子进程保留“无可见GPU、无CUDA初始化、所有参数在CPU”的检查并输出证明；父进程和正式训练的GPU可见性不变，不修改已安装的PyTorch，也不删除初始化断言。

独立输入预检可以在服务器无空闲GPU时执行（输入文件先用本仓库数据准备脚本生成；路径按实际输出填写）：

```bash
.venv-spec-inkling/bin/python -m loop_spec.readiness \
  --config configs/experiment.json \
  --model-dir /data1/shared/wangbangyuan/hf_models \
  --prompts /path/to/training_prompts.jsonl \
  --tensor-checks --exercise-head --output /path/to/readiness.json
```

> 最新进展：用户已于 `msg_a28628a4` 授权恢复 H1/H4/H6。运行 `a64c90b9` 已通过 Python 头文件编译检查并完成权重加载，但 FlashInfer JIT 链接时发现 CUDA wheel 的 `lib/libcudart.so.13` 与其预期的 `lib64/libcudart.so` 布局不一致，尚无假设结果。修复在运行目录 `.deps/cuda13-toolkit` 中建立传统 toolkit 布局及链接别名，指向同一份已锁定库，不改动 wheel 或系统 CUDA；加载模型前增加真正的 CUDA 编译、链接检查，生成的测试程序不执行 GPU 操作。

> Python 头文件修复保留：Ubuntu 24.04 x86_64 缺少 `Python.h` 时，从固定版本、固定 SHA256 的官方 Ubuntu 开发包中解压到运行目录 `.deps`，通过 `CPATH` 使用。CUDA 编译器、Ninja 和私有库路径由运行入口显式导入；全部 205 个 Python 依赖版本锁保持不变。

> 首次启动修正：原 transformers 5.25.0 与 vLLM 的 `<5.25.0` 约束冲突。已改为 5.24.1，并在重启前完整解析 Linux x86_64/Python 3.12 依赖，提交 `requirements-loop-spec-inkling.lock.txt`；安装后执行依赖一致性检查。该次失败发生在环境初始化，未产生模型结果。

> 2026-12-03：用户已明确授权推送和启动实验；首次交付已推送。下面的“未运行/待发布”描述是 12 月 2 日的交付记录，实时启动状态以实验运行卡为准。启动入口已适配服务器无系统 pip 的情况，使用独立 uv venv。

# Looped MoE 自投机假设验证：代码与运行说明

本轮交付实验探针与离线参考实现，**没有启动任何 GPU 实验、训练或目标模型推理**。Inkling-2-Mini 是主要模型，IFM Ouro/Huginn-MoE 是辅助模型。先验证专家并集代价、草稿可靠性和浅层路由预测，再决定是否投入完整融合流水线。原讨论方案完整保存在 `docs/moe-loop-spec-plan.md`；本文说明实际已实现的部分与验收边界。

## 1. 已实现什么

| 假设 | 实现 | 输出与判断依据 |
|---|---|---|
| H1：固定词数时，专家并集是否影响实际层延迟 | 原生 Inkling NVFP4/MXFP8 专家核，受控路由；IFM Triton 核作为辅助。保持同一输入、权重、词数、每词 K，仅改专家 ID；CUDA Graph、随机交错顺序、warm/L2-evicted 两种条件 | `h1.json`：原始每次微秒耗时、中位数/IQR、各层各 M 的斜率与 R²。不可行的 U 明确跳过，不偷偷改变 M/K |
| H2：多词草稿头与门控是否够可靠 | 冻结主干后离线抽特征，训练两层 512 维稠密头，四个 offset 共享词表投影；候选词条件化 BCE gate；独立请求集温度标定 | `draft_head.pt`、`h2.json`：各 offset 的轨迹一致率、AUROC、ECE、Brier、参数量、头+gate 的 CUDA Graph 延迟 |
| H3：搭便车是否误杀正确草稿 | 每层所有旁路词共用一个专家池，ΔB=0/2/4；NoRen 与 Renorm 对照；无重合时零 MoE 增量 | 公共候选文件及 `replay.json` 的保留召回率、保留精确率、错词过滤率，分模型运行 |
| H4：浅层路由能否估计深层增量 | 同词同物理层的跨 loop 轨迹；打乱 token 对照、随机独立基线；H5 中比较预测路由与真实路由 Oracle | `h4.json`：逐轮重合、未来并集覆盖、边际成本 MAE/秩相关；回放另报 Oracle 净收益恢复比例 |
| H5：联合准入是否胜过固定数目/纯概率 | 同一文件、同一候选树：AR、fixed、probability、ours、no_screen、renorm_screen、no_expert_cost、oracle_routes、小树穷举参考 | `replay.json`：每提交词的专家 visit 数、模型代价、按请求配对 CI。**不是实测加速比** |
| H6：调度和 mask 的开销能否接受 | 固定桶 1/2/4/8/12/16，纯张量祖先闭合、贪心包准入和 mask，CUDA Graph | `h6.json`：逐桶原始耗时、中位数/IQR，与 150 μs 目标比较；不包含引擎 KV/卷积状态事务 |

附带 `native_baseline`：同一个原生 vLLM 引擎配置下的 AR 与官方 DSpark 基线入口，扫描并发 1/2/4/8/16、上下文 512/2048/8192，输出端到端耗时、引擎时间戳可用时的 TTFT/TPOT、逐请求 token。每种模式使用独立进程，按随机 block 顺序运行，避免旧 CUDA Graph 和缓存污染。它不测我们尚未接入的完整加速流水线。

## 2. 相对原讨论方案，代码保守修正的地方

- **概率按祖先路径累乘。** 分子使用节点真正到达并通过的概率，不把条件通过率直接求和；兄弟概率总和必须 ≤1。独立 gate 的 sigmoid 经过兄弟质量投影，原值同时保存。这一投影本身也需检查校准。
- **BCE 不自动保证校准。** 草稿头训练、gate 训练、温度标定、最终测试用互不重叠的请求组。ECE/AUROC 是实测目标，不预设会通过。
- **“并集小”不等于 SRAM 常驻或零 HBM 流量。** H1 只能证明受控并集变化是否影响核延迟；MoE tile padding、占用率、L2 命中同样影响延迟。报告的专家数是逻辑流量代理，DRAM 归因仍需 Nsight Compute/Systems 计数器。
- **各 loop 的执行费用分别记账。** 不因物理权重共享，就把跨不同核执行的同一专家只收费一次。前后非循环层的候选路由只用已处理前缀的历史估计，不偷看候选的未来 Coda 路由。
- **草稿生成、筛查、精确重算都要付费。** 选择空树仍有已付出的草稿/筛查开销，不能保证自动刹车就一定消灭负加速。No-screen 对照不承担未执行的筛查/重算成本。
- **初版筛查是 native-top-K 与池的交集。** 不往原本没选的专家上强塞权重；这是方案中“池内重新路由”的保守变体。没有几何标定时默认 γ=1，不把猜出来的 γ 当最优缩放。接口保留 γ，另有 Renorm 消融。
- **Inkling 不只是标准 KV。** 官方实现还有逐 pass 的卷积状态、AttnRes/message bank。生产树验证必须把这些状态都作为事务处理，不能只拼 attention mask。
- **动态停止只管草稿。** 正式验证始终保留全部 loops、原生 K。近似状态只能存在于一次被丢弃的 scratch 请求里，幸存候选必须重新精确计算。

## 3. 当前边界，避免误读结果

`runtime.py` 的模型诊断刻意使用单请求、无 prefix cache、无 chunking 的 eager 全前缀执行，按实际 token 行检查对齐；其同步、额外路由核和重算都不用于测速。生成轨迹来自原生生成，之后以全前缀重算抽取特征；两条执行路径的逐词一致率会记录在 trace 中，不能据此宣称与增量 KV 位级等价。

H3 的 Inkling mask 真正不派发被丢弃的专家槽位；IFM 的 H3 先用零权重改动诊断保真度，原生派发仍可能读取这些专家，所以不用于“零额外读取”或速度结论。两者均只保存浅层诊断特征，整个 scratch 请求不提交。

`reference.py` 按每个候选自己的祖先路径精确重算，提供位置固定 Gumbel-Max 和逐词验证参考。它避免兄弟相互可见、近似状态晋升、截断后多提交等逻辑错误，但**不是优化后的树验证器**。当前没有将 WaveFront/LoopSpec 的逐轮推进、LoopAhead 中途早剪、Inkling 分支 KV/卷积回滚接进生产 vLLM；离线 fixed/probability 只能称为准入策略对照，不能写成这些论文的复现。

官方 DSpark 的端到端基线已经有入口；独立抽出 DSpark 的原始多 offset 草稿准确率还未实现。GSM8K/HumanEval+ 的完整任务评分、低比特下游配对质量比较，以及真正融合树验证的 **64 条 FP32/TF32-off 完全一致测试**属于生产引擎接入后的验收。现在的 CPU 符号测试、低精度路由 allclose、原生 dtype 全前缀参考测试都不能替代它。

## 4. 环境准备（以下 GPU 命令仅供未来在服务器执行）

本轮未执行本节命令。Inkling mask 核支持 SM100/SM120，优先 `pku_pro5000`；不要拿 A800 跑这个 NVFP4 实现。IFM 辅助路径可以用 A800。每次模型入口都会检查显卡进程/显存/利用率，获取协作锁后再次检查；没有空闲卡就立即退出，显式指定的卡忙时不会换到别的卡。

代码在本地分支 `orx/looped-moe-spec-inkling-first-hypothesis-probes`。**GitHub 推送被自动审批拦截，尚未发布本次提交**；仓库是公开仓库，需要用户明确确认后才能同步。下面的 clone 命令仅供发布完成后使用，当前以本地提交和项目产物中的源码快照为准。项目实验入口仍是 `bash scripts/run_experiment.sh`，任务由提交的 `configs/experiment.json` 决定，默认只有 Stage 0；项目运行器会把提交快照送到服务器。下述命令也便于人工在服务器诊断，当前不执行。

```bash
# 仅需手工检查时，在远端拿到同一提交的源码；不用于计算任务运输。
git clone --branch orx/looped-moe-spec-inkling-first-hypothesis-probes \
  https://github.com/WomderBoY/Loop-MoE.git loop-moe-spec
cd loop-moe-spec

export CONFIG_PATH=configs/loop_spec/inkling.json
bash scripts/setup_loop_spec_env.sh
export SPEC_PYTHON="$PWD/.venv-spec-inkling/bin/python"
export MODEL_DIR="$HOME/loop-spec-storage/models"

# 下载独立于训练/推理，revision 由 assets.lock.json 固定。
# 网络不佳时可先 export HF_ENDPOINT=https://hf-mirror.com
"$SPEC_PYTHON" scripts/download_loop_spec_models.py --models inkling --model-dir "$MODEL_DIR"

# 准备真正的训练/验证提示，不下载模型、不执行代码答案。
"$SPEC_PYTHON" scripts/prepare_loop_spec_prompts.py
```

Inkling 安装固定 commit 的官方 vLLM wheel，不追踪移动 nightly。IFM 的 xllm 固定 commit；IFM 环境单独创建，不修改此前实验环境。安装完保存 `resolved-requirements.txt`，每次运行保存版本、源码哈希、GPU UUID、配置、Git commit 和权重 manifest。直接复用无 manifest 的旧模型目录会标记为 `unversioned local cache`，不假称已锁定。当前还没有 GPU 安装/核编译验证；硬件、驱动或私有接口不兼容会明确失败，不静默改用 Python MoE 测速。

IFM 对应配置分别为 `configs/loop_spec/ifm_ouro.json` 和 `configs/loop_spec/ifm_huginn.json`；用该配置重跑 setup，下载 `--models ifm_ouro ifm_huginn`。传入 setup 输出的 xllm 路径：

```bash
CONFIG_PATH=configs/loop_spec/ifm_ouro.json bash scripts/setup_loop_spec_env.sh
export IFM_PYTHON="$PWD/.venv-spec-ifm_ouro/bin/python"
"$IFM_PYTHON" scripts/download_loop_spec_models.py \
  --models ifm_ouro ifm_huginn --model-dir "$MODEL_DIR"
# 将以下各命令的 config 换为 IFM 配置，并增加：
# --xllm-loop-dir "$PWD/.deps/xllm-loop"
```

## 5. 运行次序与当前授权范围

2026-12-03 最新安排：H1/H4/H6 第一轮已完成，用户恢复 H2→H3/H5；H6 优化后置。先读本页顶部本子实验范围，以下旧阶段命令用于单项运行备查。

`toolchain.lock.json` 固定 `libpython3.12-dev_3.12.3-1ubuntu0.18_amd64.deb`（5,683,894 字节）。已在本机以完整下载校验其 SHA256，并检查包内同时包含 `Python.h` 和 multiarch `pyconfig.h`。本机仅做源码/CPU 检查，修复后的 Linux C/CUDA 编译检查与模型运行仍待下次获准启动后执行。服务器运行的是没有 `.git` 的源码快照，元数据现优先使用运行器给定的提交号；手动运行无法读到 Git 时也会静默回退。

服务器第二次启动已成功解析全部 205 个锁定依赖，但官方 PyPI 的下载较慢。同一 `torch==2.14.0` CPython 3.12 wheel 的短样本测速中，官方源约 0.043 MiB/s，清华镜像约 3.27 MiB/s；镜像索引公布的 SHA256 与官方一致。安装脚本因此优先使用清华 PyPI 镜像，uv 限制为 8 个并发下载；镜像未同步的锁定版本（预检发现 `torchcodec==1.0.0`）回退到官方 PyPI。全部直接、间接依赖仍取同一份固定版本锁，vLLM 仍使用官方固定 commit wheel URL。该测速不能当作整套环境安装完成时间的保证。已完成的 uv 下载缓存可复用，运行环境仍在每次运行自己的目录中重新创建。

先 `nvidia-smi` 确认卡空闲，再设 `LOOP_GPU_INDEX`；入口会再次检查。默认 smoke 提示有 66 条，仅检查接线，不能拿它代替正式 benchmark。

```bash
# 一次 Stage 0：原生路由校验 -> H1 -> 采集 -> H4 -> H6，不训练头。
"$SPEC_PYTHON" -m loop_spec.cli --config configs/loop_spec/inkling.json \
  --stage stage0 --model-dir "$MODEL_DIR" --out-dir runs/spec-smoke

# 正式 Stage 0：逐物理层、逐 token 桶标定，真正的混合域提示。
"$SPEC_PYTHON" -m loop_spec.cli --config configs/loop_spec/inkling_full.json \
  --stage stage0 --model-dir "$MODEL_DIR" --out-dir runs/spec-full

# 仅训练小头；此入口不加载主模型。主干特征已离线保存。
"$SPEC_PYTHON" -m loop_spec.cli --config configs/loop_spec/inkling_full.json \
  --stage train --trace-dir runs/spec-full/traces --out-dir runs/spec-head

# 在同一留出请求上固定候选与真实/估计路由，同时采集筛查消融。
"$SPEC_PYTHON" -m loop_spec.cli --config configs/loop_spec/inkling_full.json \
  --stage candidates --model-dir "$MODEL_DIR" --trace-dir runs/spec-full/traces \
  --head runs/spec-head/draft_head.pt --out-dir runs/spec-candidates
```

没有头时 `candidates` 仍能生成后缀控制组，但采用显式标为“未标定”的概率，H3 不会被记成成功评测。候选文件带 SHA256，所有策略读取同一份。测试请求的真实 teacher token 和深层专家集只给评估器；准入器只接触浅层估计与门控概率。

成本导出需要全物理层、完整桶的 H1，缺测不外推。`--proposal-us` 可从 `h2.json` 的头+gate 耗时开始核算；还需加真实后缀查询等开销，`--screen-us`/`--recompute-us` 来自未来的实测。即使显式传零，也只是理想上界，不能成为端到端结论。

```bash
# shell 变量必须先填入实测值；未定义时命令会立即停止。
"$SPEC_PYTHON" scripts/calibrate_loop_spec_costs.py \
  --h1 runs/spec-full/h1.json --config configs/loop_spec/inkling_full.json \
  --proposal-us "${PROPOSAL_US:?填入实测值}" \
  --screen-us "${SCREEN_US:?填入实测值}" \
  --recompute-us "${RECOMPUTE_US:?填入实测值}" \
  --output runs/spec-costs.json

# 纯离线 CPU 回放，不加载模型，不申请 GPU。
"$SPEC_PYTHON" -m loop_spec.cli --config configs/loop_spec/inkling_full.json \
  --stage replay --events runs/spec-candidates/events.jsonl \
  --costs runs/spec-costs.json --out-dir runs/spec-replay

# 原生 AR/DSpark 墙钟基线；原生 dtype，输出不代表完整融合算法的加速。
"$SPEC_PYTHON" -m loop_spec.cli --config configs/loop_spec/inkling_full.json \
  --stage native_baseline --model-dir "$MODEL_DIR" \
  --trace-dir runs/spec-full/traces --out-dir runs/spec-native
```

导出的成本目前只覆盖 MoE，不含完整 attention/KV/卷积路径；其吞吐字段明确使用 `modeled_`。若 H1 曲线不单调、拟合差或斜率为负，先保留负证据，不能把它剪成好看的正斜率。H4 相关性低或 Oracle 净收益不为正，也不能强行报告“恢复 80%”。

后续在项目内登记 H2/H3/H5 等子实验时，保持固定入口不变；在子实验提交的配置里设置 `stage`，并通过 `inputs` 指向已完成运行的持久输出，例如：

```json
{
  "stage": "train",
  "inputs": {"trace_dir": "/远端持久目录/前一次运行/traces"}
}
```

这只是需要加入现有完整配置的字段片段。`inputs` 还支持 `head`、`events`、`costs`、`prompts`、`xllm_loop_dir`。不要把大权重、特征轨迹或 checkpoint 加入 Git。阶段改变后，也要同步更新运行卡的阶段计划。

## 6. 本机检查与待验收项

无需 ML 依赖即可执行配置校验、CPU 逻辑测试：

```bash
python3 -m loop_spec.cli --stage validate
python3 -m unittest tests/test_loop_spec_core.py tests/test_loop_spec_replay.py tests/test_loop_spec_preflight.py
# 小张量检查使用独立环境；不加载、训练或推理任何目标模型。
uv run --isolated --no-project --with torch --with numpy --with pytest \
  python -m pytest tests/test_loop_spec_core.py tests/test_loop_spec_tensor.py \
  tests/test_loop_spec_replay.py tests/test_loop_spec_preflight.py -q
```

第一轮 H1/H4/H6 已验证固定 wheel 安装、Triton 编译、原生 dtype 的满专家 mask 一致性与零专家输出、真实 token 行对齐以及对应微基准的 CUDA Graph 捕获。H2 的训练/门控数值和头计时由当前子实验验证，H3/H5 随后推进；官方 DSpark 兼容性及完整生产引擎验收仍待完成。已有算子/轨迹证据不替代完整端到端结论。

## 7. 官方实现依据与后续停止线

模型结构与 MTP 配置以[固定模型配置](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/config.json)为准；loop 状态、卷积和路由以[固定 vLLM loop 源码](https://github.com/vllm-project/vllm/blob/7cc0ac0135df0ec20c72bbc1819e8c8e8bcb9480/vllm/models/inkling2/nvidia/loop.py)与[MoE 源码](https://github.com/vllm-project/vllm/blob/7cc0ac0135df0ec20c72bbc1819e8c8e8bcb9480/vllm/models/inkling2/nvidia/moe.py)为准。IFM 使用[固定 xllm-loop 源码](https://github.com/ifm-ai/xllm-loop/tree/755c7b3a91081fe0f83500eabd53bd2490b8b745)。研究定位部分仍按原方案待专门论文核验，本文不新增“无人做过”等断言。

H1 若看不到可靠的并集延迟差，不应优先建设复杂调度器；H3 在 Top-2 上误杀明显，就加共享 ΔB 或停用初筛；H4 预测输给简单历史估计，就停止宣称浅层 router 是免费 Oracle；H5 的 Oracle 都没有收益，就应重新审视动机。只有这些探针过关，才接入完整逐轮流水、共享专家执行与 KV/卷积事务，然后做真正的端到端和任务质量验收。
