# Looped MoE 自投机解码第一阶段实验运行指南（Phase 1）

本指南对应研究设计文档 [moe-loop-spec-observations-and-experiments-2026-12-05.md](moe-loop-spec-observations-and-experiments-2026-12-05.md) 的**第一阶段实验**，覆盖：

- **E1**：Inkling-2-Mini 原生 AR 与官方 DSpark（`block_size=8`、1 anchor + 7 draft slots，通过官方 `num_speculative_tokens_per_batch_size` 扫描 `k=1,2,4,7`）在 CUDA Graph 下的真实墙钟延迟、greedy 与保持目标分布的采样验证（`T=0.6`）、逐位置**盈亏平衡相图（Break-even Phase Diagram）**，以及 `batch=1,2,4,8,16` 饱和与搭便车双重相变。
- **E2**：在数学（GSM8K）、代码（MBPP）、普通文本/问答（Dolly）三类自然提示（共 96 条、生成 128 token）的**原生增量路径**上复核 `layer 17` 等核心层跨 loop 发散、边际频率空模型对照与正误草稿路由差异。
- **E6**：在完全一致的草稿链与接受率下，横向对比 **Inkling（$R=3$，6P+12C+6C，128 选 8）**、**IFM Ouro（$R=4$，0P+28C+0C，25 选 2）**、**IFM Huginn（$R=8$，8P+12C+8C，25 选 2）** 三个模型的**范式 A（横向齐步验证）**与**范式 B（斜向波前推进，含真实拒绝断流与重填气泡）**每最终提交 token 的专家加载次数、专家权重字节数及基于真实 CUDA Graph 内核测时的建模耗时。
- **E7**：验证期专家并集的三元尸检拆解（主干必选 / 正确草稿有效增量 / 错误草稿无效陪跑）、控制槽位深度与草稿置信度后的“错词乱投医”检验、浅层 Loop 1（及 Huginn Loop 1–4）无损中途止损（Mid-Loop Shedding）帕累托曲线，以及 greedy + 位置固定 Gumbel-Max 采样的 **100% 数学无损性校验**。
- **E8 第二部分**：同解码位置 Top-8 候选词在核心层与 Coda 层的边际专家增量 $\Delta |S|$ 组内方差与跨位置方差拆解。

---

## 1. 四条可并行 GPU 任务划分

第一阶段拆分为 4 个完全独立、可在 4 张空闲显卡上同时运行的任务（内置基于 `nvidia-smi` + `fcntl.flock` 的 `GPULock`，**绝不触碰他人已占用显卡**；若当前空闲卡不足 4 张，后启动的同源任务会礼貌排队等待先启动的兄弟任务释放显卡）：

| 任务 | 配置文件 | 目标模型 | 覆盖实验 | 推荐显卡 |
| --- | --- | --- | --- | --- |
| **Track 1** | `configs/loop_spec/phase1_e1_inkling.json` | `Inkling-2-Mini` | E1（AR vs DSpark k=1/2/4/7，greedy + T=0.6，batch 1–16，SM120 微基准） | `pku_pro5000` (SM120) |
| **Track 2** | `configs/loop_spec/phase1_trace_inkling.json` | `Inkling-2-Mini` | 96 条统一原生增量轨迹 + E2 + E6 + E7 + E8 Part 2 + batch 1–16 路由饱和 | `pku_pro5000` (SM120) |
| **Track 3** | `configs/loop_spec/phase1_ifm_ouro.json` | `IFM Ouro-MoE` ($R=4$) | 96 条增量轨迹 + E2 + E6 + E7 + E8 Part 2 + Triton 微基准 | `pku_pro5000` 或 `pku_A800` |
| **Track 4** | `configs/loop_spec/phase1_ifm_huginn.json` | `IFM Huginn-MoE` ($R=8$) | 96 条增量轨迹 + E2 + E6 + E7（含 Loop 1–4 止损）+ E8 Part 2 + Triton 微基准 | `pku_pro5000` 或 `pku_A800` |

---

## 2. 本机 Mac 轻量检查（禁止跑模型训练/推理）

```bash
python3 -m loop_spec.cli --config configs/loop_spec/phase1_e1_inkling.json --stage validate
python3 -m loop_spec.cli --config configs/loop_spec/phase1_trace_inkling.json --stage validate
python3 -m loop_spec.cli --config configs/loop_spec/phase1_ifm_ouro.json --stage validate
python3 -m loop_spec.cli --config configs/loop_spec/phase1_ifm_huginn.json --stage validate
python3 -m unittest tests/test_phase1_analysis.py tests/test_loop_spec_core.py tests/test_loop_spec_preflight.py -v
```

---

## 3. 服务器环境配置与模型下载

### 3.1 国内镜像与公共存储环境变量（`pku_pro5000` / `pku_A800` / AutoDL / 智星云）

```bash
export HF_ENDPOINT=https://hf-mirror.com
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
# pku 服务器默认自动识别 /data1/shared/$USER；租用 AutoDL/智星云时可自定义：
export STORAGE_BASE="${STORAGE_BASE:-/data1/shared/$USER}"
export MODEL_DIR="$STORAGE_BASE/hf_models"
export XLLM_LOOP_DIR="$STORAGE_BASE/xllm-loop"
```

### 3.2 下载全部三个模型（支持断点续传与 ModelScope 加速）

`pku_pro5000` 上三个模型及 `mtp.safetensors` 已缓存在 `/data1/shared/wangbangyuan/hf_models`。若在全新云主机（AutoDL/智星云）部署：

```bash
ASSETS=inkling2_mini,ifm_ouro,ifm_huginn bash scripts/download_assets.sh
# 或使用固定 revision 校验下载脚本：
python3 scripts/download_loop_spec_models.py --models inkling ifm_ouro ifm_huginn --model-dir "$MODEL_DIR"
```

### 3.3 配置 Inkling 与 IFM 隔离环境

```bash
# Inkling（锁定 vLLM 0.35.0rc1+g7cc0ac013 + NVFP4 SM120 依赖，清华源 + 官方回退）
CONFIG_PATH=configs/loop_spec/phase1_e1_inkling.json bash scripts/setup_loop_spec_env.sh

# IFM Ouro / Huginn（若已存在 $HOME/loop-moe-env 自动复用，否则独立建 venv 并固定 xllm-loop）
CONFIG_PATH=configs/loop_spec/phase1_ifm_ouro.json bash scripts/setup_loop_spec_env.sh
```

---

## 4. 运行命令

### 单任务运行

```bash
bash scripts/run_phase1_manual.sh e1_inkling
bash scripts/run_phase1_manual.sh trace_inkling
bash scripts/run_phase1_manual.sh ifm_ouro
bash scripts/run_phase1_manual.sh ifm_huginn
```

### 多张空闲 GPU 同步并行运行全部 4 条任务

```bash
bash scripts/run_phase1_manual.sh all_parallel
```

若要限定特定空闲卡（例如只允许使用 2、3、4、5 号空闲卡），可在启动前导出 `CUDA_VISIBLE_DEVICES=2,3,4,5` 或为单条命令指定 `LOOP_GPU_INDEX=<id>`。

---

## 5. 主要产物说明

每次运行在 `$STORAGE_BASE/runs/<RUN_ID>/` 生成：

- **Track 1 (`phase1_e1`)**：`e1_summary.json`、`e1_worker_<mode>.json`、`e1_inkling_hw_cost_model.json`、`provenance.json`。
- **Track 2 (`phase1_inkling_trace`)**：`phase1_inkling_summary.json`、`e2_inkling.json`、`e6_inkling.json`、`e7_inkling.json`、`e8_part2_inkling.json`、`e1_batch_routing_saturation.json`、`inkling_hw_cost_model.json`、`traces/*.pt`（含每层每轮路由、门控熵/余量、Loop 1 浅层特征、DSpark 概率与验证标签，可直接供第二阶段 E3/E4/E5 复用）。
- **Track 3 / 4 (`phase1_ifm`)**：`phase1_ifm_{ouro,huginn}_summary.json`、`e2_*.json`、`e6_*.json`、`e7_*.json`、`e8_part2_*.json`、`*_hw_cost_model.json`、`traces/*.pt`。
