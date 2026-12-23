<div align="center">

# Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation

[![arXiv](https://img.shields.io/badge/arXiv-2612.36522-b31b1b)](https://arxiv.org/abs/2612.36522) [![Project](https://img.shields.io/badge/Project-Page-blue)](https://aim-uofa.github.io/MOPD-Bench) [![Code](https://img.shields.io/badge/Code-GitHub-orange)](https://github.com/aim-uofa/MOPD-Bench) [![Hugging Face](https://img.shields.io/badge/Hugging_Face-Models_%26_Data-yellow)](https://huggingface.co/mopdEvaluation)

</div>

**MOPD-Bench** is the official codebase for our study of multi-teacher on-policy distillation (MOPD) for practical capability consolidation across single-turn and multi-turn tasks.

## Overview

Multi-teacher on-policy distillation (MOPD) is widely deployed in frontier large language model post-training to consolidate domain-specialized reinforcement learning (RL) teachers into a single student at a fraction of the cost of joint RL. Yet academic OPD research remains dominated by single-teacher setups, and existing MOPD reports rely on differing backbones, teacher pools, data mixtures, and evaluation protocols.

To establish a controlled basis for comparison, we consolidate six frozen domain-specialized GRPO teachers into one student across three Qwen3.5 model scales, comparing **ten representative methods**—spanning three standard OPD baselines, four single-teacher OPD methods applied to MOPD, and three dedicated MOPD methods—under shared task sequences, decoding configurations, and optimization hyperparameters. Beyond final task scores, we track trajectory-level convergence, multi-domain stability, and stage-wise computational cost across **14 benchmarks** and **450 checkpoint evaluations** (**12,915.4 recorded TPU-hours**).

![Motivation and overview of our controlled study of multi-teacher on-policy distillation (MOPD).](assets/overview.png)

**Study overview.** Consolidating six domain-specialized GRPO teachers across single-turn and multi-turn domains into one student across three Qwen3.5 model sizes, 10 representative methods, 14 benchmarks, and 450 checkpoint evaluations (12,915.4 recorded TPU-hours).

Our evaluation yields three main findings:

- **Basic MOPD already approaches the teacher composite.** Standard OPD objectives nearly match the specialist teacher composite reference, with no more complex method consistently outperforming them.
- **Similar final scores mask large dynamics and cost gaps.** Comparable final accuracy conceals substantial differences in convergence speed, multi-domain training stability, and multi-teacher compute cost.
- **Single-turn parity contrasts with sharp multi-turn divergence.** Near-identical accuracy across single-turn benchmarks contrasts with sharp divergence and severe degradation on multi-turn agentic tasks.

This repository releases the unified training and evaluation platform—natively supporting both **NVIDIA GPUs** (PyTorch FSDP + vLLM) and **Google Cloud TPUs** (JAX / `torchax` + `vllm-tpu`, single-host and multi-host)—together with all 18 domain-specialized GRPO teachers and reproducible data pipelines.

## Main Results

![Table 1: Step-300 capability-consolidation results across 14 benchmarks and three Qwen3.5 model sizes.](assets/table1_step300.png)

**Table 1: Step-300 capability-consolidation results across 14 benchmarks and three Qwen3.5 model sizes.** Benchmark columns report mean ± SD at `T = 0.4` over 32 rollout seeds on AIME24, AIME25, and HMMT25 and 4 seeds elsewhere, while **Avg.** reports the 14-benchmark equal-weight mean ± SE. *Domain Teachers* combines the six frozen specialist GRPO teachers evaluated on their respective in-domain benchmarks. Indigo bold and underlining mark the highest and second-highest means among the 10 methods within each model size and column.

![Table 2: Trajectory of the 14-benchmark equal-weight average across all 15 checkpoints from step 20 to step 300.](assets/table2_trajectory.png)

**Table 2: Trajectory of the 14-benchmark equal-weight average across all 15 checkpoints (steps 20–300).** Spans 450 full-suite evaluations with 8 rollout seeds on competition math and 1 seed elsewhere. **AUC** reports the mean score across all 15 checkpoints, and model headers list multi-seed *Pretrained* and *Domain Teachers* references from Table 1.

## Benchmark Coverage

The study spans **3 model sizes**, **6 domains**, **30 multi-domain training runs**, **14 evaluation benchmarks**, and **450 checkpoint evaluations**, with repeated multi-seed evaluations (**32 seeds** for competition math and **4 seeds** for all other benchmarks on final checkpoints).

### Supported Models

- ✅ Qwen3.5-2B (`--size 2b`, paired with 6 frozen domain-specialist GRPO teachers)
- ✅ Qwen3.5-4B (`--size 4b`, paired with 6 frozen domain-specialist GRPO teachers)
- ✅ Qwen3.5-9B (`--size 9b`, paired with 6 frozen domain-specialist GRPO teachers)

### Supported Domains

- ✅ Mathematics — Rethinking-OPD DAPO Math, 17,917 problems (`math`)
- ✅ Code Generation — JustGRPO ACECode Hard, 20,822 problems (`code`)
- ✅ Instruction Following — IF_multi_constraints_upto5, 95,373 prompts (`instruction_following`)
- ✅ ALFWorld — 3,553 embodied text games, up to 50 turns (`alfworld`)
- ✅ WebShop — 1,000-product catalog & Lucene index, Goal IDs 500–6909, up to 15 turns (`webshop`)
- ✅ Search-QA — Search-R1 NQ + HotpotQA, 169,615 questions, up to 4 retrieval turns (`searchqa`)

### Supported Evaluation Benchmarks

- **Mathematics** (`--benchmarks math`)
  - ✅ GSM8K — 1,319 problems (`gsm8k`)
  - ✅ MATH500 — 500 problems (`math500`)
  - ✅ AIME24 — 30 competition problems (`aime24`)
  - ✅ AIME25 — 30 competition problems (`aime25`)
  - ✅ HMMT25 — 30 competition problems (`hmmt25`)
- **Code Generation** (`--benchmarks code`)
  - ✅ HumanEval+ — 164 problems (`humaneval_plus`)
  - ✅ MBPP+ — 378 problems (`mbpp_plus`)
  - ✅ LiveCodeBench v5 — 880 problems (`livecodebench_v5`)
  - ✅ LiveCodeBench v6 — 1,055 problems (`livecodebench_v6`)
- **Instruction Following** (`--benchmarks instruction_following`)
  - ✅ IFEval — 541 prompts (`ifeval`)
  - ✅ IFBench — 300 prompts (`ifbench`)
- **Multi-Turn Agentic Tasks**
  - ✅ ALFWorld — 140 `valid_seen` games across 6 sub-task categories (`alfworld`)
  - ✅ WebShop — 128 fixed evaluation goals, Goal IDs 0–499 (`webshop`)
  - ✅ Search-QA — 3,125 stratified questions across 7 QA datasets over a 21M-passage Wikipedia E5 index (`searchqa`)

### Supported Methods

- ✅ OPD (Sampled) — standard baseline, default (`--method vanilla_opd_sampled_token`)
- ✅ OPD (Student Top-K) — standard baseline (`--method vanilla_opd_student_topk`)
- ✅ OPD (Teacher Top-K) — standard baseline (`--method vanilla_opd_teacher_topk`)
- ✅ ExOPD — single-teacher OPD applied to MOPD (`--method exopd`)
- ✅ EOPD — single-teacher OPD applied to MOPD (`--method eopd`)
- ✅ AOPD — single-teacher OPD applied to MOPD (`--method aopd`)
- ✅ vOPD — single-teacher OPD applied to MOPD (`--method vopd`)
- ✅ Latent-MOPD — dedicated MOPD (`--method latent_mopd`)
- ✅ MOPD-Router — dedicated MOPD (`--method mopd_router`)
- ✅ TrustMOPD — dedicated MOPD (`--method trust_mopd`)

### Supported Backends

- ✅ NVIDIA GPU — Linux x86_64, PyTorch FSDP + vLLM + GPU FAISS FP16 (`scripts/*_gpu.sh`)
- ✅ Google Cloud TPU — `v4` / `v5e` / `v5p` / `v6e` / `v7x` single-host & multi-host, JAX / `torchax` + `vllm-tpu` + micro-batched CPU FAISS (`scripts/*_tpu.sh`)

The launchers handle on-demand Search-QA retrieval service startup/teardown, automatic Hugging Face weight export at every checkpoint, training-time validation, standalone evaluation, rollout recording, and cross-seed mean/standard deviation aggregation.

## Getting Started

All entry points are in [scripts/](scripts/). Run all commands in Bash from the repository root (`MOPD-Bench/`). By default, environments, datasets, models, logs, checkpoints, and evaluation reports are stored in the parent workspace directory (`../`); pass `--project-root /your/storage/path` to any script to relocate them.

### 1. Environment Setup

Provision either the NVIDIA GPU runtime or the Google Cloud TPU runtime.

**NVIDIA GPU** (Linux x86_64 with `conda` / `mamba` and a CUDA 12.x driver):

```bash
bash scripts/setup_env_gpu.sh
bash scripts/setup_env_gpu.sh --check
```

The installer builds an isolated environment at `../conda-envs/mopd_eval` containing Python 3.12, OpenJDK 11, CUDA 12.8 `nvcc`, PyTorch 2.10, vLLM 0.19, FlashAttention / FLA, Ray, FAISS, and all 14 benchmark graders. If GitHub Releases cannot be reached directly when downloading spaCy `en_core_web_sm`, export `HTTPS_PROXY` before running the script.

**Google Cloud TPU** (`v4` / `v5e` / `v5p` / `v6e` / `v7x`, single-host or multi-host):

```bash
# Single-host TPU VM:
bash scripts/setup_env_tpu.sh
bash scripts/setup_env_tpu.sh --check

# Multi-host Cloud TPU VM (execute across all workers on a shared workspace path):
gcloud compute tpus tpu-vm ssh <TPU_NAME> --zone=<ZONE> --worker=all \
  --command="cd /shared/mopd_workspace/MOPD-Bench && bash scripts/setup_env_tpu.sh"
```

### 2. Data and Models

Download, build, and SHA-256-verify all 6 training datasets and 14 evaluation benchmarks (including the 21M-passage Wikipedia Arrow corpus, 60 GiB `e5_Flat.index`, and WebShop Lucene index; ~180 GiB disk space required, resumable):

```bash
bash scripts/prepare_assets.sh --groups data --finalize
```

If you only need lightweight single-turn benchmarks (math, code, instruction following), run `bash scripts/prepare_assets.sh --groups single-turn,evalplus,nltk --finalize` instead.

Next, download the official pretrained Qwen3.5 student/reference base model (`2b`, `4b`, `9b`, or `all`), the `intfloat/e5-base-v2` retrieval encoder, and our released 6-domain GRPO teachers from [`mopdEvaluation`](https://huggingface.co/mopdEvaluation):

```bash
bash scripts/download_models.sh --size 2b --teacher-org mopdEvaluation
```

Base model downloads honor `HF_ENDPOINT` mirrors and `--hub modelscope`. If you place pre-downloaded teacher folders manually under `../models/teacher_models/Qwen3.5-<SIZE>-GRPO-{math,code,instruction_following,ALFWorld,WebShop,SearchQA}/`, verify them with `bash scripts/download_models.sh --size 2b --verify-teachers`. Omit `--teacher-org` if you only plan to evaluate pretrained models or existing checkpoints.

### 3. Training

Choose `--size` (`2b`, `4b`, `9b`) and `--method` from [Benchmark Coverage](#benchmark-coverage). `scripts/train_gpu.sh` and `scripts/train_tpu.sh` share an identical CLI:

```bash
# NVIDIA GPU (8 GPUs shown; adjust GPU_ID for fewer GPUs, e.g., GPU_ID=0):
GPU_ID=0,1,2,3,4,5,6,7 bash scripts/train_gpu.sh \
  --size 2b \
  --method vanilla_opd_sampled_token \
  --steps 300 \
  --save-every 20 \
  --keep-checkpoints 3 \
  --batch-size 32 \
  --lr 1e-6 \
  --run-name mopd_gpu_2b_vanilla
```

```bash
# Google Cloud TPU (single-host, or dispatch via gcloud --worker=all on multi-host slices):
bash scripts/train_tpu.sh \
  --size 2b \
  --method vanilla_opd_sampled_token \
  --steps 300 \
  --save-every 20 \
  --keep-checkpoints 3 \
  --batch-size 32 \
  --lr 1e-6 \
  --run-name mopd_tpu_2b_vanilla
```

By default, training rotates evenly across all 6 domains (`--domains math,code,instruction_following,alfworld,webshop,searchqa`) with `batch_size=32`, `temperature=1.0`, `top_k=32`, and output token caps of `16384` (`code`), `4096` (`math`, `instruction_following`), and `512` per turn (`alfworld`, `webshop`, `searchqa`). Methods requiring a frozen reference model (`exopd`, `mopd_router`, `trust_mopd`) automatically mount the matching pretrained base checkpoint, and the Search-QA E5/FAISS retrieval server (`http://127.0.0.1:18081/retrieve`) is started and stopped automatically.

Every saved checkpoint (`../checkpoints/<run-name>/global_step_<N>/`) automatically exports Hugging Face Safetensors weights under `actor/huggingface/`, so **no separate checkpoint conversion step is needed** prior to evaluation. Pass `--resume auto` to resume from the latest saved step, `--slim-old-checkpoints` to retain all historical HF weights while pruning older optimizer shards, `--val-every 20` to enable periodic validation, or `--dry-run` to audit paths and tokenizer hashes without launching workers. Per-step metrics and rollout traces are saved to `../train_details/<run-name>/`.

### 4. Evaluation

`scripts/eval_gpu.sh` and `scripts/eval_tpu.sh` evaluate trained checkpoints (`--model`), official pretrained base models (`--pretrained`), and domain GRPO teachers (`--teacher`) across all 14 benchmarks or any selected subset (`--benchmarks`). By default, competition math (`aime24,aime25,hmmt25`) uses **32 seeds** (`--comp-math-seeds 32`) and all other benchmarks use **4 seeds** (`--num-seeds 4`) at `temperature=0.4`.

#### Evaluating a Trained Checkpoint

```bash
GPU_ID=0,1,2,3,4,5,6,7 bash scripts/eval_gpu.sh \
  --model ../checkpoints/mopd_gpu_2b_vanilla/global_step_300 \
  --benchmarks all \
  --num-seeds 4 \
  --comp-math-seeds 32 \
  --run-name eval_2b_vanilla_step300
```

#### Evaluating Pretrained Base Models and Domain Teachers

```bash
# Pretrained base model across all 14 benchmarks:
GPU_ID=0,1,2,3,4,5,6,7 bash scripts/eval_gpu.sh \
  --pretrained --size 2b --benchmarks all --run-name eval_pretrained_2b

# Single domain teacher on its domain benchmarks (or pass '--teacher all --benchmarks all' for all 6 teachers):
GPU_ID=0,1,2,3,4,5,6,7 bash scripts/eval_gpu.sh \
  --teacher math --size 2b --benchmarks math --run-name eval_teacher_2b_math
```

#### Evaluating on Google Cloud TPU

```bash
# Single-host TPU (or pass via gcloud --worker=all on multi-host slices for automatic sharding & Host-0 merge):
bash scripts/eval_tpu.sh \
  --model ../checkpoints/mopd_tpu_2b_vanilla/global_step_300 \
  --benchmarks all \
  --num-seeds 4 \
  --comp-math-seeds 32 \
  --run-name eval_tpu_2b_vanilla_step300
```

Cross-seed means (`mean_percent`) and sample standard deviations (`std_percent`, `ddof=1`), timing breakdowns, and per-seed rollout trajectories are saved under `../results_eval/<run-name>/table.csv` and `../results_eval/<run-name>/report.json`.

## Acknowledgments

Our implementation builds on [SDAR](https://github.com/ZJU-REAL/SDAR), [veRL](https://github.com/volcengine/verl), [verl-agent](https://github.com/langfengQ/verl-agent), and [Self-Distillation-AgentRL](https://github.com/aim-uofa/Self-Distillation-AgentRL), and bundles pinned official graders from [IFBench](https://github.com/allenai/IFBench) and [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench). This repository is released under the [Apache License 2.0](LICENSE) (see [Notice.txt](Notice.txt)). We thank the authors and contributors of these projects and benchmark environments for their open-source work.

## 🖊️ Citation

If you find this work useful, please consider citing:

```bibtex
@misc{zhong2026benchmarkingmultiteacheronpolicydistillation,
      title={Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation}, 
      author={Linhao Zhong and Huanyi Zheng and Liyang Li and Xuehao Wang and Duochao Shi and Haokai Zhang and Jiuhe Shu and Xiaoman Li and Hao Chen and Jingdong Chen and Chunhua Shen},
      year={2026},
      eprint={2612.36522},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.36522}, 
}
```
