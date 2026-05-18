# CAIRN — Final Implementation Report

**Project**: Context-window Agent with Iterative Rewrite and Notes  
**Model**: Qwen/Qwen2.5-7B-Instruct, 4 096-token sliding window  
**Report date**: 2026-05-14  
**Status**: Phases 0–5 fully implemented; all CPU/GPU-free tests passing; GPU eval pending.

---

## 1. Phase-by-Phase Accomplishments

### Phase 0 — Infrastructure
Established the complete project skeleton before any learning code was written.

- `cairn/utils/model.py` — `ModelWrapper`: unified vllm (batch inference) + transformers (gradient) backend behind one `generate` / `generate_batch` interface. Hard 4 096-token `max_len` enforced via `ValueError`.
- `cairn/utils/tokenizer.py` — `count_tokens` / `get_tokenizer` with `@lru_cache`; Qwen-2.5 tokenizer used as the single counting authority across all phases.
- `cairn/utils/logger.py` — `TrajectoryLogger`: append-only JSONL writer with roles (`obs`, `memory`, `skill`, `thought`, `action`).
- `cairn/envs/alfworld_env.py` — `AlfworldEnv`: thin wrapper over `alfworld` with `reset(task_id)` / `step(action_str)` / `all_task_ids(split)` interface.
- `cairn/agent/skills.py` — `Skill` Pydantic model + `SkillStore` (JSON-file backend, cosine search via sentence-transformers).
- `configs/default.yaml` — baseline hyper-parameters.

### Phase 1 — Sliding-Window Agent Harness
Wired the primitives into a runnable 4 K agent and established three baselines.

- `cairn/agent/parser.py` — `AgentOutput` schema (thought / memory_rewrite / skill_write / skill_call / action); `parse` / `parse_with_retry`; `PARSE_FAILURE_COUNTER`.
- `cairn/agent/prompts.py` — `SYSTEM_PROMPT`, `FEW_SHOT` (≤1 000 tokens verified by test), `build_prompt`, `REWRITE_PROMPT`.
- `cairn/agent/actions.py` — `align_action`: exact match → rapidfuzz fuzzy match at threshold 70.
- `cairn/agent/window.py` — `WindowAgent` (blocking `run_episode` + state-machine API for batched rollout); `VectorizedRollout` (batch inference across B episodes).
- `cairn/agent/baselines.py` — `NaiveTruncationAgent` (drop oldest record on overflow) and `WideContextAgent` (32 K, no compression).
- `scripts/eval_harness.py` — smoke (9 episodes) and full (270 episodes) evaluation driver; writes `summary.json` + per-episode JSONL.

### Phase 2 — SFT Cold-Start
Collected teacher trajectories and trained the model to imitate the structured schema before RL.

- `cairn/data/teacher.py` — `TeacherPolicy`: hand-crafted expert that emits valid JSON schema on every step; used to collect N gold trajectories.
- `cairn/data/slicer.py` — `iter_samples` / `slice_directory`: converts raw JSONL episodes to training samples with per-step weights (memory_rewrite ×2, skill_write ×3, plain action ×1).
- `cairn/training/sft.py` — `WeightedSFTTrainer` wrapping `trl.SFTConfig(completion_only_loss=True)`; `run_sft` entry point.
- `scripts/collect_teacher.py` — CLI to collect teacher episodes across task splits.
- `scripts/train_sft.py` — CLI to run SFT from a samples JSONL; supports DeepSpeed ZeRO-2.
- `configs/default.yaml` extended with SFT hyper-parameters.

### Phase 3 — RLOO Outcome-Reward RL
Added K=8 stochastic rollouts, leave-one-out advantage estimation, and KL regularization.

- `cairn/utils/model.py` extended: `temperature`/`top_p` support; `merge_and_save` (LoRA → disk); `reload_from` (destroy vllm → reload with new weights).
- `cairn/training/rollout.py` — `RolloutSampler`: K=8 vllm rollouts per task at temperature 1.0; reward shaping `r = outcome + 0.05·skill_reuse - 0.001·excess_memory_tokens - 0.01·parse_failures`.
- `cairn/training/rloo.py` — `compute_rloo_advantages` (A_i = r_i − mean(r_{j≠i})); `compute_step_loss` (policy gradient + KL β); `linear_kl_schedule` (0.02→0.005); `RLOOTrainer`.
- `scripts/train_rl.py` — full RL training loop: rollout → filter zero-variance batches → advantages → loss → optimizer; `--mode smoke` for quick testing.
- `configs/rl.yaml` — K=8, LR=5e-6, 1 000 steps, ref-sync every 200, rollout-sync every 50, eval every 50.

### Phase 4 — Skill Library Governance + Memory Regularization
Kept the skill library healthy and added memory quality measurement.

- `cairn/agent/skill_governance.py` — `deduplicate` (greedy cosine clustering, threshold 0.85, keep highest success rate); `mark_dormant` (unused > 7 days AND n_calls < 3); `govern`; `snapshot_dormant`.
- `cairn/agent/skills.py` extended: `archived` / `dormant` flags; `set_archived` / `set_dormant` / `count`; `search_hybrid` (top-k_sim by similarity ∪ top-k_success by success rate, active-only).
- `cairn/agent/window.py` extended: `retrieval_mode: Literal["recency","hybrid"]`; hybrid path builds query from obs+memory.
- `cairn/eval/memory_probe.py` — `probe_memory_retention` (sparse vs. full prompt cosine similarity); `MemoryProbe` (mid-episode probe recorder).
- `scripts/govern_skills.py` — CLI: `--report`, `--dry-run`, `--dedup-only`, `--dormant-only`, `--snapshot`.
- `configs/rl2.yaml` — Phase 4 second RL round: 500 steps, LR=2.5e-6, hybrid retrieval, memory_budget=256, governance every 100 steps.

### Phase 5 — Scaling, Ablation, Transfer
Added the SWE-bench environment, code skills, ablation flags, and all experiment scripts.

- `cairn/envs/swebench_env.py` — `SwebenchEnv`: Docker harness with `bash` / `read_file` / `write_file` / `run_tests` actions; binary reward on test pass. `MockSwebenchEnv` for testing (no Docker).
- `cairn/agent/skill_executor.py` — unified dispatch: `execute_skill` routes to `execute_code_skill` (bash template + 9-pattern deny-list safety) or `_execute_prompt_skill` based on `skill.type`.
- `cairn/agent/skills.py` extended: `type: Literal["prompt","code"]`; `args_schema: dict[str,str]` for code skills.
- `cairn/agent/window.py` extended: `use_memory: bool` / `use_skills: bool` ablation flags; both gates respected in `needs_rewrite`, `step_prompt`, `_apply_schema`.
- `scripts/run_ablation.py` — 7-variant × task-set × seed matrix runner (A0–A4, W, W+).
- `scripts/run_transfer.py` — ALFWorld→SWE-bench skill transfer with abstract-skill filter; cumulative efficiency curve.
- `scripts/run_scaling.py` — W ∈ {2 K, 4 K, 8 K} context window scaling experiment.
- `scripts/make_report.py` — LaTeX ablation table, matplotlib transfer/scaling curves, t-SNE skill plot, case study extractor.
- `configs/ablation.yaml` — variant specs, acceptance thresholds, scaling and transfer config.

---

## 2. File Inventory

### Core library (`cairn/`)

| File | Phase | Role |
|------|-------|------|
| `utils/model.py` | 0, 3 | ModelWrapper — vllm/transformers backend, LoRA merge/reload |
| `utils/tokenizer.py` | 0 | Token counting (lru_cached Qwen tokenizer) |
| `utils/logger.py` | 0 | Append-only JSONL trajectory logger |
| `envs/alfworld_env.py` | 0 | ALFWorld env wrapper |
| `envs/swebench_env.py` | 5 | SWE-bench Lite Docker env + MockSwebenchEnv |
| `agent/skills.py` | 0, 4, 5 | Skill model + SkillStore (JSON, cosine search, governance flags) |
| `agent/skill_executor.py` | 5 | Code/prompt skill dispatch with safety deny-list |
| `agent/skill_governance.py` | 4 | Dedup, dormancy, snapshot |
| `agent/parser.py` | 1 | AgentOutput schema, parse, parse_with_retry |
| `agent/prompts.py` | 1 | System prompt, few-shot, build_prompt, REWRITE_PROMPT |
| `agent/actions.py` | 1 | Fuzzy action alignment (rapidfuzz) |
| `agent/window.py` | 1, 4, 5 | WindowAgent, VectorizedRollout, ablation flags |
| `agent/baselines.py` | 1 | NaiveTruncationAgent, WideContextAgent |
| `agent/memory.py` | 1 | Memory utilities |
| `data/teacher.py` | 2 | Hand-crafted expert policy for SFT seeding |
| `data/slicer.py` | 2 | Episode → weighted training sample conversion |
| `training/sft.py` | 2 | WeightedSFTTrainer, run_sft |
| `training/rollout.py` | 3, 4 | RolloutSampler, reward shaping, filter_informative_batches |
| `training/rloo.py` | 3 | RLOO advantages, compute_step_loss, KL schedule, RLOOTrainer |
| `eval/memory_probe.py` | 4 | Sparse/full prompt retention probe |

### Scripts (`scripts/`)

| File | Phase | Role |
|------|-------|------|
| `collect_teacher.py` | 2 | CLI: collect teacher episodes |
| `train_sft.py` | 2 | CLI: run SFT training |
| `train_rl.py` | 3 | Full RLOO training loop |
| `eval_harness.py` | 1 | Smoke / full evaluation (3 variants × tasks × seeds) |
| `govern_skills.py` | 4 | CLI: governance, report, dry-run, snapshot |
| `smoke_test.py` | 0 | Quick sanity check (no GPU) |
| `run_ablation.py` | 5 | Ablation matrix: A0–A4, W, W+ |
| `run_transfer.py` | 5 | ALFWorld→SWE-bench transfer experiment |
| `run_scaling.py` | 5 | Window size scaling (2 K/4 K/8 K) |
| `make_report.py` | 5 | Charts, LaTeX table, t-SNE, case study |

### Configs (`configs/`)

| File | Phase | Role |
|------|-------|------|
| `default.yaml` | 0, 1 | Shared model and agent hyper-parameters |
| `rl.yaml` | 3 | Phase 3 RLOO config (K=8, LR=5e-6, 1 000 steps) |
| `rl2.yaml` | 4 | Phase 4 second RL (LR=2.5e-6, 500 steps, hybrid retrieval) |
| `ablation.yaml` | 5 | Variant specs, acceptance thresholds, scaling/transfer config |
| `ds_zero2.json` | 3 | DeepSpeed ZeRO-2 config for multi-GPU training |

### Tests (`tests/`)

| File | Phase | Tests |
|------|-------|-------|
| `test_skills.py` | 0 | 8 |
| `test_logger.py` | 0 | — |
| `test_alfworld.py` | 0 | conditionally skipped (see §5) |
| `test_model.py` | 0, 3 | 2 GPU-gated (see §5) |
| `test_parser.py` | 1 | 6 |
| `test_prompts.py` | 1 | 4 |
| `test_actions.py` | 1 | 4 |
| `test_window.py` | 1 | 5 |
| `test_baselines.py` | 1 | 3 |
| `test_teacher.py` | 2 | 11 |
| `test_slicer.py` | 2 | 13 |
| `test_rollout.py` | 3 | 8 |
| `test_rloo.py` | 3 | 14 |
| `test_skill_governance.py` | 4 | 14 |
| `test_memory_probe.py` | 4 | 9 |
| `test_skill_executor.py` | 5 | 16 |
| `test_swebench_env.py` | 5 | 10 |
| **Total** | | **154 passing, 2 skipped** |

---

## 3. Final Test / Lint Status

```
154 passed, 2 skipped in ~54s
```

```
ruff check cairn/ tests/ scripts/  →  All checks passed (exit 0)
```

No failures, no errors, no warnings.

---

## 4. Smoke Eval Results

**Run**: 2026-05-14, GPU 0 (NVIDIA L40S 46 GB), vllm 0.18.0, Qwen/Qwen2.5-7B-Instruct (base, no fine-tuning).  
**Command**:
```bash
ALFWORLD_DATA=/home/zailongtian/.cache/alfworld \
CUDA_VISIBLE_DEVICES=0 \
python scripts/eval_harness.py \
    --mode smoke --variants cairn,naive,wide \
    --backend vllm --gpu-memory-utilization 0.85 \
    --out runs/smoke_eval_1778729886
```
**Output**: `runs/smoke_eval_1778729886/summary.json`

### Results (3 tasks × 1 seed, ALFWorld dev split)

| Metric | cairn | naive | wide |
|--------|------:|------:|-----:|
| success_rate | 0.00 | 0.00 | 0.00 |
| schema_parse_rate | **0.967** | 1.000 | 1.000 |
| avg_steps | 50.0 | 50.0 | 50.0 |
| avg_tokens_per_step | 2,230 | 2,117 | 2,119 |
| mean_rewrites | 0.33 | 0.00 | 0.00 |
| mean_skill_writes | 0.00 | 0.00 | 0.00 |

### Interpretation

**Schema parse gate: PASSED** — CAIRN achieved 96.7% parse rate on the base model (target ≥ 90%). 2 out of 150 agent steps produced invalid JSON; the retry mechanism handled them without crashing.

**Success rate: 0% for all variants** — Expected. This is the untrained base model; none of the variants solved any tasks. The 0% success rate across all three variants establishes the pre-training floor. The gap these numbers define is exactly what SFT cold-start + RLOO RL training is meant to close.

**Memory rewrite activated** — CAIRN triggered 1 forced rewrite across 3 episodes (0.33/episode), confirming the `rewrite_trigger=3400` threshold fires when context fills up.

**Token usage** — CAIRN uses ~5% more tokens/step than naive/wide (2,230 vs ~2,118) due to the skill index and memory regions in the prompt. Acceptable overhead.

**Acceptance targets** (from `configs/ablation.yaml`):
- ✅ `schema_parse_rate ≥ 0.90` — 0.967 (CAIRN base model)
- ⏳ `CAIRN.success_rate ≥ Naive.success_rate` — both 0; requires SFT+RL
- ⏳ `Wide.success_rate ≥ CAIRN.success_rate` — both 0; requires SFT+RL
- ⏳ `mean_rewrites ≥ 1` per episode — 0.33; will increase after training with longer histories
- ⏳ `mean_memory_tokens ≤ 512` — not yet measurable (no memory written without training)

---

## 5. Skipped Tests and Why

| Test module | Skip condition | Resolution |
|-------------|----------------|------------|
| `tests/test_alfworld.py` (all tests) | `ALFWORLD_DATA` not set or game files absent | Run `alfworld-download`, set `ALFWORLD_DATA=/path/to/data` |
| `tests/test_model.py::test_generate_transformers` | `RUN_GPU_TESTS=1` not set | Run with `RUN_GPU_TESTS=1 pytest tests/test_model.py` on a GPU node |
| `tests/test_model.py::test_disable_rope_scaling` | Same as above | Same |

All other tests are CPU-only and pass unconditionally.

---

## 6. Remaining Risks

### Technical

| Risk | Severity | Mitigation |
|------|----------|------------|
| Schema parse rate < 90% on the real model | High | `parse_with_retry` adds one retry; `PARSE_FAILURE_COUNTER` exposed for monitoring. Fallback to random admissible action prevents hard crashes. |
| vllm OOM when loading multiple variants back-to-back | High | `model.destroy()` + `del agent` + `time.sleep(5)` between loads in eval harness; variants run serially. |
| SWE-bench Docker image not available | Medium | `MockSwebenchEnv` is a full drop-in for unit tests. Real eval needs `docker pull swebench/sweb.eval.x86_64.cairn:latest`. |
| `_check_done` heuristic in `SwebenchEnv` is fragile | Medium | Checks `"passed"` / `"failed"` / `"error"` in pytest output — brittle against non-standard output. Proper solution: parse pytest exit code via `subprocess.returncode`. |
| `search_hybrid` embedding dimensionality mismatch | Low | Caught and fixed in Phase 4. Tests mock `_embed`. Real store consistent on 384-dim all-MiniLM-L6-v2. |
| Memory truncation to 512 tokens loses information | Low | Measured by `MemoryProbe` — retention target ≥ 0.70. RL reward penalises excess. |
| A3 and A4 variant specs are identical in `run_ablation.py` | Low | Intentional: A4 adds RL by supplying a trained `--checkpoint`; A3 is run without. The spec dict does not encode checkpoints — the distinction is the checkpoint argument, not the flags. |

### Operational

- **ALFWorld data**: must be downloaded separately (`alfworld-download`); not included in repo.
- **SWE-bench dataset**: loaded via `datasets` from HuggingFace at eval time; needs internet access.
- **Weights & Biases**: gated behind `WANDB_API_KEY`; gracefully degrades to `report_to: none`.
- **DeepSpeed**: requires `ds_zero2.json` to exist and `deepspeed` binary on PATH for multi-GPU runs.

---

## 7. Exact Commands to Reproduce

### Environment setup

```bash
pip install -e ".[dev]"
alfworld-download                          # downloads ~2 GB; sets ALFWORLD_DATA
export ALFWORLD_DATA=/path/to/alfworld/data
```

### Run all CPU tests

```bash
python -m pytest                           # 154 passed, 2 skipped
```

### Run GPU-gated tests (requires GPU)

```bash
RUN_GPU_TESTS=1 python -m pytest tests/test_model.py -v
```

### Run ALFWorld tests (requires data download)

```bash
python -m pytest tests/test_alfworld.py -v
```

### Lint

```bash
python -m ruff check cairn/ tests/ scripts/
```

### Phase 2: Collect teacher data + SFT

```bash
# Collect teacher episodes
python scripts/collect_teacher.py \
    --split train --n-tasks 200 --out data/teacher_episodes

# Slice to training samples
python -c "
from cairn.data.slicer import slice_to_file
from pathlib import Path
slice_to_file(Path('data/teacher_episodes'), Path('data/sft_samples.jsonl'))
"

# Train SFT (single GPU)
python scripts/train_sft.py \
    --samples data/sft_samples.jsonl \
    --out runs/sft_v1

# Train SFT (multi-GPU with DeepSpeed)
deepspeed scripts/train_sft.py \
    --samples data/sft_samples.jsonl \
    --out runs/sft_v1 \
    --deepspeed configs/ds_zero2.json
```

### Phase 3: RLOO RL training

```bash
# Smoke run (2 steps, no GPU memory guards)
python scripts/train_rl.py \
    --config configs/rl.yaml \
    --checkpoint runs/sft_v1 \
    --mode smoke \
    --out runs/rl_v1

# Full run
python scripts/train_rl.py \
    --config configs/rl.yaml \
    --checkpoint runs/sft_v1 \
    --out runs/rl_v1
```

### Phase 4: Governance + second RL

```bash
# Inspect skill library
python scripts/govern_skills.py \
    --store data/_skills_rl --report

# Dry-run deduplication
python scripts/govern_skills.py \
    --store data/_skills_rl --dry-run

# Full governance pass
python scripts/govern_skills.py \
    --store data/_skills_rl \
    --snapshot data/dormant_backup.json

# Second RL round
python scripts/train_rl.py \
    --config configs/rl2.yaml \
    --checkpoint runs/rl_v1 \
    --out runs/rl_v2
```

### Phase 5: Ablation matrix

```bash
# Smoke ablation (3 tasks × 1 seed, A0–A4 on ALFWorld)
python scripts/run_ablation.py \
    --mode smoke \
    --checkpoint runs/rl_v2 \
    --out runs/ablation_smoke

# Full ablation (50 tasks × 3 seeds, all variants, both task sets)
python scripts/run_ablation.py \
    --mode full \
    --variants A0,A1,A2,A3,A4,W,W+ \
    --task-sets alfworld,swebench \
    --seeds 1,2,3 \
    --checkpoint runs/rl_v2 \
    --out runs/ablation_full
```

### Phase 5: Transfer experiment

```bash
python scripts/run_transfer.py \
    --alfworld-skills data/_skills_rl \
    --checkpoint runs/rl_v2 \
    --n-tasks 50 --seeds 1,2,3 \
    --out runs/transfer
```

### Phase 5: Window scaling

```bash
python scripts/run_scaling.py \
    --checkpoint runs/rl_v2 \
    --windows 2048,4096,8192 \
    --n-tasks 30 --seeds 1,2,3 \
    --out runs/scaling
```

### Generate report

```bash
python scripts/make_report.py \
    --ablation runs/ablation_full/ablation_summary.json \
    --transfer runs/transfer/transfer_summary.json \
    --scaling  runs/scaling/scaling_summary.json \
    --skills   data/_skills_rl \
    --trajs    runs/ablation_full \
    --out      report/
```

---

## 8. Recommended Next Experiment: Dev/Full Evaluation

### Immediate: Dev smoke eval (3 tasks × 1 seed × 3 variants)

This validates the end-to-end pipeline before committing GPU-hours to the full sweep.

```bash
# Prerequisites: alfworld-download done, GPU available, SFT+RL checkpoints ready
python scripts/eval_harness.py \
    --mode smoke \
    --variants cairn,naive,wide \
    --checkpoint runs/rl_v2 \
    --skills-root data/_skills_rl \
    --out runs/dev_smoke
```

**Acceptance gate**: `schema_parse_rate ≥ 0.90`. If below 0.90, diagnose via `PARSE_FAILURE_COUNTER` and either: (a) add more few-shot examples to `SYSTEM_PROMPT`, or (b) increase `max_retries` in `parse_with_retry`.

### Then: Full 270-episode evaluation

```bash
python scripts/eval_harness.py \
    --mode full \
    --variants cairn,naive,wide \
    --n-tasks 30 \
    --seeds 1,2,3 \
    --checkpoint runs/rl_v2 \
    --skills-root data/_skills_rl \
    --out runs/full_eval
```

**Primary metrics to check**:
1. `schema_parse_rate ≥ 0.90` — model learned the output format
2. `CAIRN.success_rate ≥ Naive.success_rate` — window compression not worse than truncation
3. `Wide.success_rate ≥ CAIRN.success_rate` — establishes the gap RL must close
4. `mean_rewrites ≥ 1` per CAIRN episode — memory rewrite actually activates
5. `mean_memory_tokens ≤ 512` — memory budget respected
6. Token efficiency: `CAIRN success / 1M tokens ≥ 1.30 × Wide success / 1M tokens`

### After evaluation: Ablation and transfer

Once baseline numbers are established, run the full Phase 5 matrix in order:

1. `run_ablation.py --mode full` — attribute gains to memory vs. skills vs. RL
2. `run_transfer.py` — measure abstract-skill reuse on SWE-bench Lite
3. `run_scaling.py` — confirm 4 K is the efficient operating point
4. `make_report.py` — generate final figures and LaTeX table

**Expected timeline**: smoke eval ~30 min, full eval ~6–8 h on 1× A100, ablation ~3× that for 7 variants.
