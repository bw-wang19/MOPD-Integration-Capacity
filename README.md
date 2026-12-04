# MOPD: Integration Capacity

Research package for *How Many Specialists Can One Student Absorb? Integration Capacity in Multi-Teacher On-Policy Distillation*.

**Start here:** [`output/research-explorer/mopd-multi-teacher-on-policy-distillation/2026-12-03/README.md`](output/research-explorer/mopd-multi-teacher-on-policy-distillation/2026-12-03/README.md)

## What is in this repository

| Path | Contents |
|---|---|
| `.../research_exploration.md` | Direction exploration, five candidates, recommendation |
| `.../verified_metadata.md` | arXiv metadata for 28 papers + per-claim verification against 11 full texts |
| `.../experiment_plan.md` | Hypotheses, K sweep, budget protocols, geometry and norm factors, instrumentation, stop-loss criteria |
| `.../idea_task_vector_rescaling.md` | Zero-cost teacher rescaling: claims A/B, E1/E2/E3, success and kill criteria |
| `.../HANDOFF.md` | Execution manual: controls, step order, artifact formats, stop conditions |
| `.../QUICKSTART.md` | Exact commands and acceptance numbers from clone to Step 2 |
| `.../DECISIONS.md` | Locked choices (verl, Qwen3, fp32 master, stochastic export) and TBD-at-run list |
| `.../configs/models.yaml` | Model choices: Qwen3-0.6B/1.7B/8B students; SmolLM3-3B for reproduction |
| `.../scripts/` | Skeletons: build_tasks, measure_norm, rescale, train_specialist, distill, w0, eval |
| `.../configs/tasks.yaml` | 16 Reasoning Gym tasks, stratified by response length |
| `.../configs/grid.yaml` | K grid, budget protocols P1/P2/P3, geometry sets, norm pre-flight |
| `.../scoring/teacher_scorer.py` | Teacher scoring interface; top-k and full-vocabulary KL reference implementation (self-tested) |
| `.../scripts/eval.py` | Metrics: transfer rate, macro/worst/seesaw, bootstrap CIs (self-tested) |
| `.../paper_skeleton.md` | Intro, method formulation, claim-to-experiment mapping |

## Not committed

- `raw/` — downloaded arXiv HTML snapshots (~7 MB, re-downloadable).
- `.openscience/`, `projects/` — local application state and unrelated work.

## Status

Planning and scaffolding only. No GPU has been used yet. The first experiment is the W0 pre-flight described in `experiment_plan.md` §11.4 (~10 GPU-hours), which decides whether task-vector norm is a causal factor or only a covariate.
