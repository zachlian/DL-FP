# AI Usage Declaration (required by the TA, item F)

Log every use of AI tools: tool, purpose, where the output ended up. This feeds the final slides.

| Date | Tool | Purpose | Where |
|---|---|---|---|
| 2026-12-10 | Claude Code (Claude Opus 5.5) | Read TA rules, draft the project plan and schedule | `PLAN.md` |
| 2026-12-10 | Claude Code (Claude Opus 5.5) | Set up environment, repo skeleton, model wrappers and smoke test | `src/`, `scripts/smoke_test.py`, `README.md` |
| 2026-12-10 | Claude Code (Claude Opus 5.5) | Phase 2: port Marigold alignment + metrics to NumPy (checked equal to the official code on test arrays), evaluation runner, reproduction scripts; look up reported numbers in the three papers | `src/align.py`, `src/metrics.py`, `src/configs.py`, `scripts/run_eval.py`, `scripts/run_reproduction.sh`, `scripts/make_repro_table.py`, `results/reported.csv` |
| 2026-12-11 | Claude Code (Claude Opus 5.5) | Run the reproduction (NYUv2, KITTI, ETH3D), investigate gaps (crop test, fp16 vs fp32 check), draft the gap explanations | `docs/reproduction.md`, `results/reproduction.*`, `results/runs/` |
| 2026-12-11 | Claude Code (Claude Opus 5.5) | Phase 3: benchmark configs and runner, aggregation script (tables + speed–accuracy figure), run checks | `scripts/run_benchmark.sh`, `scripts/make_main_table.py`, `results/benchmark.*`, `outputs/figures/` |
| 2026-12-11 | Claude Code (Claude Opus 5.5) | Phase 4: look up RoboDepth corruption code and metric definitions (DEE, mCE, mRR), corruption module, `--corruption/--severity` in the eval runner, robustness runner, aggregation script (tables + curves), visual check of corrupted images | `src/corruptions.py`, `scripts/check_corruptions.py`, `scripts/run_eval.py`, `scripts/run_robustness.sh`, `scripts/make_robustness_table.py`, `docs/deviations.md` |
| 2026-12-12 | Claude Code (Claude Opus 5.5) | Phase 5: design A1 / A2 / B2 analyses from the proposal, runner for the extra inference, offline analysis + report scripts (tables, figures), Depth Pro focal-length check, look up Depth Pro's training-data list in the paper; README run commands | `scripts/run_phase5.sh`, `src/analysis.py`, `scripts/run_analysis.py`, `scripts/make_analysis_report.py`, `src/models/depthpro.py`, `docs/deviations.md`, `README.md` |
| 2026-12-12 | Claude Code (Claude Opus 5.5) | Phase 5 wrap-up: resolution check (config, runner, table), qualitative figures (depth / error maps, corruption examples, failure cases), verify Depth Pro's training-data table in the paper, handoff document for Phase 6 | `src/configs.py`, `scripts/run_resolution_check.sh`, `scripts/make_resolution_check.py`, `scripts/make_qualitative.py`, `docs/HANDOFF.md` |
