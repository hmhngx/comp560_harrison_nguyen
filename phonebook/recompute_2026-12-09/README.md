# Recompute scripts for the briefing of 2026-12-09

These scripts recompute the numbers on the briefing page from the raw evidence in this repository. Claude Code wrote them on 2026-12-09 at the researcher's request, after every experiment had finished. They train nothing, and they import none of the experiment code, the analysis modules, the scorers or the audit. They use the Python 3 standard library only.

Each verifier reads raw logs (`metrics.csv`, `*.evaluation.json`, `protocol.json`), computes its numbers, and then compares them with the repo's own derived tables. A derived table is never used to compute anything.

These are the scripts that produced the briefing numbers, with one change. The repository path is derived from the script location instead of being typed in.

## The scripts

| Script | Recomputes from | Compares with | Writes |
|---|---|---|---|
| `verify_config.py` | `protocol.json` of the 126 capacity runs (E4 96, E6 12, E7 18) | prints the training settings found in each group of runs | `verified_config.json` |
| `verify_capacity.py` | `metrics.csv` and `*.evaluation.json` of E4, E6 and E7 | `phonebook/results/`: e4_cells, e6_cells, e7w_cells, e7s_cells, fig_e6_curves, fig_e7_curves | `verified_capacity.json` |
| `verify_replay.py` | per-update `metrics.csv` of E1, E1b, E2, E3 and E5 | `phonebook/results/`: e1_endpoints, e2_endpoints, e1b_endpoints, e3_cells, e5_cells | `verified_replay.json` |
| `verify_pilot.py` | `sweep_lr/*/metrics.csv` and `week_2026-09-30/**/*.evaluation.json` | the `sweep_lr` README table and `week_2026-09-30/**/summary.csv` | `verified_pilot.json` |
| `verify_partial.py` | `evaluation-0300.json` of the partial-replay development pilot | `docs/review-2026-10-20/partial-replay-results-v2/endpoints.csv` | `verified_partial.json` |
| `build_data.py` | runs the four verifiers above, then reads their output and `verified_config.json` | pinned headline values (see below) | `facts.json`, `chartdata.json` |

On 2026-12-09 the comparisons covered eleven tables in `phonebook/results/` (16,146 rows) and the six primary rows of the partial-replay `endpoints.csv`. There were 0 mismatches.

`facts.json` holds the 363 facts the briefing page prints. Each has a value, a label, its source and how it was obtained. `chartdata.json` holds the data behind the page's charts, including the per-epoch recall counts of the 27 E6 and E7 runs at widths 16, 32 and 64.

## Read, not recomputed

`build_data.py` reads the following and does not recompute them.

- The prediction scores: `e4_prediction_scores.json`, `e5_prediction_scores.json`, `e6_prediction_scores.json` and `e7_scores.json` in `phonebook/results/`.
- The d1 noise-check files `compare_with_e1.json` and `compare_with_e1b.json` in `experiments/week_2026-10-07/d1_logging_interval/`.
- Statements in `phonebook/RESULTS.md` and `phonebook/docs/next-step-decision-2026-10-21.md`.

The audit statement of 609 training runs and 37,602 generated answers comes from `RESULTS.md`. The 609 is checked against a count of the `metrics.csv` files in the audited week folders (159, 432 and 18). No model was retrained, and the repo's audit (`audit_experiment.py`) was not re-run.

## Running them

From the repository root, run `verify_config.py` before `build_data.py`, because `build_data.py` reads `verified_config.json`.

```
python -X utf8 phonebook/recompute_2026-12-09/verify_config.py
python -X utf8 phonebook/recompute_2026-12-09/verify_capacity.py
python -X utf8 phonebook/recompute_2026-12-09/verify_replay.py
python -X utf8 phonebook/recompute_2026-12-09/verify_pilot.py
python -X utf8 phonebook/recompute_2026-12-09/verify_partial.py
python -X utf8 phonebook/recompute_2026-12-09/build_data.py
```

Each verifier prints `PROBLEMS: none` when every check passes and lists the problems otherwise. A verifier does not set a failing exit status. `build_data.py` stops with an AssertionError when a verifier reports a problem or when a pinned headline value differs, for example the first epoch at which each arm S width-64 run reaches 100% (2010 for all three seeds). On success it prints `facts: 363` and `PROBLEMS: none`. All six scripts take about ten seconds in total.

Every script writes its output next to itself. On 2026-12-09 a run from this folder wrote `verified_*.json`, `facts.json` and `chartdata.json` byte for byte identical to the files the briefing was built from, so on unchanged evidence a re-run reproduces the files in this folder.
