# Evidence and figures

## What can be checked locally

| Paper component | Archived inputs | Verification |
|---|---|---|
| Benchmark construction | `results/benchmark/` and `configs/` | Check event totals, operator mapping, database IDs, train holdout histories, test IDs and retrieved history order. |
| Empirical Study | `results/empirical_evidence/` | Read archived operator estimates, count checks and intervals. The original per-prediction SQL for these diagnostics is excluded. |
| Overall performance | `results/holdout/07_logical44_outcomes.csv` | Count each label for every arm, compute paired flips and per-database gains, and compare with independent summary files. |
| Ablations | `results/evaluation/development_pairs.csv` | Recompute label counts and EX on the common 8,764 pairs. |
| Transfer | `results/evaluation/transfer_pairs.csv` | Recompute 12 DAIL-SQL and two OpenSearch-SQL comparisons. Check identical pair sets within each dataset, depth and system across models. |
| Depth | `results/evaluation/depth.csv` | Verify EX from archived counts for three arms, five depths and two arrival settings. Each cell has the same 3,623 pairs. |
| Efficiency and uncertainty | `results/evaluation/efficiency.csv` and `paired.csv` | Archived summaries. The offline script does not remeasure token counts, latency or confidence intervals. |

```bash
python reproduce.py --out outputs/tables
python -m pip install -r requirements-plots.txt
python results/render_empirical_effects.py
python results/render_evaluation_outcomes.py
```

The first command writes `main.csv`, `by_database.csv`, `ablation.csv`, `transfer.csv` and `diagnostic_aggregates.csv`. The last two commands render PDF, SVG and PNG files in `results/empirical_figures/` and `results/evaluation_figures/`. Rendering uses the frozen labels or estimates and a local font fallback. The qualitative illustrations in the paper are outside this workflow.

## Units and provenance

The key for a result is the database, event or chain ID (`cid`), and question ID (`q`). In the transfer file, `scope` also identifies the generator and cohort. A question reused across different migrations contributes a separate observation in each one. Keep the 889 matched three-step BIRD DAIL pairs separate from the 27,259-pair Qwen holdout.

`D3` means the physical database after three migrations and data arrivals. `L0` and `L3` are logical snapshots at write time and after growth. `D3_table_scope` denotes full-table ReMED. `D3_views` records a preliminary comparison excluded from the main table. `correct` means the execution result matches the current reference, `execution_error` marks a failed execution and `silent_error` marks an executable wrong answer. An empty Gold column in the OpenSearch transfer file denotes an unmeasured condition.

The holdout contains 264 sequences, 13,398 history–sequence pairs and 27,259 new question–sequence pairs. `configs/holdout_histories.json` lists all history IDs. The pipe-delimited ranking in `holdout_members.csv` contains only the examples retrieved for each new question. The release retains identifiers and outcome labels, with no text of source questions or generated answers in these files.

The three core modules in `remed/` come from the frozen evaluation and full-table runs. Their original files matched byte for byte across the two archives. `configs/original_core_sha256.json` records the original hashes before package-relative imports and newline normalization. `remed/api.py` implements full-table projection expansion after collecting the witnesses. `remed/ablations.py` holds the alternative sharing and display rules. The CLI, offline table checks, compact split adapters and synthetic fixtures are packaging code.

The diagnostic uses equal operator weights. The evaluation pools question–case pairs. The archived intervals and completeness diagnostics should accompany their corresponding populations. Preserve the original aggregate inputs when comparing a fresh run, especially when a prediction is missing.
