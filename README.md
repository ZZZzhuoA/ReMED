# ReMED

**Text-to-SQL over Evolving Databases: Measuring and Mitigating Memory Staleness**

ReMED maintains historical SQL as databases change. It uses observations of the same entities across versions to recover column bindings, value conversions and record scope. A new query can reuse the historical computation while reading current rows.

## Reproduce the main result

Run from the repository root with Python 3.11 or later. This step uses only the standard library. It reads archived correctness labels, checks the frozen membership and recomputes the tables without a model, a database download or a network connection.

```bash
python reproduce.py --out outputs/tables
```

The main comparison uses Qwen3.8-27B and DAIL-SQL after three changes with data arrivals. The denominator is **27,259 new question–sequence pairs** from 44 held-out BIRD databases. Each pair contributes once.

| Memory | Correct | Execution failures | Silent errors | EX (%) |
|---|---:|---:|---:|---:|
| None | 11,436 | 635 | 15,188 | 41.95 |
| Stale | 12,939 | 1,595 | 12,725 | 47.47 |
| Joint | 14,321 | 740 | 12,198 | 52.54 |
| Local | 14,791 | 924 | 11,544 | 54.26 |
| Shared | 14,841 | 928 | 11,490 | 54.44 |
| Fields + notes | 15,127 | 818 | 11,314 | 55.49 |
| **ReMED** | **15,286** | **869** | **11,104** | **56.08** |
| Gold memory | 15,296 | 683 | 11,280 | 56.11 |

ReMED corrects 2,894 predictions and introduces 547 errors relative to Stale. The net gain is 8.61 percentage points. EX increases on 41 databases, stays the same on one and decreases on two.

The script also recomputes seven development variants on 8,764 pairs and 14 transfer comparisons on the registered subsets. It checks archived counts for the single-step diagnostics and depth study. These checks do not run SQL generation. See [the evidence guide](docs/evidence.md) for the extent of each reproduction path.

## Run the algorithm on a small example

Use a clean Python environment. The benchmark, ReMED and tests need only SQLGlot in addition to Python and SQLite. The current study uses SQLite databases with the default SQLite extensions bundled with Python.

```bash
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

In the example, return costs change from dollars to cents and another return arrives. The old average was $11. Running the old query yields 1,300 cents. Two other historical queries provide evidence for the conversion, so ReMED reports the new average of $13. The tests create temporary databases and simulate model responses locally.

To use your own data, supply two SQLite snapshots and a JSON map of historical IDs to SQL strings, for example `{"h1": "SELECT SUM(cost) FROM orders"}`. Choose fresh output paths.

```bash
python -m remed write inputs/old.sqlite inputs/history.json --out work/bank.json
python -m remed update work/bank.json inputs/current.sqlite --out work/maintained.json
```

The bank contains the write-time schema, SQL fragments and up to 16 witnesses per source occurrence. The update produces successful rewrites and an audit of decisions and failures. It requires no evaluation questions, migration plans or reference answers. Treat the bank and generated work files as sensitive because they can contain database values.

## Rebuild and evaluate

| Task | Entry point | Instructions |
|---|---|---|
| Generate single changes, chains and row arrivals | `benchmark.py`, `experiments/` | [Benchmark construction](docs/benchmark.md) |
| Reconstruct memory from a prepared case | `prepare_case.py`, `remed/` | [Method and evaluation](docs/evaluation.md) |
| Generate and score new SQL with DAIL-SQL | `evaluate.py` | [Model runs](docs/evaluation.md) |
| Repeat the single-change diagnostics | `experiments/run_dail_sql.py`, `experiments/run_opensearch_sql.py` | [Diagnostic runs](docs/evaluation.md#single-step-diagnostics) |
| Recompute tables and redraw quantitative figures | `reproduce.py`, `results/render_*.py` | [Evidence and figures](docs/evidence.md) |

BIRD, Spider, model weights, upstream systems, original prompts and private row observations are excluded. Obtain each external dependency under its own terms. No credentials or hosted endpoint are supplied. Use `inputs/`, `work/` and `outputs/` for local files. The aggregate summaries, membership files and outcome labels in `configs/` and `results/` are protected by [SHA256SUMS](SHA256SUMS).

The full-table result applies to the Qwen–DAIL three-step holdout. The transfer table evaluates field-restricted sharing. The five-step depth analysis covers a matched development cohort. These populations have different denominators.
