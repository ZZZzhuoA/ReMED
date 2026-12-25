# ReMED

**Text-to-SQL over Evolving Databases: Measuring and Mitigating Memory Staleness**

ReMED maintains historical SQL as databases change. It uses observations of the same entities across versions to recover column bindings, value conversions and record scope. A new query can reuse the historical computation while reading current rows.

By default, ReMED reconstructs the full historical table interface. Each query first uses its own confirmed conversions. For an unresolved field, it borrows a rule only when at least two other distinct SQL statements confirm it for the same dependency and all confirmed rules agree. Borrowed rules never contribute evidence to another query.

This repository provides the [benchmark builders](docs/benchmark.md), memory maintenance code and [evaluation pipeline](docs/evaluation.md). Run the example below with Python 3.11 or later, or follow the evaluation guide to generate and score predictions on BIRD and Spider.

For a full vLLM run, see the [hardware, storage and runtime guide](docs/resources.md).

## Run the algorithm on a small example

The benchmark, ReMED and tests need only SQLGlot in addition to Python and SQLite. For this example, install the core dependency in a clean environment.

```bash
python -m pip install sqlglot==30.33.0
python demo.py
python -m unittest discover -s tests -v
```

In the example, return costs change from dollars to cents and another return arrives. The old average was $11. Running the old query yields 1,300 cents. Two other historical queries provide evidence for the conversion, so ReMED reports the new average of $13. The tests create temporary databases and simulate model responses locally.

To use your own data, supply two SQLite snapshots and a JSON map of historical IDs to SQL strings, for example `{"h1": "SELECT SUM(cost) FROM orders"}`. Choose fresh output paths.

```bash
python -m remed write inputs/old.sqlite inputs/history.json --out work/bank.json
python -m remed update work/bank.json inputs/current.sqlite --out work/maintained.json
```

The bank stores the write-time schema, the SQL text between table references, and a slot for each reference with its fields, predicate guards and up to 16 witnesses. The update also accepts older banks with extra parsing metadata. It produces successful rewrites and an audit of decisions and failures using only the bank and the current snapshot. Treat the bank and generated work files as sensitive because they can contain database values.

## Rebuild and evaluate

For fresh model runs, use Python 3.12 and install the combined dependencies for ReMED, DAIL-SQL and the OpenSearch-SQL adapter. See [evaluation prerequisites](docs/evaluation.md#prerequisites) for the upstream repositories, model weights and retriever resources.

```bash
python -m pip install -r requirements.txt
```

| Task | Entry point | Instructions |
|---|---|---|
| Generate single changes, chains and row arrivals | `benchmark.py`, `experiments/` | [Benchmark construction](docs/benchmark.md) |
| Materialize the requested chain prefix and check membership | `experiments/chain_snapshots.py` via `prepare_case.py` | [Prepare a case](docs/benchmark.md#bird-train-sequences) |
| Reconstruct memory from a prepared case | `prepare_case.py`, `remed/` | [Method and evaluation](docs/evaluation.md) |
| Run the joint repair baseline | `experiments/joint_repair.py` via `evaluate.py joint` | [Memory conditions](docs/evaluation.md#memory-conditions) |
| Generate and score new SQL with DAIL-SQL | `evaluate.py` | [Model runs](docs/evaluation.md) |
| Repeat the single-change diagnostics | `experiments/run_dail_sql.py`, `experiments/run_opensearch_sql.py` | [Diagnostic runs](docs/evaluation.md#single-step-diagnostics) |

For each prepared case, `evaluate.py score` runs the predictions and reference SQL on the current database. It writes one label per question and condition to `scores.json`. Compute execution accuracy (EX) for each condition by dividing the number of correct predictions by the number of eligible question–case pairs.

The single-step diagnostics use `none`, `stale`, `checked` and `repaired`. In these scripts `repaired` means historical examples updated with current reference SQL (Gold). For ReMED and its ablations, use [the method evaluation commands](docs/evaluation.md#main-experiment) and the condition names in that protocol.

BIRD, Spider, model weights, upstream systems, original prompts and private row observations are excluded. Obtain each external dependency under its own terms. No credentials or hosted endpoint are supplied. Use `inputs/`, `work/` and `outputs/` for local files. Frozen experiment configurations are in [configs/](configs/).

## License

Original ReMED code and accompanying documentation are available under the [MIT License](LICENSE). Third-party code, datasets, model weights and other external assets remain subject to their respective terms.
