# Benchmark construction

## Inputs

Obtain the SQLite releases from [BIRD](https://bird-bench.github.io/) and [Spider 1.0](https://yale-lily.github.io/spider). Place the extracted files under the following directories, or pass equivalent locations to each command. Preserve JSON row order, table metadata and source SQLite bytes. The generator uses source row positions for missing question IDs and SQLite rowids for simulated arrivals.

```text
inputs/
  bird-dev/
    dev.json
    dev_tables.json
    dev_databases/<db>/<db>.sqlite
    dev_databases/<db>/database_description/
  bird-train/
    train.json
    train_tables.json
    train_databases/<db>/<db>.sqlite
  spider/
    train_spider.json
    dev.json
    tables.json
    database/<db>/<db>.sqlite
```

Use a local data volume with space for multiple temporary copies of the active database. Start each configuration in a new output directory. Use a consistent Python, SQLite and SQLGlot build and record the versions. A byte-level snapshot mismatch can arise even if query results agree. The strict checks stop on such a mismatch.

## Single-step diagnostic

```bash
python experiments/build_events.py --bird inputs/bird-dev --split dev --out work/events
python experiments/rebuild_event.py --bird inputs/bird-dev --events work/events --verify
```

For a small construction run, add `--dbs student_club --ops D1 --per-op 1` to the first command and choose a separate output directory. The initial builder writes an index and per-event `spec.json` and `questions.json`. It validates migrated SQL by execution and discards temporary databases. Its BM25 statistics describe candidate exposure only. The final selection depends on the native DAIL retriever as described in [the diagnostic protocol](evaluation.md#single-step-diagnostics).

The original BIRD Dev diagnostic generated 234 candidates and kept 228 events over 11 databases, totaling 21,347 evaluation pairs. The registered event digest is in `configs/bird.json`. It covers the retained index entries. The repository does not include the original raw 234 candidate directories.

For an individual event, pass its directory to `prepare_case.py` without a step.

```bash
python prepare_case.py --bird inputs/bird-dev --case work/events/events/student_club__D1__budget__category --out work/event
```

## BIRD Train sequences

`benchmark.py train` sorts the 69 unique database IDs by the SHA-256 digest of their UTF-8 bytes. It checks the split sizes against `train_split` in [configs/bird.json](../configs/bird.json). The first 20 databases form the development split. The remaining 49 must match `candidate_holdout` exactly.

The fields `eligible_development_three_step` and `eligible_holdout_three_step` record the 17 development and 44 holdout databases that qualified at step three in the original run. The builder processes the entire requested split unless restricted with `--db`. It does not filter candidates by these lists or revalidate three-step eligibility from them.

```bash
python benchmark.py train --split holdout --bird inputs/bird-train --db talkingdata --out work/holdout
python prepare_case.py --bird inputs/bird-train --case work/holdout/talkingdata/chains/talkingdata__independent__0 --step 3 --frozen --joint-inputs --out work/one
```

Omit `--db talkingdata` to construct candidates for all 49 databases in a fresh output root. Use `--split development` for the development candidates. Each database can yield four independent and four stacked chains of up to five steps. Independent steps use disjoint tables. Stacked steps revisit affected tables or products of previous changes. A sequence may terminate early. The generator excludes unstable SQL, migrates references step by step and checks retained coverage. `experiments/build_chains.py --report --out work/holdout` summarizes the candidates when invoked with Python.

For the main cohort, iterate over the 264 IDs in `configs/holdout_snapshots.json`. Each maps to `work/holdout/<db>/chains/<cid>`. Prepare one case at a time and supply `--frozen`. This requires the historical IDs, test IDs and current snapshot hash to agree with the archive and loads the saved retrieval order. A candidate directory alone does not establish eligibility. `--joint-inputs` is optional and stores extra conflict rows on disk for Joint.

For a diagnostic rerun, omit `--frozen`. Choose a valid `--step` between 1 and 5. Add `--fixed` for the no-growth control. Growth uses a rowid hash on eligible tables with at least 200 rows. Four percent of rows per step are scheduled to arrive for five steps. A child cannot precede a matched parent. A historical reference is checked on logical data at the same step as the physical database. For a depth curve, intersect the surviving IDs across both growth conditions and all five steps before comparing EX. The registered depth cohort has 40 chains in ten development databases.

## Spider and the matched transfer cohorts

```bash
python experiments/spider.py --source inputs/spider --bird-train inputs/bird-train --bird-dev inputs/bird-dev --out work/spider
python experiments/build_chains.py --bird work/spider --dbs candidate_poll --length 3 --per-kind 2 --out work/spider-chains
python prepare_case.py --bird work/spider --case work/spider-chains/chains/candidate_poll__stacked__0 --step 3 --transfer S3 --out work/spider-case
```

The adapter checks database bytes, normalized table/column sets and question–SQL overlap with BIRD. It processes `train_spider.json` then `dev.json` and preserves source positions in `question_provenance.json`. The resulting layout uses the BIRD-style input names for both builders. The archived Spider cohort uses its original three-step template split. The stricter single-step variant also handles double-quoted literals.

`configs/transfer.json` lists the fixed history and evaluation IDs for each DAIL transfer case. `B1` and `S1` denote BIRD Dev and Spider single changes. `B3` and `S3` denote matched three-step cases. For B3, use the BIRD Train chain command with `--transfer B3` in place of `--frozen`. For each S3 database, construct its candidates with length 3 and two chains per kind. The command above illustrates one registered chain.

```bash
python experiments/transfer.py --cohort B1 --source inputs/bird-dev --original-events work/events --id california_schools__D1__schools__statustype --out work/b1-event
python prepare_case.py --bird inputs/bird-dev --case work/b1-event --out work/b1
python experiments/transfer.py --cohort S1 --source work/spider --id apartment_rentals__D2__apartment_bookings__booking_start_date --out work/s1-event
python prepare_case.py --bird work/spider --case work/s1-event --out work/s1
```

These commands reconstruct registered cases and enforce the recorded membership. They do not search for replacements if a target is unavailable. The revised single-step protocol preserves undated rows in Q3, checks Q4 on overlapping keys and validates answers against the logical source. The original diagnostic preserves its historical Q3 behavior, which dropped undated rows in two cases. Keep those results separate.

## Operator identifiers

Use the implementation IDs with `--ops`. [The machine-readable mapping](../configs/operator_id_mapping.json) distinguishes the two meanings of R1.

| Paper | Code | Operation |
|---|---|---|
| S1 | S1 | Rename column |
| S2 | S2 | Rename table |
| S3 | S3 | Split table |
| S4 | S4 | Move column |
| R1 | D1 | Recode values using a dictionary |
| R2 | D2 | Standardize format |
| R3 | D3 | Standardize data type |
| R4 | D5 | Rescale units |
| Q1 | D4 | Move rows into an archive |
| Q2 | R1 | Introduce soft deletion |
| Q3 | A1 | Switch authoritative source |
| Q4 | S5 | Merge tables |
| N1 | N1 | Create index |
| N2 | N2 | Add a column |
| N3 | N3 | Rename while retaining a compatibility view |

The historical split groups queries by normalized SQL template. The original split uses the first eight hexadecimal digits of its SHA-256 digest modulo three, with remainder zero assigned to history. The chain generator uses a subset of operators with composable rewrites. The code retains legacy operator IDs throughout.
