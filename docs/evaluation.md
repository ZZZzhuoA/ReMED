# Evaluation protocol

## Prerequisites

The [offline workflow](../README.md) is independent of external model packages. For fresh inference, obtain the following upstream checkouts separately. Run commands from this repository's root. The examples use a POSIX shell.

| System | Revision used | Local directory |
|---|---|---|
| [DAIL-SQL](https://github.com/BeachWang/DAIL-SQL) | `2061f68` | `third_party/DAIL-SQL` |
| [OpenSearch-SQL](https://github.com/OpenSearch-AI/OpenSearch-SQL) | `eaed67e` | `third_party/OpenSearch-SQL` |

The DAIL directory must contain `prompt/` and `utils/`. Use an isolated Python 3.12 environment for the upstream systems. `requirements-dail.txt` records the research environment's package pins. Check compatibility with your existing PyTorch build before installing them. The retriever needs `sentence-transformers/all-mpnet-base-v2` and the NLTK stopwords and WordNet corpora. OpenSearch-SQL also needs its upstream dependencies, `BAAI/bge-large-en-v1.5`, and a filesystem with symbolic link support.

```bash
python -m pip install -r requirements-dail.txt
python -m nltk.downloader stopwords wordnet
```

Keep weights and data outside version control. Load the intended model in an OpenAI-compatible server. The main run used the served name `Qwen3.8-27B`, temperature 0, a 4,096-token generation cap and thinking disabled. Transfer runs additionally used `Gemma4-31B-IT` and `Mistral-Small-3.2-24B-Instruct-2506`. The Mistral request omits the thinking parameter. An identical served name alone cannot establish identical weights.

## Main experiment

Start with a prepared directory from [benchmark construction](benchmark.md). `work/one` is the example. The optional `joint` and `infer` commands send data to the explicitly supplied model endpoint. Use an authorized service. The `prompts` step uses the DAIL retriever locally and may need its model cache. The `score` step only opens the evaluation database locally.

```bash
python evaluate.py prompts --case work/one --dail third_party/DAIL-SQL --tables inputs/bird-train/train_tables.json --arms none stale local shared remed gold
python evaluate.py infer --case work/one --base-url http://127.0.0.1:8000/v1
python evaluate.py score --case work/one
```

To include all eight main conditions, prepare a fresh case with `--joint-inputs` and run the following sequence. Supply the tokenizer from the exact Qwen checkpoint and install the corresponding Hugging Face `tokenizers` library. If the server requires a token, set `LLM_API_KEY` through your environment.

```bash
python evaluate.py joint --case work/one --base-url http://127.0.0.1:8000/v1
python evaluate.py prompts --case work/one --dail third_party/DAIL-SQL --tables inputs/bird-train/train_tables.json --tokenizer models/qwen/tokenizer.json --arms none stale joint local shared field_notes remed gold
python evaluate.py infer --case work/one --base-url http://127.0.0.1:8000/v1
python evaluate.py score --case work/one
```

For a frozen holdout case the runner checks the current database digest, history and test IDs, the selected examples and the per-arm request fingerprints. Each fingerprint is the SHA-256 of the canonical JSON map from question ID to request SHA-256. A different model, tokenizer, schema rendering or Joint answer may change the request. The check stops before sending the new-question batch. To investigate a different setup, prepare another directory without `--frozen` and report it as a fresh run.

The output `scores.json` maps question IDs to arm-specific labels. Compute EX as total correct predictions divided by all eligible pairs across cases. Keep every case separate until checking membership. `infer` caches successful requests by content under the case directory and can resume after interruption. Existing final artifacts are protected against replacement. Use a new output directory for a new model or run. To evaluate externally generated SQL, supply `predictions.json` as a complete mapping from question ID to a dictionary of arm names and SQL strings, then run `score`. Incomplete comparisons are rejected.

## Memory conditions

| CLI name | Meaning |
|---|---|
| `none` | Current schema and question only |
| `stale` | Original SQL of the selected historical questions |
| `joint` | Joint repair of conflicting records with execution feedback, up to three rounds and 8,192 output tokens per round |
| `local` | Only referenced fields, with evidence local to each memory |
| `shared` | Referenced fields with conditional sharing |
| `field_notes` | Shared SQL plus mapping comments bounded by the larger of the Shared and ReMED prompt lengths |
| `remed` | Full historical interface, called `table_scope` in archived tables |
| `gold` | Migrated references for historical questions only |

For development ablations, `no_witness` and `no_conflict` modify the field-restricted variant. `table_pruned` keeps full-table recovery decisions but prunes unused output fields and joins. Compare each condition with its registered baseline. For DAIL transfer, use the appropriate source metadata file, the matched cases from `configs/transfer.json` and the desired served name via `--model` on `prompts`. Use a new case directory per run. The archived comparison concerns `shared`. The original multi-system orchestration and service management scripts are excluded.

The DAIL adapter supplies placeholder SQL for evaluation questions, builds a schema-only snapshot and keeps each selected question unchanged. It swaps only the example SQL. When a record cannot be reconstructed, its original SQL remains available. The scorer alone reads `references.json`. Gold memory reads `oracle.json`, which includes only historical reference SQL. SQLite scoring uses read-only queries, a 30-second limit and a 100,000-row cap. It preserves duplicates, checks order when required by an outer ORDER BY, and rounds floating-point values to nine decimal places.

## Single-step diagnostics

DAIL uses SQL schema representation, QA examples, the EUCDISQUESTIONMASK selector and at most seven examples. We use WordNet lemmatization, omit external BIRD evidence and retain SQL literals in the examples. Run `prepare` on every original candidate, then freeze the retained list before invoking the generator.

```bash
python -c "import json; print(*sorted(json.load(open('work/events/index.json',encoding='utf8'))),sep='\n')" > work/candidates.txt
while IFS= read -r id; do
  python experiments/run_dail_sql.py prepare --bird inputs/bird-dev --events work/events --out work/dail --dail third_party/DAIL-SQL "$id" || exit 1
done < work/candidates.txt
python experiments/freeze_events.py --events work/events --dail-runs work/dail
python benchmark.py verify-dev --events work/events > work/retained.txt
```

Use a valid model environment for the following steps. The diagnostic adapters read `LLM_MODEL`, `LLM_BASE_URL` and `LLM_API_KEY`. Use a local dummy token only if your own local server ignores authentication. Proceed only after the verification command succeeds.

```bash
python experiments/run_dail_sql.py run --out work/dail --tag qwen --max-tokens 4096 $(cat work/retained.txt)
python experiments/summarize_dail.py --runs work/dail --tag qwen
```

The four arms are `none`, `stale`, `checked` and `repaired`. Checked filters invalid references before selecting replacements. Repaired is the historical oracle in this diagnostic. The empirical study weights operators equally and uses the pre-budget selected IDs for exposure.

OpenSearch-SQL uses the same selections on the 95 retained silent-change events. Its preparation stage itself calls the model for summarization and example parsing. After installing upstream requirements and the additions in `requirements-opensearch.txt`, use separate directories for harm and controls. The following example processes one retained silent event. Repeat for each retained event with legacy ID D1–D5, R1, A1 or S5. Preserve the preparation logs under `work/os-logs/` if collecting parse failures.

```bash
id=student_club__D1__budget__category
for scope in harm controls; do
  arms="none stale"
  if [ "$scope" = harm ]; then arms="none stale repaired"; fi
  python experiments/run_opensearch_sql.py prepare --opensearch third_party/OpenSearch-SQL --bird inputs/bird-dev --events work/events --dail-runs work/dail --out "work/os/$scope" --scope "$scope" --arms $arms -- "$id"
  python experiments/run_opensearch_sql.py run --opensearch third_party/OpenSearch-SQL --dail-runs work/dail --out "work/os/$scope" --arms $arms -- "$id"
done
python experiments/summarize_opensearch.py --root work/os --dail-runs work/dail --logs work/os-logs --tag qwen
```

The OpenSearch diagnostic adapter covers single-step events. The separate OpenSearch transfer comparisons are reproducible here from paired labels only. The package does not include a fresh end-to-end OpenSearch implementation of the three-step memory experiment.
