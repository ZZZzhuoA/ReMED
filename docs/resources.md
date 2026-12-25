# Resources and runtime

## Choosing a run

The demo, unit tests, SQLite migrations, ReMED maintenance and scoring can run on a CPU. Building the DAIL prompts requires the retriever and its model cache. SQL generation and the Joint baseline need a model endpoint. OpenSearch-SQL also calls a model during preparation.

For the main Qwen experiment, plan for **one 96 GB GPU and a separate SSD data volume**. The archived three-step holdout used one RTX PRO 6000 Blackwell. NVIDIA lists [96 GB for the server edition](https://www.nvidia.com/en-eu/data-center/rtx-pro-6000-blackwell-server-edition/). This is a reference configuration. No minimum VRAM was established. The historical OpenSearch diagnostic changed from one GPU to two with tensor parallelism during a restart. Its timing is separate.

## Serving Qwen

Use the vLLM environment compatible with your checkpoint. The client requirements do not install a serving stack. The following single-GPU example uses the recorded service name and a local checkpoint path. See the [vLLM serving options](https://docs.vllm.ai/en/stable/cli/serve/) for memory and concurrency settings.

```bash
vllm serve /path/to/qwen38_27B \
  --served-model-name Qwen3.8-27B \
  --host 127.0.0.1 --port 8000 \
  --reasoning-parser qwen3 \
  --gpu-memory-utilization 0.90 --max-num-seqs 256
```

The DAIL client uses temperature zero, disables thinking and caps generation at 4,096 tokens. Joint allows 8,192 tokens per maintenance round. Record your checkpoint revision, tokenizer, vLLM version, dtype, GPU count and rate of truncated responses. The served name alone identifies neither the weights nor their precision. The largest archived full-table input had 12,215 content tokens before chat formatting. Leave room for formatting and generation. Check the maximum context separately for Joint.

## Storage

For a first full Qwen holdout run, budget **about 200 GiB of free SSD space** if processing cases in batches. Allow **300 GiB or more** if retaining all three snapshots per case, additional models or OpenSearch value indexes. These are planning allowances. Peak disk and host RAM were not instrumented.

| Item | Basis for the estimate |
|---|---|
| One 27B checkpoint | About 50.3 GiB of raw weights at two bytes per parameter. Check the actual files and account for duplicate caches. GPU runtime memory also includes KV cache and workspace. |
| BIRD Train holdout sources | 5.21 GiB of SQLite files across 49 candidate databases in the archived run. Other splits and Spider are additional. |
| Physical snapshots | At most eight chains per candidate database. At the source sizes one copy per chain would be about 42 GiB across the split. Changes, indexes and insertions alter this estimate. |
| Initial and growth-only controls | Two additional databases per retained case when using the optional `--snapshot-controls` flag. |
| BIRD Dev diagnostic | Approximately 20 GB for the full set of single-step snapshots when all are retained. |
| Temporary space | Keep at least 20 GiB free as a planning reserve and allow more for simultaneous rewrites of large databases. Prompts, responses, retrieval caches and OpenSearch indexes add to the total. |

Start with one large and one small database. Check `du -sh inputs work outputs` and `df -h work` on the data volume. Put the temporary directory and model cache on that volume too. The archived parallel builder ran up to six databases with two CPU cores per process. The released `benchmark.py train` iterates sequentially unless launched separately for disjoint databases. For large runs, retain the case metadata, membership, scores and provenance before moving completed snapshots to archival storage.

## Measured time and extrapolation

An earlier six-condition Qwen holdout run on the same 44 databases recorded the following UTC timestamps and counters. Its maintenance methods differed from the current ReMED run. These measurements establish a throughput reference only.

| Recorded item | Value |
|---|---:|
| Prompt manifest ready | 2026-12-09 17:16:38 UTC |
| Downstream inference complete | 2026-12-10 12:55:03 UTC |
| Elapsed downstream time | 19 h 38 min 25 s |
| Logical outputs / distinct model requests | 163,554 / 133,162 |
| Input / output tokens | 253,032,247 / 37,632,271 |
| Aggregate throughput | 1.88 requests/s, about 532 output tokens/s |
| Original run registration through final scoring | About 34 h 56 min, including preparation, scheduling and maintenance |

The projection below divides logical outputs by the unrounded aggregate request rate. It assumes no cache hits, comparable prompt lengths and sufficient concurrent requests. The released `evaluate.py infer` processes one case serially. A single process can be substantially slower. A `--max-num-seqs` limit does not create client concurrency.

| Qwen + DAIL workload | Logical outputs | Projected generation hours |
|---|---:|---:|
| Three-step holdout, default six conditions | 27,259 × 6 | 24.1 |
| Three-step holdout, eight conditions | 27,259 × 8 | 32.2 |
| Snapshot controls, two initial predictions per pair | 27,259 × 2 | 8.0 |
| BIRD Dev diagnostic | 21,347 × 4 | 12.6 |
| Five-step sequences with and without growth, matched pairs only | 3,623 × 10 × 3 | 16.0 |
| Ablations, five distinct conditions | 8,764 × 5 | 6.5 |
| Transfer runs, Qwen only | 4,201 × 3 | 1.9 |

Using the eight-condition main run once gives **523,091 logical outputs, about 77 generation hours** for those Qwen + DAIL blocks. Some transfer predictions overlap with the holdout. Running every depth before taking the matched intersection can add requests. This projection excludes database construction, prompt building, Joint maintenance, scoring, retries, Gemma, Mistral and the separate OpenSearch pipeline. There is no measured end-to-end runtime for the full current paper. OpenSearch uses several model calls per question and its own value indexes, so a DAIL rate cannot price that run.

## Estimate your remaining generation time

Time a representative batch at the concurrency you intend to use. Divide completed uncached requests by elapsed wall-clock seconds to obtain the request rate. Divide the remaining uncached requests by that rate and then by 3,600 to estimate hours. For example, 218,072 uncached requests at 0.5 requests/s need about 121 hours. Estimate Joint maintenance separately.
