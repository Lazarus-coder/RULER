# RULER v1 QA positions in archived runs

How much do nominal context length and evidence position vary together in this public prompt set? The replay checks [RULER issue 121](https://github.com/NVIDIA/RULER/issues/121) against original annotations, then pairs archived predictions by question. It makes no model calls.

## Run

Use Python 3.10 or later, NumPy, PyArrow and curl. The tested environment had Python 3.12.16, NumPy 2.5.5 and PyArrow 27.0.0. Run both commands from this directory with Python assertions enabled.

```sh
python fetch.py
python audit.py
```

The first step downloads about 380 MB and caches about 135 MB under `data/`. It verifies the source JSONs, extracted QA prompts and prediction archives by SHA-256. The second step runs offline with NumPy and prints aggregates. Keep the downloaded data local. The linked sources retain their own terms.

## Evidence positions

The three [RULER configurations](https://huggingface.co/datasets/simonjegou/ruler/tree/24adceac8a0e6532936e8d721cd9e9084d2e4686) contain the same 500 questions per task. In every row, the replay finds each complete source document exactly once and checks its slot against the [seed-42 permutation](https://github.com/NVIDIA/RULER/blob/db43f92ff634bbce1c33d1fb15858aec4bba509a/scripts/data/synthetic/qa.py#L125-L143). Positions are one-based. For HotpotQA, the first source document can be a distractor.

| Config | SQuAD source slot / document count (rows) | SQuAD, all answer starts in final quarter | HotpotQA, all support sentence starts in final quarter |
| --- | --- | ---: | ---: |
| 4096 | 19/20 (500) | 500 | 83 |
| 8192 | 20/50 (493), 30/40 (7) | 1 | 127 |
| 16384 | 65/90 (499), 51/80 (1) | 36 | 15 |

For SQuAD, the starts come from [SQuAD v2 dev](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json) answer offsets in answerable examples. For HotpotQA, they come from every supporting sentence in the [dev distractor annotations](https://huggingface.co/datasets/namlh2004/hotpotqa/blob/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json). Each fraction uses Unicode character offsets in the stored `context` field, including the instruction and document headers. This is a proxy for position. The StreamingLLM configurations specify `n_sink=4`. The files lack per-example token offsets and retained cache entries.

## Paired 4K checks

The [KVPress archive](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark) provides questions, answers and predictions. The replay joins each run by unique task and question, verifies the entire answer array and generation fields, then reproduces 20 QA scores using [KVPress substring matching](https://github.com/NVIDIA/kvpress/blob/0c911702741198df6f5120efe9b4302b6969d849/evaluation/benchmarks/ruler/calculate_metrics.py). The prediction CSVs omit the contexts. Comparisons by position assume the runs used the linked 4K contexts. The label `0.88` corresponds to 87.5% removal in the CSV and configuration.

At 4K, all SQuAD evidence is in slot 19 of 20. Compare the same rows under StreamingLLM at 75% and 87.5% removal. A gain means a substring miss becomes a hit. A loss means a hit becomes a miss.

| SQuAD answer starts | Rows | Qwen3-8B gains / losses | Llama-3.1-8B-Instruct gains / losses |
| --- | ---: | ---: | ---: |
| All before final eighth | 43 | 0 / 23 | 0 / 30 |
| Both sides | 2 | 0 / 1 | 0 / 1 |
| All in final eighth | 455 | 7 / 8 | 6 / 6 |

The `shared` subset restricts this comparison to 31 source paragraphs with questions on both sides. It retains 43 earlier, 1 mixed and 87 later questions. The earlier counts are unchanged. The later counts become 1 / 1 and 0 / 0. For the earlier questions, 19 of the 31 paragraphs show a net loss for Qwen and 23 for Llama. None show a net gain. For the later questions, one paragraph shows a net loss for Qwen and none for Llama. Questions and distractors can still differ.

For HotpotQA the grouping uses the final quarter and all annotated supporting sentence starts. With StreamingLLM at 75% removal versus uncompressed, the 151 earlier rows yield 5 / 75 and 3 / 63 gains / losses. The 83 later rows yield 1 / 3 and 5 / 6. The other 266 rows span both sides. The replay also prints separate tables by document count and comparison runs for SnapKV and random removal.

The random-removal run has blank predictions on 3 SQuAD and 2 HotpotQA examples for Qwen, and on 135 and 108 respectively for Llama. All count as misses. The other runs have no blanks.

## Independent multi-length check

The [ManifoldKV archive](https://huggingface.co/datasets/Srishti280992/manifoldkv-real-ruler-results/tree/386fcbc702ac00a3c6fc9b642d0af1481dcf3c3d) contains 20 rows per QA task at each length for three Llama compression methods with recorded ratio 0.2. It omits the questions and contexts. The row mapping here is **inferred**. Take the first 20 entries of a seed-42 NumPy RandomState permutation of 500 rows per task, concatenate tasks in sorted order, then shuffle the 260 entries using a fresh seed-42 RandomState.

That mapping matches every task/index pair and all 360 QA answer arrays, and reproduces all 18 QA scores. Only 16 of 20 SQuAD and 18 of 20 HotpotQA reference arrays are unique within their respective 500-row pools. To check sensitivity to this ambiguity, for each archived answer array the replay finds **all** compatible rows in the corresponding 500-row pool. It counts how often every candidate qualifies and how often any candidate qualifies. Without relying on the inferred seed, these bounds coincide on SQuAD. At 4K, 8K and 16K, respectively, 20, 0 and 1 of 20 have all answer starts in the final quarter. The HotpotQA bounds are 2–3, 5–6 and 0–0. This small archive lacks an uncompressed comparison and a randomized-position run.

## Interpretation

The replay demonstrates that length and evidence depth change together. The archived predictions show associations within the original prompts. They cannot measure the score change caused by randomizing positions. Questions share passages, answer strings can recur in distractors, and the published metric accepts partial substring matches.

Prepared with Codex.
