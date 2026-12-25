"""Audit archived KVPress RULER QA results. Run fetch.py once, then python audit.py offline."""

import csv
import gzip
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DATA = Path("data")
MODELS = {"Qwen": "Qwen--Qwen3-8B", "Llama": "meta-llama--Llama-3.1-8B-Instruct"}
ARMS = {
    "base": ("no_press", 0.0),
    "stream75": ("streaming_llm", 0.75),
    "stream87.5": ("streaming_llm", 0.875),
    "snap75": ("snapkv", 0.75),
    "random75": ("random", 0.75),
}


def run_name(model, method, ratio):
    return f"ruler__4096__{model}__{method}__{ratio:.2f}"


def verify_cache():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    # Digest the extracted QA JSON, independent of gzip headers.
    expected = {
        "squad.json": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
        "hotpotqa.json": "e3da074df24e8369009918aa5cdbdd254dadcde4c63f7569d36afd6f2268caa8",
        "qa-4096.json.gz": "e1e5a5ebccf503591cda54316446078326f0c8ea2fbc3073bceb2d9ca5e90894",
        "qa-8192.json.gz": "e510e1351252b89a8376f051ba1d88a64c99654e69bf5e5050130f99d6a8c917",
        "qa-16384.json.gz": "7db1e381a81aad45c5f1983315af830dcefa952386d0fae3d489b4b4d5a28ba8",
    }
    for name, digest in expected.items():
        content = (DATA / name).read_bytes()
        if name.endswith(".gz"):
            content = gzip.decompress(content)
        assert hashlib.sha256(content).hexdigest() == digest, name
    logs = hashlib.sha256()
    files = [
        f"{run_name(m, method, ratio)}.{file}"
        for m in MODELS.values()
        for method, ratio in ARMS.values()
        for file in ("config.yaml", "metrics.json", "predictions.csv")
    ]
    for name in sorted(files):
        logs.update((DATA / name).read_bytes())
    assert logs.hexdigest() == "9ad5e02df6014877a3a9d77d3f35a3cff2ded3e42e4990165e778f17af9f1797"

    extra = hashlib.sha256()
    for k in (16, 4, 8):
        for file in ("all_predictions", "summary"):
            extra.update((DATA / f"m{k}k.{file}.csv").read_bytes())
    assert extra.hexdigest() == "cc92a735d0d5327f776dd09eca6b763fc02c765986a033471c46a5cdd60b26b3"


def sources():
    squad = json.loads((DATA / "squad.json").read_bytes())
    qa1 = [
        (q, p["context"])
        for d in squad["data"]
        for p in d["paragraphs"]
        for q in p["qas"]
        if not q["is_impossible"]
    ]
    qa2 = json.loads((DATA / "hotpotqa.json").read_bytes())
    return {"qa_1": qa1[:500], "qa_2": qa2[:500]}


def annotate(row, source):
    """Match whole source documents and map original annotations into the archived context."""
    text = row["context"]
    headers = list(re.finditer(r"(?m)^Document (\d+):\n", text))
    n = len(headers)
    assert [int(m[1]) for m in headers] == list(range(1, n + 1))
    docs = [
        text[m.end() : (headers[i + 1].start() if i + 1 < n else len(text)) - 2]
        for i, m in enumerate(headers)
    ]
    order = list(range(n))
    random.Random(42).shuffle(order)

    def locate(index, passage):
        slot = order.index(index)
        assert docs.count(passage) == 1 and docs[slot] == passage
        return headers[slot].end()

    starts = []
    if row["task"] == "qa_1":
        q, passage = source
        origin = locate(0, passage)
        assert row["answer"] == [a["text"] for a in q["answers"]]
        for a in q["answers"]:
            start = origin + a["answer_start"]
            assert text.startswith(a["text"], start)
            starts.append(start)
        row["passage"] = passage
        cutoff = 0.875
    else:
        q = source
        assert row["answer"] == [q["answer"]]
        sentences = {}
        for i, (title, parts) in enumerate(q["context"]):
            start = locate(i, title + "\n" + "".join(parts)) + len(title) + 1
            for j, part in enumerate(parts):
                sentences[title, j] = start
                start += len(part)
        starts = [sentences[t, j] for t, j in q["supporting_facts"]]
        cutoff = 0.75
    assert row["question"].endswith("Question: " + q["question"] + " ")
    row["docs"] = n
    row["first_slot"] = order.index(0) + 1
    row["group"] = (
        "early"
        if max(starts) < cutoff * len(text)
        else ("late" if min(starts) >= cutoff * len(text) else "mixed")
    )
    row["all_in_final_quarter"] = min(starts) >= 0.75 * len(text)


def score(row, pred):
    assert pred["answer"] == str(np.array(row["answer"], dtype=object))
    clean = re.sub(r"[\x00-\x1f]", "", pred["predicted_answer"].strip()).strip()
    return any(a.lower() in clean.lower() for a in row["answer"])


def match_predictions(rows):
    # Follow NVIDIA/kvpress evaluation/benchmarks/ruler/calculate_metrics.py.
    for short, model in MODELS.items():
        for arm, (method, ratio) in ARMS.items():
            prefix = run_name(model, method, ratio)
            metrics = json.loads((DATA / f"{prefix}.metrics.json").read_bytes())
            if method == "streaming_llm":
                assert "n_sink=4)" in (DATA / f"{prefix}.config.yaml").read_text()
            blanks = Counter()
            with (DATA / f"{prefix}.predictions.csv").open(encoding="utf-8", newline="") as f:
                seen = set()
                for pred in csv.DictReader(f):
                    if pred["task"] not in ("qa_1", "qa_2"):
                        continue
                    key = pred["task"], pred["question"]
                    assert key not in seen
                    seen.add(key)
                    row = rows[key]
                    assert pred["answer_prefix"] == row["answer_prefix"]
                    assert int(pred["max_new_tokens"]) == row["max_new_tokens"]
                    assert float(pred["compression_ratio"]) == ratio
                    row[short, arm] = score(row, pred)
                    if not pred["predicted_answer"].strip():
                        assert not row[short, arm]
                        blanks[pred["task"]] += 1
                assert seen == rows.keys()
            if blanks:
                print("Blank predictions", short, arm, dict(blanks))
            for task in ("qa_1", "qa_2"):
                hits = sum(row[short, arm] for row in rows.values() if row["task"] == task)
                assert 100 * hits / 500 == metrics[task]["string_match"]


def paired(before, after):
    pairs = Counter(zip(before, after, strict=True))
    return f"{pairs[False, True]}/{pairs[True, False]}"


def table(label, rows):
    for group in ("all", "early", "mixed", "late"):
        selected = [r for r in rows if group == "all" or r["group"] == group]
        for model in MODELS:
            scores = {arm: [r[model, arm] for r in selected] for arm in ARMS}
            counts = " ".join(f"{sum(scores[a]):>5}" for a in ARMS)
            changes = [paired(scores["base"], scores[a]) for a in ARMS if a != "base"]
            changes.append(paired(scores["stream75"], scores["stream87.5"]))
            print(
                f"{label:12} {group:5} {model:5} {len(selected):3} {counts}  "
                + " ".join(f"{s:>7}" for s in changes)
            )


def secondary(length, prompts):
    """Check a candidate row mapping for the independent logs, which omit the questions."""

    def csv_rows(suffix):
        with (DATA / f"m{length // 1024}k.{suffix}.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    predictions = csv_rows("all_predictions")
    summary = csv_rows("summary")
    assert len(summary) == 3 and len(predictions) == 780
    tasks = sorted({p["task"] for p in predictions})
    assert len(tasks) == 13
    # This hypothesized sample/order can be checked against task names and answer arrays.
    sample = np.random.RandomState(42).permutation(500)[:20]
    order = np.random.RandomState(42).permutation(260)
    for task in ("qa_1", "qa_2"):
        rows = [r for r in prompts if r["task"] == task]
        subset = [rows[i] for i in sample]
        candidates = defaultdict(list)
        for row in rows:
            candidates[str(np.array(row["answer"], dtype=object))].append(
                row["all_in_final_quarter"]
            )
        bounds = set()
        hits = {}
        for run in summary:
            arm = run["press"]
            group = [p for p in predictions if p["press"] == arm]
            assert sorted(int(p["index"]) for p in group) == list(range(260))
            assert int(run["errors"]) == 0 and float(run["compression_ratio"]) == 0.2
            assert run["model"] == "NousResearch/Meta-Llama-3.1-8B-Instruct"
            assert int(run["context_length"]) == length and int(run["n"]) == 260
            hits[arm] = 0
            possible = []
            for pred in group:
                group_id, slot = divmod(order[int(pred["index"])], 20)
                assert pred["task"] == tasks[group_id] and int(pred["context_length"]) == length
                assert not pred["error"] and float(pred["compression_ratio"]) == 0.2
                if pred["task"] == task:
                    hits[arm] += score(subset[slot], pred)
                    possible.append(candidates[pred["answer"]])
            assert 100 * hits[arm] / len(subset) == float(run[f"task__{task}"])
            assert len(possible) == 20 and all(possible)
            bounds.add(
                (
                    sum(map(all, possible)),
                    sum(map(any, possible)),
                    sum(len(x) == 1 for x in possible),
                )
            )
        ((lower, upper, unique),) = bounds
        quarter = sum(r["all_in_final_quarter"] for r in subset)
        assert lower <= quarter <= upper
        print(
            "Inferred sample",
            length,
            task,
            "n=20, unique references",
            unique,
            "all starts in final quarter",
            quarter,
            "bounds from references alone",
            (lower, upper),
            "hits",
            hits,
        )


def main():
    verify_cache()
    source = sources()
    for length in (4096, 8192, 16384):
        with gzip.open(DATA / f"qa-{length}.json.gz", "rt", encoding="utf-8") as f:
            prompts = json.load(f)
        rows = {(r["task"], r["question"]): r for r in prompts}
        assert len(prompts) == len(rows) == 1000
        for task in source:
            subset = [r for r in prompts if r["task"] == task]
            for row, item in zip(subset, source[task], strict=True):
                annotate(row, item)
            slots = Counter((r["docs"], r["first_slot"]) for r in subset)
            quarter = sum(r["all_in_final_quarter"] for r in subset)
            print(
                length,
                task,
                "counts by (docs, first source slot)",
                dict(sorted(slots.items())),
                "all starts in last quarter",
                quarter,
            )
        secondary(length, prompts)
        if length == 4096:
            saved = rows
        else:
            assert rows.keys() == saved.keys()
    match_predictions(saved)
    qa1, qa2 = ([r for r in saved.values() if r["task"] == t] for t in source)
    shared = {r["passage"] for r in qa1 if r["group"] == "early"} & {
        r["passage"] for r in qa1 if r["group"] == "late"
    }
    print("Verified 20 KVPress and 18 ManifoldKV QA scores. Shared SQuAD paragraphs", len(shared))
    print("4K hits by arm", list(ARMS))
    print("Paired gains/losses for the last four arms vs base, then stream87.5 vs stream75")
    table("SQuAD", qa1)
    table("shared", [r for r in qa1 if r["passage"] in shared])
    for model in MODELS:
        for group in ("early", "late"):
            net = dict.fromkeys(shared, 0)
            for r in qa1:
                if r["passage"] in shared and r["group"] == group:
                    net[r["passage"]] += r[model, "stream87.5"] - r[model, "stream75"]
            signs = Counter((v > 0) - (v < 0) for v in net.values())
            print(
                "Shared paragraphs, net loss/tie/gain", model, group, signs[-1], signs[0], signs[1]
            )
    table("HotpotQA", qa2)
    for n in sorted({r["docs"] for r in qa2}):
        table(f"HotpotQA-{n}", [r for r in qa2 if r["docs"] == n])


if __name__ == "__main__":
    main()
