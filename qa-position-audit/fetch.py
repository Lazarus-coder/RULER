"""Populate ./data from pinned public files. Requires curl, numpy and pyarrow."""

import gzip
import io
import json
import subprocess

import pyarrow.parquet as pq

from audit import ARMS, DATA, MODELS, run_name, verify_cache

LEADERBOARD = "https://huggingface.co/spaces/nvidia/kvpress-leaderboard/resolve/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark"
RULER = "https://huggingface.co/datasets/simonjegou/ruler/resolve/24adceac8a0e6532936e8d721cd9e9084d2e4686"
SECONDARY = "https://huggingface.co/datasets/Srishti280992/manifoldkv-real-ruler-results/resolve/386fcbc702ac00a3c6fc9b642d0af1481dcf3c3d"
SQUAD = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
HOTPOT = "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json"


def cache(name, url, transform=bytes):
    path = DATA / name
    if not path.exists():
        print("Fetching", name, flush=True)
        raw = subprocess.check_output(
            ["curl", "-q", "-fsSL", "--proto", "=https", "--max-time", "600", url]
        )
        packed = transform(raw)
        temp = path.with_suffix(".partial")
        temp.write_bytes(packed)
        temp.replace(path)


def qa_only(raw):
    rows = pq.read_table(io.BytesIO(raw), filters=[("task", "in", ("qa_1", "qa_2"))]).to_pylist()
    compact = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return gzip.compress(compact.encode(), compresslevel=2)


def main():
    DATA.mkdir(exist_ok=True)
    cache("squad.json", SQUAD)
    cache("hotpotqa.json", HOTPOT)
    for length in (4096, 8192, 16384):
        cache(f"qa-{length}.json.gz", f"{RULER}/{length}/test-00000-of-00001.parquet", qa_only)
    for k in (4, 8, 16):
        for file in ("all_predictions", "summary"):
            cache(f"m{k}k.{file}.csv", f"{SECONDARY}/llama_{k}k_cr20_n20/{file}.csv")
    for model in MODELS.values():
        for method, ratio in ARMS.values():
            prefix = run_name(model, method, ratio)
            for file in ("config.yaml", "metrics.json", "predictions.csv"):
                cache(f"{prefix}.{file}", f"{LEADERBOARD}/{prefix}/{file}")
    verify_cache()


if __name__ == "__main__":
    main()
