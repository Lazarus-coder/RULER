"""Reproduce the RULERv1 QA position check at a fixed size and at 4,096 tokens.

Use Python 3.12 with numpy, tqdm, tenacity and tiktoken (tested with 0.14.0).
Place the two files from scripts/data/synthetic/json/download_qa_dataset.sh in
that json directory. The first tiktoken run may download its cl100k_base vocabulary.
Run this script from the checkout to test, e.g. with db43f92 and 28b3995:

    python /path/to/check_qa_order.py

Match the membership digests and compare position counts across revisions.
Counts for HotpotQA describe all the question's supplied context documents.
There is no model inference. No passage text is printed.
"""

import hashlib
import json
import re
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

SOURCE = Path("scripts/data/synthetic").resolve()
sys.path.insert(0, str(SOURCE))
CONFIG = runpy.run_path(str(SOURCE / "constants.py"))["TASKS"]["qa"]
COUNT = 500
BUDGET = 4096


def load(name):
    argv = [
        "qa.py", "--save_dir=.", "--save_name=unused", f"--dataset={name}",
        "--tokenizer_type=openai", "--tokenizer_path=cl100k_base", "--random_seed=42",
        f"--max_seq_length={BUDGET}", f"--num_samples={COUNT}",
        "--tokens_to_generate", str(CONFIG["tokens_to_generate"]),
        "--template", CONFIG["template"] + CONFIG["answer_prefix"],
    ]
    with patch.object(sys, "argv", argv):
        return runpy.run_path(str(SOURCE / "qa.py"))


def check(name, fixed):
    ns = load(name)
    membership = hashlib.sha256()
    order = hashlib.sha256()
    slots = defaultdict(Counter)
    if not fixed:
        rows = ns["generate_samples"](COUNT, BUDGET, ".")
        assert len(rows) == COUNT
    for i in range(COUNT):
        if fixed:
            text, answers = ns["generate_input_output"](i, 20)
        else:
            row = rows[i]
            assert row["index"] == i and row["length"] <= BUDGET
            text, answers = row["input"] + row["answer_prefix"], row["outputs"]
        q = ns["QAS"][i]
        assert answers == q["outputs"] and q["query"] in text
        context = text.rsplit("\n\nAnswer the question based on the given documents.", 1)[0]
        docs = re.split(r"\n\nDocument \d+:\n", context)[1:]
        if fixed:
            assert len(docs) == 20
        positions = tuple(sorted(docs.index(ns["DOCS"][j]) + 1 for j in q["context"]))
        slots[len(docs)][positions] += 1
        membership.update(json.dumps([q["query"], answers, sorted(docs)]).encode())
        order.update(text.encode())
    print(name, "20 documents" if fixed else "4096 tokens")
    for n, counts in sorted(slots.items()):
        print(n, "documents,", counts.total(), "rows,", len(counts), "distinct slot sets")
        if name == "squad":
            print("slot counts", sorted(counts.items()))
    print("membership", membership.hexdigest(), "order", order.hexdigest())


if __name__ == "__main__":
    for dataset in ("squad", "hotpotqa"):
        check(dataset, True)
        check(dataset, False)
