#!/usr/bin/env python3
"""Drop rows whose input is longer than a token limit from data/dataset.jsonl.

Removed rows are appended in full to data/excluded.jsonl (with token count and
reason) so the step can be undone. Run pipeline/make_manifest.py and make_splits.py afterwards.

Needs `tokenizers` and `huggingface_hub` (not in requirements.txt: this is
the only script that does). Tokens are counted with the Qwen2.5 tokenizer, so
counts for other model families will differ by a few percent.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parent.parent / "data"
TOKENIZER = "Qwen/Qwen2.5-1.5B-Instruct"
SAMPLE = 200_000  # chars; longer inputs are extrapolated, they are far over any limit


def count_tokens(tok, text):
    n = len(tok.encode(text[:SAMPLE]).ids)
    return n if len(text) <= SAMPLE else int(n * len(text) / SAMPLE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=8192)
    args = ap.parse_args()
    tok = Tokenizer.from_file(hf_hub_download(TOKENIZER, "tokenizer.json"))
    path = DATA / "dataset.jsonl"
    kept, dropped = [], []
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        n = count_tokens(tok, row["input"])
        (dropped if n > args.max_tokens else kept).append((row, n))
    with open(DATA / "excluded.jsonl", "a", encoding="utf-8") as f:
        for row, n in dropped:
            f.write(json.dumps({"reason": f"input > {args.max_tokens} tokens ({TOKENIZER})",
                                "input_tokens": n, **row}, ensure_ascii=False) + "\n")
    with open(path, "w", encoding="utf-8") as f:
        for row, _ in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)}, dropped {len(dropped)}: ids {[r['id'] for r, _ in dropped]}")


if __name__ == "__main__":
    main()
