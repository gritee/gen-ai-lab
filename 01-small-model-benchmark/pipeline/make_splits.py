#!/usr/bin/env python3
"""Assign every row of data/dataset.jsonl to train, dev or test.

Writes data/splits.json: id -> split, the seed, the hash of the dataset it was built
from, and a pilot subset of dev for quick screening of candidate models.
Test is for final numbers only: score each final configuration on it once.

The split is stratified (input length and ingredient count are balanced across
splits) and grouped (rows from one site, or copies of one recipe, never straddle
splits). Run make_manifest.py --splits afterwards to verify the result and compare
the splits.

Needs numpy and scikit-learn (see requirements.txt).
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from grouping import group_ids

DATA = Path(__file__).resolve().parent.parent / "data"

# Cut points for the strata. Characters, not tokens, to keep this script free of a tokenizer
# (about 3.8 chars per token: 8,000 chars is ~2k tokens, 16,000 is ~4k).
CHAR_CUTS = (8_000, 16_000)
INGREDIENT_CUTS = (6, 12)


def bucket(value, cuts):
    return sum(value > cut for cut in cuts)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", default="train=3,dev=1,test=1",
                    help="split the data into this many equal-ish folds and give each split "
                         "its share (default: 60%% train, 20%% dev, 20%% test)")
    ap.add_argument("--pilot", type=int, default=100, help="rows of dev in the pilot subset")
    args = ap.parse_args()

    path = DATA / "dataset.jsonl"
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate row ids in dataset.jsonl")

    groups = np.array(group_ids(rows))
    strata = np.array([
        f"len{bucket(len(row['input']), CHAR_CUTS)}-ing{bucket(len(row['expected']), INGREDIENT_CUTS)}"
        for row in rows
    ])
    shares = {name: int(n) for name, n in (part.split("=") for part in args.folds.split(","))}
    n_folds = sum(shares.values())
    owners = [name for name, n in shares.items() for _ in range(n)]  # fold number -> split name
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=args.seed)
    splits = {}
    for fold, (_, idx) in enumerate(folds.split(np.zeros(len(rows)), strata, groups)):
        for i in idx:
            splits[str(rows[i]["id"])] = owners[fold]
    dev_ids = sorted(int(i) for i, name in splits.items() if name == "dev")
    pilot = sorted(random.Random(args.seed).sample(dev_ids, min(args.pilot, len(dev_ids))))

    out = {"seed": args.seed, "folds": shares, "dataset_sha256": sha256,
           "stratified_by": {"input_chars_cuts": CHAR_CUTS, "ingredient_cuts": INGREDIENT_CUTS},
           "splits": splits, "pilot": pilot}
    (DATA / "splits.json").write_text(json.dumps(out) + "\n")
    counts = {name: sum(1 for s in splits.values() if s == name) for name in shares}
    print(f"seed {args.seed}: {counts}, pilot {len(pilot)}, groups {len(set(groups.tolist()))}")


if __name__ == "__main__":
    main()
