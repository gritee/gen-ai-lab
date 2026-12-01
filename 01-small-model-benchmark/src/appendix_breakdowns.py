"""Print the figures in APPENDIX.md that report.html does not contain: exact-name scores,
breakdowns by kind of input, and the monthly cost forecast. Reads saved files only.

    python src/appendix_breakdowns.py runs/exp02

Rescores the saved replies with score_responses.py. Stops if the current dataset rows differ from
the ones recorded by the hosted run, or if rescoring disagrees with a saved recipe_scores.jsonl.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

import run_baseline
import score_responses as scorer
from run_experiment import select_rows

HOURS_PER_MONTH = 24 * 30
SMALL, LARGE_SMALL, HOSTED = "qwen2.5-0.5b-instruct", "qwen2.5-7b-instruct", "gpt-6.2-sol"
MODELS = (SMALL, LARGE_SMALL, HOSTED)


def _jsonl(path):
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def _exact_name(exp, pred):
    return scorer._norm(exp) == scorer._norm(pred)


def _line_ok(exp, pred):
    return bool(pred) and (scorer._name_ok(exp["name"], pred.get("name"))
                           and scorer._amount_ok(exp["amount"], pred.get("amount"))
                           and scorer._unit_key(exp["unit"]) == scorer._unit_key(pred.get("unit")))


def _size(n):
    return "1-7 lines" if n <= 7 else "8-11 lines" if n <= 11 else "12+ lines"


def _kind(line):
    if line["amount"] is None:
        return "no amount"
    return "amount and unit" if line["unit"] else "amount, no unit"


def _show(title, counts):
    print(f"  {title}")
    for key, (num, den) in sorted(counts.items()):
        print(f"    {key:<18} {num}/{den} = {num / den:.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    run_dir = ap.parse_args().run_dir
    cfg = yaml.safe_load((run_dir / "config.snapshot.yaml").read_text())
    rows = select_rows(cfg)

    info = {m: json.loads((run_dir / m / "run_info.json").read_text()) for m in MODELS}
    if run_baseline.dataset_hash(rows) != info[HOSTED]["dataset_sha256"]:
        raise SystemExit("the dataset rows differ from the ones the hosted run recorded")
    print(f"{len(rows)} rows, hash matches the hosted run")

    replies = {m: _jsonl(run_dir / m / "responses.jsonl") for m in MODELS}
    for model in MODELS:
        saved = _jsonl(run_dir / model / "recipe_scores.jsonl")
        lists = {}
        for row in rows:
            _, strict, lenient = scorer.classify(replies[model][row["id"]], cfg["output_schema"])
            for view, predicted in (("strict", strict), ("lenient", lenient)):
                if scorer.score_lines(row["expected"], predicted) != saved[row["id"]][view]:
                    raise SystemExit(f"{model} row {row['id']}: rescoring differs from the saved score")
            lists[row["id"]] = lenient
        print(f"\n{model} (lenient cleanup; saved scores reproduced)")

        tolerant = scorer._name_ok
        scorer._name_ok = _exact_name
        scores = [scorer.score_lines(r["expected"], lists[r["id"]]) for r in rows]
        scorer._name_ok = tolerant
        recipes = sum(s["recipe_exact"] for s in scores)
        lines, total = sum(s["exact"] for s in scores), sum(s["n_exp"] for s in scores)
        print(f"  exact names: recipes {recipes / len(rows):.1%}, lines {lines / total:.1%}")

        by_size, by_kind = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
        no_unit = dict.fromkeys(("wrong", "with a wrong unit", "size word as unit"), 0)
        for row in rows:
            predicted = lists[row["id"]]
            score = scorer.score_lines(row["expected"], predicted)
            bucket = by_size[_size(score["n_exp"])]
            bucket[0] += score["recipe_exact"]
            bucket[1] += 1
            pairs = dict(scorer.match_lines(row["expected"], predicted))
            for i, expected in enumerate(row["expected"]):
                pred = predicted[pairs[i]] if i in pairs else None
                ok, kind = _line_ok(expected, pred), _kind(expected)
                by_kind[kind][0] += ok
                by_kind[kind][1] += 1
                if kind == "amount, no unit" and not ok:
                    no_unit["wrong"] += 1
                    if pred and pred.get("unit") is not None:
                        no_unit["with a wrong unit"] += 1
                        no_unit["size word as unit"] += str(pred["unit"]).lower() in ("small", "medium", "large")
        _show("whole recipes correct, by ingredient lines", by_size)
        _show("lines correct, by reference answer", by_kind)
        print(f"  lines with an amount and no unit: {no_unit}")

    # Page length: three equal groups by prompt tokens, as counted by the 7B's server.
    ordered = sorted(rows, key=lambda r: (replies[LARGE_SMALL][r["id"]]["prompt_tokens"], r["id"]))
    saved = _jsonl(run_dir / LARGE_SMALL / "recipe_scores.jsonl")
    third = len(ordered) // 3
    shares = [sum(saved[r["id"]]["lenient"]["recipe_exact"] for r in ordered[i * third:(i + 1) * third]) / third
              for i in range(3)]
    print(f"\n{LARGE_SMALL} recipes correct, shortest to longest third: "
          + ", ".join(f"{s:.1%}" for s in shares))

    gpu_month = info[LARGE_SMALL]["price_per_hour_usd"] * HOURS_PER_MONTH
    per_recipe = json.loads((run_dir / HOSTED / "model_summary.json").read_text())["cost"]["usd_per_request"]
    capacity = HOURS_PER_MONTH * 3600 / (info[LARGE_SMALL]["run_wall_s"] / len(rows))
    print(f"\nmonthly: one GPU kept on ${gpu_month:.0f}; hosted per 10,000 recipes ${per_recipe * 10_000:.0f}")
    print(f"break-even {gpu_month / per_recipe:,.0f} recipes; one GPU at most {capacity:,.0f} a month")


if __name__ == "__main__":
    main()
