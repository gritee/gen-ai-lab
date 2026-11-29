"""Aggregate results.json across models into summary.md. Reads files only.

    python src/report.py configs/exp02.yaml             # writes runs/<experiment>/summary.md

Run evaluate.py first: this reads each model's results.json, per_row.jsonl and, if present,
run_meta.json. It reports numbers only. It does not say which model to recommend.

Differences between two models are paired: both answered the same recipes, so each bootstrap
draw picks one set of recipes and scores both models on it. Use that interval, not the overlap
of the two separate intervals, to decide whether a gap is real. With more than two models,
each is compared with the last one in the config.
"""

import argparse
import json
import random
from pathlib import Path

from evaluate import BOOTSTRAP_N, BOOTSTRAP_SEED, LINE_METRICS, PARSE_METRICS, ROOT, _ratio

PARSE_LABELS = {
    "strict_parse": "Parses as is",
    "schema_valid": "Schema valid, as is",
    "lenient_parse": "Parses to a list after cleanup",
}
LINE_LABELS = {
    "recipe_exact": "Recipe exact",
    "line_exact": "Line exact (name, amount, unit)",
    "line_recall": "Line recall",
    "line_precision": "Line precision",
    "name_acc": "Name accuracy (tolerant)",
    "name_exact_acc": "Name accuracy (equal only)",
    "amount_acc": "Amount accuracy",
    "unit_acc": "Unit accuracy",
}
VIEWS = {
    "lenient": "Lenient: mechanical cleanup allowed",
    "strict": "Strict: only valid JSON that matches the schema",
}


def _table(header, rows):
    """A Markdown table. The first column is left-aligned, the rest right-aligned."""
    lines = [header, ["---"] + ["---:"] * (len(header) - 1)] + rows
    return "\n".join("| " + " | ".join(str(c) for c in line) + " |" for line in lines)


def _rate(m):
    if m["value"] is None:
        return "n/a"
    lo, hi = m["ci95"]
    return f"{m['value']:.1%} [{lo:.1%}, {hi:.1%}]"


def _num(value, spec, prefix="", suffix=""):
    return "n/a" if value is None else f"{prefix}{value:{spec}}{suffix}"


def _get(d, *keys):
    for k in keys:
        d = (d or {}).get(k)
    return d


def paired_diff(rows_a, rows_b, num, den):
    """(a - b, low, high) for one metric, in rate units. rows_a[i] and rows_b[i] must be the
    same recipe. The 95% interval resamples recipes, keeping each pair together."""
    def diff(idx):
        a = _ratio([rows_a[i] for i in idx], num, den)[0]
        b = _ratio([rows_b[i] for i in idx], num, den)[0]
        return None if a is None or b is None else a - b

    n = len(rows_a)
    rng = random.Random(BOOTSTRAP_SEED)       # same draws for every metric
    draws = sorted(d for d in (diff([rng.randrange(n) for _ in range(n)])
                               for _ in range(BOOTSTRAP_N)) if d is not None)
    if not draws:
        return diff(range(n)), None, None
    return (diff(range(n)), draws[int(0.025 * len(draws))],
            draws[min(int(0.975 * len(draws)), len(draws) - 1)])


def _load(model_dir):
    results_path = model_dir / "results.json"
    if not results_path.exists():
        return None
    per_row = {}
    for line in (model_dir / "per_row.jsonl").read_text().splitlines():
        r = json.loads(line)
        per_row[r["id"]] = r
    meta_path = model_dir / "run_meta.json"
    return {"results": json.loads(results_path.read_text()), "per_row": per_row,
            "meta": json.loads(meta_path.read_text()) if meta_path.exists() else {}}


def _view_rows(per_row, ids, view):
    """Rows for one view, or the parse flags when view is None."""
    if view is None:
        return [{**per_row[i], "one": 1} for i in ids]
    return [per_row[i][view] for i in ids]


def _comparison(names, data, base):
    """Paired differences of every other model against `base`."""
    out = []
    for name in names:
        if name == base:
            continue
        a, b = data[name]["per_row"], data[base]["per_row"]
        if set(a) != set(b):
            raise ValueError(f"{name} and {base} were scored on different recipes: "
                             "rerun evaluate.py for both")
        ids = sorted(a)
        rows = []
        groups = [(None, PARSE_METRICS, PARSE_LABELS)] + [(v, LINE_METRICS, LINE_LABELS) for v in VIEWS]
        for view, metrics, labels in groups:
            for key, (num, den) in metrics.items():
                d, lo, hi = paired_diff(_view_rows(a, ids, view), _view_rows(b, ids, view), num, den)
                if d is None or lo is None:
                    cells = ["n/a", "n/a"]
                else:
                    cells = [f"{d * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]",
                             "yes" if lo <= 0 <= hi else "no"]
                rows.append([labels[key] + (f" ({view})" if view else "")] + cells)
        out += [f"### {name} minus {base}", "",
                _table(["Metric", "Difference in points [95% CI]", "Interval includes 0"], rows), ""]
    return out


def _row_status(names, data):
    statuses = []
    for name in names:
        statuses += [s for s in data[name]["results"]["row_status"] if s not in statuses]
    statuses.sort(key=lambda s: s != "ok")
    rows = []
    for s in statuses:
        cells = [s]
        for name in names:
            res = data[name]["results"]
            count = _get(res["row_status"], s, "count") or 0
            cells.append(f"{count} ({count / res['rows']:.1%})")
        rows.append(cells)
    lines = [_table(["Status"] + names, rows), "", "Example row ids for each failure (up to 5):", ""]
    for name in names:
        examples = [f"{s}: {', '.join(map(str, v['example_ids'][:5]))}"
                    for s, v in data[name]["results"]["row_status"].items() if s != "ok"]
        lines.append(f"- {name}: {'; '.join(examples) or 'none'}")
    return lines


def _performance(names, data):
    specs = [
        ("Latency, median (s)", ("performance", "latency_s", "p50"), ".2f"),
        ("Latency, mean (s)", ("performance", "latency_s", "mean"), ".2f"),
        ("Latency, 95th percentile (s)", ("performance", "latency_s", "p95"), ".2f"),
        ("Time to first token, median (s)", ("performance", "ttft_s", "p50"), ".2f"),
        ("Decode time per token, median (ms)", ("performance", "decode_ms_per_token_p50"), ".1f"),
        ("Prompt tokens, mean", ("performance", "prompt_tokens_mean"), ",.0f"),
        ("Completion tokens, median", ("performance", "completion_tokens", "p50"), ",.0f"),
        ("Completion tokens, mean", ("performance", "completion_tokens", "mean"), ",.0f"),
        ("Completion tokens, max", ("performance", "completion_tokens", "max"), ",.0f"),
    ]
    return _table(["Measure"] + names,
                  [[label] + [_num(_get(data[n]["results"], *path), spec) for n in names]
                   for label, path, spec in specs])


def _cost(names, data):
    specs = [
        ("USD per 1,000 requests", "usd_per_1000_requests", ".2f", "$"),
        ("GPU price per hour (USD)", "price_per_hour_usd", ".4f", "$"),
        ("Time sending requests (s)", "run_wall_s", ",.0f", ""),
        ("Concurrency", "concurrency", "d", ""),
        ("GPU", "gpu_name", "", ""),
    ]
    return _table(["Measure"] + names,
                  [[label] + [_num(_get(data[n]["results"], "cost", key), spec, prefix) for n in names]
                   for label, key, spec, prefix in specs])


def _hardware_note(names, data):
    seen = {(data[n]["meta"].get("instance_id"), data[n]["meta"].get("machine_id")) for n in names}
    if any(None in pair for pair in seen):
        return "**Warning:** the rented machine is not recorded for every model."
    if len(seen) > 1:
        return ("**Warning:** the models did not all run on the same rented machine, so latency "
                "and cost are not comparable.")
    instance, machine = next(iter(seen))
    return f"All models below ran on one rented GPU (instance {instance}, machine {machine})."


def report(run_dir, cfg):
    """Read <run_dir>/<model>/results.json for each model in cfg and write <run_dir>/summary.md."""
    run_dir = Path(run_dir)
    data, missing = {}, []
    for m in cfg["models"]:
        loaded = _load(run_dir / m["name"])
        if loaded:
            data[m["name"]] = loaded
        else:
            missing.append(m["name"])
    if not data:
        raise FileNotFoundError(f"No results.json under {run_dir}: run evaluate.py first")
    names = list(data)
    first = data[names[0]]["results"]

    counts = sorted({data[n]["results"]["rows"] for n in names})
    out = [f"# {cfg['experiment']} summary", "",
           f"Split `{first['method']['split']}`, {' / '.join(map(str, counts))} recipes. "
           "Generated by `src/report.py`; edits here are overwritten.", "",
           _hardware_note(names, data), ""]
    if missing:
        out += [f"**Missing results:** {', '.join(missing)}.", ""]
    for n in names:
        lost = data[n]["results"]["rows_without_output"]
        if lost:
            out += [f"**Warning:** {n} has no output for {lost} recipes; they score as wrong.", ""]

    out += ["## Accuracy", "",
            "Each cell is the rate with its 95% interval (bootstrap over recipes). Line metrics "
            "pool the lines of all recipes. A recipe with no usable reply scores zero on all its "
            "lines. The labels come from a parser and are not ground truth (see `data/DATASET.md`).",
            "", "### Parsing", "",
            _table(["Metric"] + names,
                   [[label] + [_rate(data[n]["results"]["parsing"][key]) for n in names]
                    for key, label in PARSE_LABELS.items()]), ""]
    for view, title in VIEWS.items():
        out += [f"### {title}", "",
                _table(["Metric"] + names,
                       [[label] + [_rate(data[n]["results"]["scoring"][view][key]) for n in names]
                        for key, label in LINE_LABELS.items()]), ""]
    out += ["The tolerant name rule also accepts a name whose words are all in the other name "
            "(\"oil\" for \"olive oil\"). Both name rules ignore letter case.", ""]

    if len(names) > 1:
        out += ["## Paired differences", "",
                "Both models are scored on the same resampled recipes.", ""]
        out += _comparison(names, data, names[-1])

    out += ["## What happened to each request", "",
            "`recovered_*` replies count in the lenient view only. `schema_invalid` replies parse "
            "but break the schema: they score zero in the strict view and are still scored in the "
            "lenient view. `truncated` replies hit the token limit and score zero in both.", ""]
    out += _row_status(names, data)

    out += ["", "## Latency and tokens", "",
            "Measured by the client, over requests that returned no error.", "",
            _performance(names, data), "",
            "## Cost", "",
            "Hourly price times the time spent sending requests, divided by the number of "
            "requests. **It excludes server start-up and model loading**, which are also billed. "
            "It holds only at the concurrency shown.", "",
            _cost(names, data), ""]

    path = run_dir / "summary.md"
    path.write_text("\n".join(out))
    return path


def _cli():
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--run-dir", help="default: runs/<experiment>")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    run_dir = Path(args.run_dir) if args.run_dir else ROOT / "runs" / cfg["experiment"]
    print(f"wrote {report(run_dir, cfg)}")


if __name__ == "__main__":
    _cli()
