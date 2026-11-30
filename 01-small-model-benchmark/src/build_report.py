"""Aggregate model_summary.json across models into report.html. Reads files only.

    python src/build_report.py configs/exp02.yaml             # writes runs/<experiment>/report.html

Run score_responses.py first: this reads each model's model_summary.json and, if present, run_info.json.
The page is self-contained (no scripts, no external files) and has two parts, with metrics
explained in tooltips:

- Performance:      how good, how fast and how expensive.
- Failure analysis: what happened to each request, and what lenient cleanup had to do.

It reports numbers only. It does not say which model to recommend.

A finished hosted baseline (see run_baseline.py) appears beside the vLLM models, marked
"(hosted)", with its own cost basis. If there is none, the page says whether it was skipped on
purpose (--skip-baseline) or is missing.
"""

import argparse
import json
from html import escape
from pathlib import Path

import run_baseline
from score_responses import ROOT

VIEWS = {
    "lenient": ("Lenient", "Replies are cleaned before scoring: if one is not valid JSON, code "
                "fences and text around the list are removed and bare fractions become decimals. "
                "Amounts written as text become numbers. A list that still breaks the schema is "
                "scored anyway."),
    "strict": ("Strict", "Only replies that are valid JSON and match the schema as received are "
               "scored. Any other reply scores zero. Names, amounts and units are compared the "
               "same way as in the lenient view."),
}

# key -> (label, tooltip)
ACCURACY = {
    "recipe_exact": ("Recipe exact", "Share of recipes where every expected ingredient line has a "
                     "correct name, amount and unit, and there are no extra lines. Each recipe "
                     "counts once."),
    "line_exact": ("Line exact", "Share of expected ingredient lines, pooled across all recipes, "
                   "with name, amount and unit all correct. A missing line is wrong. Extra lines "
                   "do not affect it."),
    "name_acc": ("Name accuracy", "Share of expected lines with an accepted name. Ignoring case "
                 "and extra spaces, the names are equal or all the words of one are in the other. "
                 "This is tolerant: \"oil\" matches \"olive oil\". A missing line is wrong."),
    "amount_acc": ("Amount accuracy", "Share of expected lines with the right amount, within 0.01 "
                   "or 0.5%, whichever is larger. If the label has no amount, the reply must give "
                   "null. A missing line is wrong."),
    "unit_acc": ("Unit accuracy", "Share of expected lines with a matching unit, ignoring case, "
                 "periods, common abbreviations and plurals. No unit on both sides matches. A "
                 "missing line is wrong."),
}

# label, tooltip, path into model_summary.json, format, prefix
LATENCY = [
    ("End-to-end latency, median", "Time from sending a request to the end of the reply, measured "
     "by the client, so it includes the network. Half of requests are faster.",
     ("performance", "end_to_end_latency_s", "p50"), ".2f", ""),
    ("End-to-end latency, mean", "Average end-to-end time per request. A few very long replies "
     "can raise it noticeably.", ("performance", "end_to_end_latency_s", "mean"), ".2f", ""),
    ("End-to-end latency, 95th percentile", "About 95% of requests finish within this time.",
     ("performance", "end_to_end_latency_s", "p95"), ".2f", ""),
    ("Time to first token, median", "Typical wait from sending a request until the reply starts "
     "to arrive, including the network.", ("performance", "ttft_s", "p50"), ".2f", ""),
]
OUTPUT_LENGTH = [
    ("Median", "The middle reply length.",
     ("performance", "completion_tokens", "p50"), ",.0f", ""),
    ("Mean", "Average reply length. A few very long replies can raise it noticeably.",
     ("performance", "completion_tokens", "mean"), ",.0f", ""),
    ("Maximum", "The longest reply. See the truncated status for how many replies hit the limit.",
     ("performance", "completion_tokens", "max"), ",.0f", ""),
]
COST = [
    ("USD per 1,000 requests", "GPU price per hour times the time spent sending requests, per "
     "1,000 requests. Includes failed replies. Excludes server start-up and model loading, which "
     "are also billed. It is not a cost per successful recipe.",
     ("cost", "usd_per_1000_requests"), ".2f", "$"),
    ("GPU price per hour (USD)", "The recorded price of the rented GPU.",
     ("cost", "price_per_hour_usd"), ".4f", "$"),
    ("Time sending requests (s)", "Total time spent running the dataset.",
     ("cost", "run_wall_s"), ",.0f", ""),
    ("Concurrency", "Requests in flight at once. Cost and latency hold only at this load.",
     ("cost", "concurrency"), "d", ""),
    ("GPU", "The type of GPU used.", ("cost", "gpu_name"), "", ""),
]
# The cost rows used instead when a hosted baseline is shown (followed by the other COST rows).
HOSTED_COST = [
    ("USD per 1,000 requests", "Per 1,000 requests, on a different basis for each kind of model. "
     "Rented GPU: price per hour times the time spent sending requests, excluding start-up and "
     "model loading. Hosted: reported tokens times the configured token prices, excluding failed "
     "requests and discounts.", ("cost", "usd_per_1000_requests"), ".2f", "$"),
    ("Input price per 1M tokens (USD)", "Hosted only: the configured price.",
     ("cost", "price_per_1m_input_tokens_usd"), ".2f", "$"),
    ("Output price per 1M tokens (USD)", "Hosted only: the configured price.",
     ("cost", "price_per_1m_output_tokens_usd"), ".2f", "$"),
    ("Input tokens billed", "Hosted only: total input tokens the API reported.",
     ("cost", "input_tokens"), ",.0f", ""),
    ("Output tokens billed", "Hosted only: total output tokens the API reported.",
     ("cost", "output_tokens"), ",.0f", ""),
]

# Final statuses, judged after cleanup, in display order.
STATUSES = {
    "ok": "After cleanup, the reply is valid JSON and matches the schema. Its ingredients can "
          "still be wrong.",
    "truncated": "The reply hit the token limit. It scores zero in both views.",
    "invalid_json": "The reply is not valid JSON even after cleanup, or is empty. It scores zero "
                    "in both views.",
    "schema_invalid": "After cleanup the reply is valid JSON but breaks the schema. Strict scores "
                      "it zero; lenient still scores it if it is a list.",
    "request_error": "The request failed, so there is no reply to score.",
}
BEFORE_CLEANUP = {
    "valid_json": ("Parses as valid JSON", "Share of all requests whose reply was valid JSON as "
                   "received. Truncated replies and request errors do not count."),
    "schema_valid": ("Matches schema", "Share of all requests whose reply, as received, was valid "
                     "JSON with the required fields and value types. This is what strict scores."),
}
CLEANUP_LABELS = {
    "code_fence": ("Code fence removed", "Kept only the text inside a Markdown code fence."),
    "extra_text": ("Surrounding text removed", "Kept only the text from the first [ to the last ]."),
    "bare_fraction": ("Bare fraction converted", "An unquoted amount such as 1/4 or \u00bc, which "
                      "is not valid JSON, became a decimal."),
    "text_amount": ("Text amount converted", "A quoted amount such as \"1/4\" became a number."),
}

CSS = """
:root { --surface:#fcfcfb; --text:#0b0b0b; --muted:#52514e; --line:#e3e2dc; --track:#efeee9;
        --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; }
@media (prefers-color-scheme: dark) {
  :root { --surface:#1a1a19; --text:#f0efec; --muted:#c3c2b7; --line:#3a3a37; --track:#2a2a28;
          --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; }
}
body { background:var(--surface); color:var(--text); font:15px/1.5 system-ui, sans-serif;
       max-width:1080px; margin:0 auto; padding:24px 16px 120px; }
h1, h2, h3 { line-height:1.25; } h2 { border-top:2px solid var(--line); padding-top:20px; margin-top:40px; }
a { color:var(--s1); } .muted { color:var(--muted); }
table { border-collapse:collapse; width:100%; margin:8px 0 20px; font-variant-numeric:tabular-nums; }
th, td { border-bottom:1px solid var(--line); padding:7px 10px; text-align:right; vertical-align:top; }
th:first-child, td:first-child { text-align:left; }
thead th { font-weight:600; } th.group { text-align:center; }
.ci { display:block; font-size:12px; color:var(--muted); white-space:nowrap; }
.track { display:block; height:8px; background:var(--track); margin-top:4px; min-width:90px; }
.bar { display:block; height:8px; border-radius:0 4px 4px 0; }
.s1 { background:var(--s1); } .s2 { background:var(--s2); } .s3 { background:var(--s3); }
.s4 { background:var(--s4); } .sx { background:var(--muted); }
.wide { overflow-x:auto; }
.key { display:inline-block; width:10px; height:10px; margin-right:5px; }
.tip { position:relative; border-bottom:1px dotted var(--muted); cursor:help; display:inline-block; }
.tip > span { visibility:hidden; opacity:0; position:absolute; left:0; top:calc(100% + 6px); z-index:2;
  width:min(320px, 75vw); background:var(--text); color:var(--surface); padding:8px 10px;
  border-radius:6px; font-size:13px; font-weight:400; text-align:left; line-height:1.4; }
.tip:hover > span, .tip:focus > span { visibility:visible; opacity:1; }
th:not(:first-child) .tip > span { left:auto; right:0; }
"""


def _tip(label, text):
    return (f'<span class="tip" tabindex="0">{escape(label)}'
            f'<span role="tooltip">{escape(text)}</span></span>')


def _table(header, rows, groups=None):
    """An HTML table. Cells are already HTML. groups: [(heading html, columns spanned)]."""
    head = ""
    if groups:
        head += "<tr><th></th>" + "".join(
            f'<th class="group" colspan="{n}">{g}</th>' for g, n in groups) + "</tr>"
    head += "<tr>" + "".join(f"<th>{h}</th>" for h in header) + "</tr>"
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


def _rate(m, series=None):
    """A rate with its interval and, when `series` is given, a bar on a 0-100% scale."""
    if m["value"] is None:
        return "n/a"
    lo, hi = m["ci95"]
    count = escape(f"{m['num']:,} of {m['den']:,}")
    bar = ""
    if series:
        bar = (f'<span class="track" aria-hidden="true"><span class="bar {series}" '
               f'style="width:{m["value"] * 100:.1f}%"></span></span>')
    return (f'<div title="{count}">{m["value"]:.1%}<span class="ci">{lo:.1%} to {hi:.1%}</span>'
            f"{bar}</div>")


def _num(value, spec, prefix=""):
    return "n/a" if value is None else escape(f"{prefix}{value:{spec}}")


def _get(d, *keys):
    for k in keys:
        d = (d or {}).get(k)
    return d


def _load(model_dir):
    results_path = model_dir / "model_summary.json"
    if not results_path.exists():
        return None
    meta_path = model_dir / "run_info.json"
    return {"results": json.loads(results_path.read_text()),
            "meta": json.loads(meta_path.read_text()) if meta_path.exists() else {}}


def _label(name, data):
    return escape(name + (" (hosted)" if data[name]["hosted"] else ""))


def _accuracy(names, data):
    series = {n: f"s{i + 1}" if i < 4 else "sx" for i, n in enumerate(names)}   # never reused
    header = ["Metric"] + [_label(n, data) for _ in VIEWS for n in names]
    groups = [(_tip(title, text), len(names)) for title, text in VIEWS.values()]
    rows = [[_tip(*ACCURACY[key])] +
            [_rate(data[n]["results"]["scoring"][view][key], series[n]) for view in VIEWS for n in names]
            for key in ACCURACY]
    legend = " &nbsp; ".join(f'<span class="key {series[n]}"></span>{_label(n, data)}'
                             for n in names)
    table = _table(header, rows, groups)
    if len(names) > 3:                       # scrolling would clip tooltips, so only when needed
        table = f'<div class="wide">{table}</div>'
    return f"<p>{legend}</p>" + table


def _measures(title, specs, names, data):
    return _table([title] + [_label(n, data) for n in names],
                  [[_tip(label, tip)] +
                   [_num(_get(data[n]["results"], *path), spec, prefix) for n in names]
                   for label, tip, path, spec, prefix in specs])


def _performance_section(names, data):
    out = ['<h2 id="performance">Performance</h2>', "<h3>Accuracy</h3>",
           '<p class="muted">Each rate has a 95% interval from resampling recipes. '
           "Intervals do not cover label or scoring errors. The labels come from a parser and are not ground truth "
           "(see data/DATASET.md).</p>",
           _accuracy(names, data)]
    hosted = [n for n in names if data[n]["hosted"]]
    latency_note = "Requests without a request error, including unusable replies."
    if hosted:
        latency_note += (" Hosted and rented-GPU latency are not like for like: the hardware, "
                         "network route and other users' load differ.")
    out += ["<h3>Latency (seconds)</h3>",
            f'<p class="muted">{escape(latency_note)}</p>',
            _measures("Measure", LATENCY, names, data),
            "<h3>Output length (tokens)</h3>",
            _measures("Measure", OUTPUT_LENGTH, names, data),
            "<h3>Cost</h3>",
            _measures("Measure", HOSTED_COST + COST[1:] if hosted else COST, names, data)]
    if hosted:
        out += ["<h3>Hosted baseline settings</h3>", _hosted_settings(hosted, data)]
    return out


def _hosted_settings(hosted, data):
    def changes(meta):
        parts = [f"{k} removed" if v is None else f"{k} = {json.dumps(v)}"
                 for k, v in meta["params"].items()]
        return "; ".join(parts) or "none"

    specs = [
        ("Model ID", lambda m: m["model_id"]),
        ("API host", lambda m: m["api_host"]),
        ("Run started (UTC)", lambda m: m["started_at"][:16].replace("T", " ")),
        ("Reply prefill", lambda m: json.dumps(m["prefill"]) if m["prefill"] else "off"),
        ("Request settings changed", changes),
        ("Same rows as the GPU run", lambda m: "checked" if m["dataset_verified"]
         else "only row ids checked, not contents"),
    ]
    return _table(["Setting"] + [_label(n, data) for n in hosted],
                  [[escape(label)] + [escape(str(get(data[n]["meta"]))) for n in hosted]
                   for label, get in specs])


def _failure_section(names, data):
    models = [_label(n, data) for n in names]

    def count_cell(count, total):
        return f"{count:,} ({count / total:.1%})"

    seen = {s for n in names for s in data[n]["results"]["row_status"]}
    statuses = [s for s in STATUSES if s in seen or s != "request_error"]
    status_rows = [[_tip(s, STATUSES[s])] +
                   [count_cell(_get(data[n]["results"]["row_status"], s, "count") or 0,
                               data[n]["results"]["rows"]) for n in names] for s in statuses]
    examples = []
    for n in names:
        row_status = data[n]["results"]["row_status"]
        parts = [f"{s}: {', '.join(map(str, row_status[s]['example_ids'][:5]))}"
                 for s in statuses if s != "ok" and s in row_status]
        examples.append(f"<li>{_label(n, data)}. {escape('; '.join(parts) or 'none')}</li>")

    before_rows = [[_tip(label, tip)] +
                   [_rate(data[n]["results"]["before_cleanup"][key]) for n in names]
                   for key, (label, tip) in BEFORE_CLEANUP.items()]
    cleanup_rows = [[_tip(label, tip)] +
                    [count_cell(data[n]["results"]["cleanups"][key], data[n]["results"]["rows"])
                     for n in names] for key, (label, tip) in CLEANUP_LABELS.items()]
    return ['<h2 id="failures">Failure analysis</h2>',
            '<p class="muted">Counted automatically. This does not judge whether a wrong '
            "ingredient is the model's fault or a label or scoring error.</p>",
            "<h3>Final status after cleanup</h3>",
            '<p class="muted">Each request has exactly one status.</p>',
            _table(["Status"] + models, status_rows),
            "<p>Example row ids (up to 5 per status):</p>", f"<ul>{''.join(examples)}</ul>",
            "<h3>Before cleanup</h3>",
            _table(["Check"] + models, before_rows),
            "<h3>Cleanups applied</h3>",
            '<p class="muted">Replies that ended up readable and were changed by each cleanup. One '
            "reply can need several, and a change does not guarantee a correct or schema-valid "
            "result.</p>",
            _table(["Cleanup"] + models, cleanup_rows)]


def _hardware_note(names, data):
    """(is a warning, sentence) about whether the models ran on the same machine."""
    seen = {(data[n]["meta"].get("instance_id"), data[n]["meta"].get("machine_id")) for n in names}
    if any(None in pair for pair in seen):
        return True, "The rented machine is not recorded for every model."
    if len(seen) > 1:
        return True, ("The models did not all run on the same rented machine, so latency and cost "
                      "are not comparable.")
    instance, machine = next(iter(seen))
    return False, f"All models ran on one rented GPU (instance {instance}, machine {machine})."


def report(run_dir, cfg):
    """Read <run_dir>/<model>/model_summary.json for each model in cfg and write <run_dir>/report.html."""
    run_dir = Path(run_dir)
    info = run_baseline.read_info(run_dir)
    data, missing = {}, []
    for m in cfg["models"]:
        loaded = _load(run_dir / m["name"])
        if loaded:
            data[m["name"]] = {**loaded, "hosted": False}
        else:
            missing.append(m["name"])
    no_baseline = []                        # configured baselines without finished results
    for b in run_baseline.baselines(cfg):
        folder = run_dir / b["name"]
        loaded = _load(folder) if run_baseline.is_complete(folder) else None
        if loaded:
            data[b["name"]] = {**loaded, "hosted": True}
        else:
            no_baseline.append(b["name"])
    if not data:
        raise FileNotFoundError(f"No model_summary.json under {run_dir}: run score_responses.py first")
    names = list(data)
    stale = [n for n in names if "before_cleanup" not in data[n]["results"]]
    if stale:
        raise ValueError(f"model_summary.json is from an older score_responses.py for {stale}: rerun it")
    first = data[names[0]]["results"]

    counts = " / ".join(map(str, sorted({data[n]["results"]["rows"] for n in names})))
    warnings = []
    gpu = [n for n in names if not data[n]["hosted"]]
    hosted = [n for n in names if data[n]["hosted"]]
    is_warning, hardware = _hardware_note(gpu, data) if gpu else (True, "No vLLM model results.")
    if hosted and not is_warning:
        hardware = (hardware.replace("All models", "All vLLM models")
                    + " Models marked (hosted) ran on a provider's service.")
    notes = []
    if info.get("skip_baseline") and not hosted:
        notes.append("The hosted baseline was skipped for this run (--skip-baseline).")
    else:
        for name in no_baseline:
            reason = info.get("baseline_errors", {}).get(name, "no finished results")
            warnings.append(f"Hosted baseline {name} is missing: {reason}.")
    for n in hosted:
        errors = data[n]["results"]["row_status"].get("request_error", {}).get("count", 0)
        if errors:
            warnings.append(f"{n}: {errors} requests failed. They score as wrong and are left "
                            "out of latency and cost.")
        if data[n]["results"]["cost"].get("usd_per_1000_requests") is None:
            warnings.append(f"{n}: no cost, because the API did not report tokens for every reply.")
    if is_warning:
        warnings.append(hardware)
    if missing:
        warnings.append(f"Missing results: {', '.join(missing)}.")
    for n in names:
        lost = data[n]["results"]["rows_without_output"]
        if lost:
            warnings.append(f"{n} has no output for {lost} recipes; they score as wrong.")

    title = escape(f"{cfg['experiment']} report")
    body = [f"<h1>{title}</h1>",
            f"<p>Split <code>{escape(first['method']['split'])}</code>, {counts} recipes. "
            "Generated by <code>src/build_report.py</code>; edits here are overwritten.</p>"]
    if not is_warning:
        body.append(f"<p>{escape(hardware)}</p>")
    body += [f"<p>{escape(note)}</p>" for note in notes]
    body += [f"<p><strong>Warning:</strong> {escape(w)}</p>" for w in warnings]
    body += ['<p><a href="#performance">Performance</a> | <a href="#failures">Failure analysis</a></p>',
             '<p class="muted">Hover over or tab to a dotted label for its definition.</p>']
    body += _performance_section(names, data) + _failure_section(names, data)

    page = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{title}</title>\n<style>{CSS}</style>\n</head>\n<body>\n"
            + "\n".join(body) + "\n</body>\n</html>\n")
    path = run_dir / "report.html"
    path.write_text(page, encoding="utf-8")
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
