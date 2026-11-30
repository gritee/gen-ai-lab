"""Score responses.jsonl against the dataset's expected ingredients. Reads files only; never
touches a GPU, so a scoring change costs nothing: rerun it on the saved outputs.

    python src/score_responses.py configs/exp01.yaml            # every model in runs/<experiment>/

That is every vLLM model, plus each hosted baseline that finished (see run_baseline.py). A
baseline that was skipped or did not finish is left out.

Writes, per model directory, model_summary.json (summary) and recipe_scores.jsonl (one line per recipe: its
status and score counts).

How a model's reply is scored
-----------------------------
Two views of the same outputs, so formatting slips and extraction errors can be told apart:

- strict:  only a reply that is, as received, valid JSON matching output_schema counts. Anything
           else scores zero for that recipe. This is what a consumer using json.loads plus a
           schema check gets.
- lenient: every reply is scrubbed first: if it is not valid JSON, mechanical cleanups are tried
           (code fence removed, text around the array removed, bare fractions such as 1/4 or ¼
           turned into decimals), then amounts written as text ("1/4", "¼") become numbers. A
           list that still breaks the schema is scored anyway. Replies that are still not valid
           JSON, or were cut off, score zero.

Each request gets one final status, judged after scrubbing: ok, truncated, invalid_json,
schema_invalid, or request_error. For failure analysis, model_summary.json also records how many
replies were valid JSON and matched the schema before cleanup, and how many each cleanup changed.

Lines are paired by `original_text`, used only as a join key and never scored: the labels' text
is the JSON-LD version of each line, which can differ from the page ("1/4" vs "¼"), so it is not
a fair target. Two texts pair when their letters-and-digits keys (src/line_key.py) are equal, then
when those keys are at least 80% similar. A line the model dropped counts as wrong for every
field; a line it invented stops the recipe being exact. Order is not scored. Per-field rules:

- name: equal after lowercasing and whitespace cleanup, or one name's words are all contained in the
        other's ("almonds" and "slivered almonds" match; "oil" and "olive oil" also match).
        The same rule applies in both views. It was kept as the only name rule after seeing
        exp02 dev results.
- amount: equal numbers within 0.01 (or 0.5%), or both null. In the lenient view a string such as
          "1/4", "1 1/2" or "¼" is first turned into a number; in the strict view it is wrong.
- unit: equal after lowercasing, removing periods, mapping common abbreviations (tbsp, oz, ...)
        and dropping a plural "s". Both null is correct.

A line is exact when name, amount and unit are all correct; a recipe is exact when every expected
line is exact and the model returned no extra lines.

Confidence intervals are 95% percentile intervals from a bootstrap over recipes: lines in one
recipe are not independent, so recipes are the unit that is resampled.
"""

import argparse
import json
import random
import re
import statistics
import sys
import unicodedata
from collections import deque
from difflib import SequenceMatcher
from pathlib import Path

import run_baseline
from line_key import letters_and_digits

ROOT = Path(__file__).resolve().parent.parent

FUZZY_MIN = 0.8          # minimum similarity to pair two original_text values that are not identical
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 0
AMOUNT_ABS_TOL = 0.01
AMOUNT_REL_TOL = 0.005
EXAMPLE_IDS = 20         # how many row ids to keep per failure category

UNIT_ALIASES = {"tbsp": "tablespoon", "tbs": "tablespoon", "tsp": "teaspoon", "c": "cup",
                "oz": "ounce", "lb": "pound", "g": "gram", "gr": "gram", "kg": "kilogram",
                "ml": "milliliter", "l": "liter", "qt": "quart", "pt": "pint", "gal": "gallon"}

# metric name -> (numerator key, denominator key) in a row's counts. Totals are summed over
# recipes before dividing, so long recipes weigh more, as they would for a user.
LINE_METRICS = {
    "recipe_exact": ("recipe_exact", "one"),
    "line_exact": ("exact", "n_exp"),
    "name_acc": ("name", "n_exp"),
    "amount_acc": ("amount", "n_exp"),
    "unit_acc": ("unit", "n_exp"),
}
BEFORE_CLEANUP_METRICS = {
    "valid_json": ("parsed_strict", "one"),
    "schema_valid": ("schema_valid", "one"),
}
CLEANUPS = ("code_fence", "extra_text", "bare_fraction", "text_amount")


# --- schema check (stdlib; covers what output_schema uses) -----------------------------------

def _type_ok(value, t):
    if isinstance(t, list):
        return any(_type_ok(value, x) for x in t)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return {"string": isinstance(value, str), "null": value is None,
            "array": isinstance(value, list), "object": isinstance(value, dict)}.get(t, True)


def schema_error(value, schema, path="$"):
    """First way `value` breaks `schema`, or None. Handles type, required, properties,
    additionalProperties and items."""
    if "type" in schema and not _type_ok(value, schema["type"]):
        return f"{path}: expected {schema['type']}"
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                return f"{path}: missing {key}"
        props = schema.get("properties", {})
        for key, v in value.items():
            if key in props:
                err = schema_error(v, props[key], f"{path}.{key}")
                if err:
                    return err
            elif schema.get("additionalProperties") is False:
                return f"{path}: unexpected {key}"
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            err = schema_error(v, schema["items"], f"{path}[{i}]")
            if err:
                return err
    return None


# --- lenient cleanup -------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_FRACTION = re.compile(r'("amount"\s*:\s*)(?:(\d+)\s+)?(\d+)\s*/\s*(\d+)(?=\s*[,}])')
_BARE_VULGAR = re.compile(r'("amount"\s*:\s*)(\d+)?\s*([\u00bc-\u00be\u2150-\u215e])(?=\s*[,}])')


def _fraction_to_decimal(m):
    whole = int(m.group(2) or 0)
    num, den = int(m.group(3)), int(m.group(4))
    return f"{m.group(1)}{whole + num / den if den else 0}"


def _vulgar_to_decimal(m):
    return f"{m.group(1)}{round(int(m.group(2) or 0) + unicodedata.numeric(m.group(3)), 4)}"


def _bare_fractions(text):
    return _BARE_VULGAR.sub(_vulgar_to_decimal, _FRACTION.sub(_fraction_to_decimal, text))


def recover(raw):
    """For a reply that is not valid JSON: try mechanical cleanups in order, each on top of the
    last, until it parses. Returns (ok, parsed, names of the cleanups that changed the text)."""
    text = (raw or "").strip()
    steps = [
        ("code_fence", lambda s: (_FENCE.search(s).group(1) if _FENCE.search(s) else s).strip()),
        ("extra_text", lambda s: s[s.find("["): s.rfind("]") + 1] if "[" in s and "]" in s else s),
        ("bare_fraction", _bare_fractions),
    ]
    changed = []
    for name, fn in steps:
        new = fn(text)
        if new != text:
            changed.append(name)
        text = new
        try:
            return True, json.loads(text), changed
        except ValueError:
            continue
    return False, None, []


# --- matching and per-line scoring -----------------------------------------------------------

def _norm(s):
    return " ".join(s.split()).casefold() if isinstance(s, str) else ""


def _name_ok(exp, pred):
    """Equal names, or all the words of one name appear in the other. Deliberately tolerant: the
    labels keep some descriptive words and drop others (see data/DATASET.md), so a model that
    adds or omits one is not counted wrong. It also forgives "oil" for "olive oil"."""
    if _norm(exp) == _norm(pred):
        return True
    a, b = (set(re.findall(r"\w+", _norm(x))) for x in (exp, pred))
    return bool(a) and bool(b) and (a <= b or b <= a)


def _unit_key(u):
    if not isinstance(u, str):
        return None
    u = u.casefold().replace(".", "").strip()
    u = UNIT_ALIASES.get(u, u)
    if u not in UNIT_ALIASES.values() and len(u) > 2 and u.endswith("s"):
        u = u[:-1]
    return UNIT_ALIASES.get(u, u)


def _amount_ok(exp, pred):
    if exp is None or pred is None:
        return exp is None and pred is None
    if isinstance(pred, bool) or not isinstance(pred, (int, float)):
        return False
    return abs(exp - pred) <= max(AMOUNT_ABS_TOL, AMOUNT_REL_TOL * abs(exp))


_VULGAR = re.compile(r"^(\d+)?\s*([\u00bc-\u00be\u2150-\u215e])$")
_ASCII_FRACTION = re.compile(r"^(?:(\d+)[\s-]+)?(\d+)\s*/\s*(\d+)$")


def to_number(value):
    """A number for an amount written as text ("1/4", "1 1/2", "¼", "1¼", "0.5"), else None."""
    s = value.strip()
    m = _VULGAR.match(s)                       # before NFKC, which would turn "1½" into "11/2"
    if m:
        return round(int(m.group(1) or 0) + unicodedata.numeric(m.group(2)), 4)
    m = _ASCII_FRACTION.match(s)
    if m and int(m.group(3)):
        return round(int(m.group(1) or 0) + int(m.group(2)) / int(m.group(3)), 4)
    try:
        return float(s)
    except ValueError:
        return None


def normalize_amounts(predicted):
    """Copy of `predicted` with text amounts turned into numbers where possible.
    Returns (list, number of amounts changed). Only the lenient view uses this."""
    out, changed = [], 0
    for p in predicted:
        if isinstance(p, dict) and isinstance(p.get("amount"), str):
            n = to_number(p["amount"])
            if n is not None:
                p, changed = {**p, "amount": n}, changed + 1
        out.append(p)
    return out, changed


def match_lines(expected, predicted):
    """Pair expected and predicted lines by the letters-and-digits key of `original_text`.
    Returns a list of (i, j): expected index, predicted index."""
    ek = [letters_and_digits(e["original_text"]) for e in expected]
    pk = [letters_and_digits(p["original_text"])
          if isinstance(p, dict) and isinstance(p.get("original_text"), str) else "" for p in predicted]
    pairs, free_e, free_p = [], [], set(range(len(pk)))
    waiting = {}
    for j, k in enumerate(pk):
        if k:
            waiting.setdefault(k, deque()).append(j)
    for i, k in enumerate(ek):
        if waiting.get(k):
            j = waiting[k].popleft()
            pairs.append((i, j))
            free_p.discard(j)
        else:
            free_e.append(i)
    candidates = []
    for i in free_e:
        for j in free_p:
            if not (ek[i] and pk[j]):
                continue
            sm = SequenceMatcher(None, ek[i], pk[j], autojunk=False)
            if sm.real_quick_ratio() >= FUZZY_MIN and sm.quick_ratio() >= FUZZY_MIN:
                r = sm.ratio()
                if r >= FUZZY_MIN:
                    candidates.append((r, i, j))
    used_e, used_p = set(), set()
    for _, i, j in sorted(candidates, reverse=True):
        if i not in used_e and j not in used_p:
            pairs.append((i, j))
            used_e.add(i)
            used_p.add(j)
    return pairs


def score_lines(expected, predicted):
    """Counts for one recipe. `predicted` is a list (possibly empty) of whatever the model returned."""
    c = dict.fromkeys(("matched", "name", "amount", "unit", "exact"), 0)
    c["n_exp"], c["n_pred"] = len(expected), len(predicted)
    for i, j in match_lines(expected, predicted):
        e, p = expected[i], predicted[j]
        ok = {
            "name": _name_ok(e["name"], p.get("name")),
            "amount": _amount_ok(e["amount"], p.get("amount")),
            "unit": _unit_key(e["unit"]) == _unit_key(p.get("unit")),
        }
        c["matched"] += 1
        for k, v in ok.items():
            c[k] += v
        c["exact"] += all(ok.values())
    c["recipe_exact"] = int(c["exact"] == c["n_exp"] == c["n_pred"])
    c["one"] = 1
    return c


# --- one recipe ------------------------------------------------------------------------------

def classify(rec, schema):
    """What happened to one request, and the lines to score under each view.

    Returns (row_info, strict_list, lenient_list); the lists are [] when nothing is scorable.
    `parsed_strict` and `schema_valid` describe the reply as received; `status`, `schema_error`
    and `cleanups` describe it after scrubbing.
    """
    info = {"id": rec["id"], "status": "ok", "parsed_strict": 0, "schema_valid": 0,
            "cleanups": [], "schema_error": None, "amounts_normalized": 0}
    if rec.get("error"):
        info["status"] = "request_error"
        return info, [], []
    if rec["finish_reason"] == "length":
        info["status"] = "truncated"
        return info, [], []
    strict = []
    if rec["parse_error"] is None:
        parsed = rec["parsed"]
        info["parsed_strict"] = 1
        if schema_error(parsed, schema) is None:
            info["schema_valid"] = 1
            strict = parsed
    else:
        ok, parsed, info["cleanups"] = recover(rec["raw_output"])
        if not ok:
            info["status"] = "invalid_json"     # includes empty replies
            return info, [], []
    lenient = []
    if isinstance(parsed, list):
        lenient, info["amounts_normalized"] = normalize_amounts(parsed)
        parsed = lenient
        if info["amounts_normalized"]:
            info["cleanups"] = info["cleanups"] + ["text_amount"]
    info["schema_error"] = schema_error(parsed, schema)
    if info["schema_error"]:
        info["status"] = "schema_invalid"
    return info, strict, lenient


# --- aggregation -----------------------------------------------------------------------------

def _ratio(rows, num, den):
    n, d = sum(r[num] for r in rows), sum(r[den] for r in rows)
    return (n / d if d else None), n, d


def summarize(rows, metrics, rng):
    """value, num, den and a 95% bootstrap interval (resampling recipes) for each metric."""
    out = {}
    resamples = [[rows[k] for k in (rng.randrange(len(rows)) for _ in rows)] for _ in range(BOOTSTRAP_N)]
    for name, (num, den) in metrics.items():
        value, n, d = _ratio(rows, num, den)
        draws = sorted(v for v in (_ratio(s, num, den)[0] for s in resamples) if v is not None)
        lo = draws[int(0.025 * len(draws))] if draws else None
        hi = draws[min(int(0.975 * len(draws)), len(draws) - 1)] if draws else None
        out[name] = {"value": value, "ci95": [lo, hi], "num": n, "den": d}
    return out


def _pct(values, q):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def performance(records):
    ok = [r for r in records if not r["error"]]
    lat = [r["latency_s"] for r in ok]
    ttft = [r["ttft_s"] for r in ok if r["ttft_s"] is not None]
    comp = [r["completion_tokens"] for r in ok if r["completion_tokens"] is not None]
    return {
        "end_to_end_latency_s": {"mean": statistics.mean(lat), "p50": _pct(lat, .5), "p95": _pct(lat, .95)},
        "ttft_s": {"p50": _pct(ttft, .5), "p95": _pct(ttft, .95)},
        "completion_tokens": {"mean": statistics.mean(comp), "p50": _pct(comp, .5),
                              "max": max(comp), "total": sum(comp)} if comp else {},
    } if ok else {}


def token_cost(meta, records, n_rows):
    """Hosted models: the tokens the API reported x the configured prices. If any successful
    reply lacks token counts, no cost is given, since a partial sum would be too low."""
    ok = [r for r in records if not r["error"]]
    price_in = meta["price_per_1m_input_tokens_usd"]
    price_out = meta["price_per_1m_output_tokens_usd"]
    out = {"price_per_1m_input_tokens_usd": price_in, "price_per_1m_output_tokens_usd": price_out,
           "run_wall_s": meta.get("run_wall_s"), "concurrency": meta.get("concurrency"),
           "excludes": "failed requests, which the provider may still bill; discounts"}
    without = sum(r["prompt_tokens"] is None or r["completion_tokens"] is None for r in ok)
    if without or not ok:
        return {**out, "replies_without_token_counts": without}
    tokens_in = sum(r["prompt_tokens"] for r in ok)
    tokens_out = sum(r["completion_tokens"] for r in ok)
    total = (tokens_in * price_in + tokens_out * price_out) / 1_000_000
    return {**out, "input_tokens": tokens_in, "output_tokens": tokens_out, "usd_run_only": total,
            "usd_per_request": total / n_rows, "usd_per_1000_requests": total / n_rows * 1000}


def cost(meta, n_rows, records=()):
    """GPU models: hourly price x run duration / requests. Duration is the time sending requests
    only: server start-up, which is also billed, is not in run_wall_s. Hosted: see token_cost."""
    if meta.get("billing") == "tokens":
        return token_cost(meta, records, n_rows)
    price, wall = meta.get("price_per_hour_usd"), meta.get("run_wall_s")
    if price is None or wall is None:
        return {}
    total = price * wall / 3600
    return {"price_per_hour_usd": price, "run_wall_s": wall, "concurrency": meta.get("concurrency"),
            "gpu_name": meta.get("gpu_name"), "usd_run_only": total,
            "usd_per_request": total / n_rows, "usd_per_1000_requests": total / n_rows * 1000,
            "excludes": "server start-up and model loading time"}


# --- entry points ----------------------------------------------------------------------------

def evaluate(model_dir, cfg):
    """Read <model_dir>/responses.jsonl and run_info.json (price, duration), write
    <model_dir>/model_summary.json and recipe_scores.jsonl, and return the results dict."""
    from run_experiment import select_rows   # lazy: run_experiment imports this module

    model_dir = Path(model_dir)
    expected = {r["id"]: r["expected"] for r in select_rows(cfg)}
    records = {}
    for line in (model_dir / "responses.jsonl").read_text().splitlines():
        rec = json.loads(line)
        records[rec["id"]] = rec
    meta_path = model_dir / "run_info.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    schema = cfg["output_schema"]

    rows, recipe_scores = [], []
    for rid, exp in expected.items():
        rec = records.get(rid) or {"id": rid, "error": "no output line", "finish_reason": None}
        info, strict_list, lenient_list = classify(rec, schema)
        lenient, strict = score_lines(exp, lenient_list), score_lines(exp, strict_list)
        rows.append({**info, **{f"lenient_{k}": v for k, v in lenient.items()},
                     **{f"strict_{k}": v for k, v in strict.items()}, "one": 1})
        recipe_scores.append({**info, "lenient": lenient, "strict": strict})

    rng = random.Random(BOOTSTRAP_SEED)
    scoring = {}
    for view in ("lenient", "strict"):
        view_rows = [{k.removeprefix(f"{view}_"): v for k, v in r.items() if k.startswith(f"{view}_")}
                     for r in rows]
        scoring[view] = summarize(view_rows, LINE_METRICS, rng)

    statuses = {}
    for r in rows:
        statuses.setdefault(r["status"], []).append(r["id"])
    results = {
        "model": meta.get("model") or model_dir.name,
        "rows": len(rows),
        "rows_without_output": sum(1 for rid in expected if rid not in records),
        "scoring": scoring,
        "before_cleanup": summarize(rows, BEFORE_CLEANUP_METRICS, rng),
        "cleanups": {name: sum(name in r["cleanups"] for r in rows) for name in CLEANUPS},
        "row_status": {k: {"count": len(v), "example_ids": v[:EXAMPLE_IDS]}
                       for k, v in sorted(statuses.items(), key=lambda kv: -len(kv[1]))},
        "performance": performance(list(records.values())),
        "cost": cost(meta, len(rows), list(records.values())),
        "method": {"bootstrap_n": BOOTSTRAP_N, "bootstrap_seed": BOOTSTRAP_SEED,
                   "fuzzy_min": FUZZY_MIN, "split": cfg["dataset"]["split"]},
    }
    (model_dir / "model_summary.json").write_text(json.dumps(results, indent=2))
    with open(model_dir / "recipe_scores.jsonl", "w") as f:
        for r in recipe_scores:
            f.write(json.dumps(r) + "\n")
    return results


def _fmt(m):
    return "n/a" if m["value"] is None else f"{m['value']:.1%} [{m['ci95'][0]:.1%}, {m['ci95'][1]:.1%}]"


def _cli():
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--run-dir", help="default: runs/<experiment>")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    run_dir = Path(args.run_dir) if args.run_dir else ROOT / "runs" / cfg["experiment"]
    hosted = []
    for b in run_baseline.baselines(cfg):
        if run_baseline.is_complete(run_dir / b["name"]):
            hosted.append(b)
        else:
            print(f"not scoring baseline {b['name']}: it has no finished results")
    if run_baseline.read_info(run_dir).get("skip_baseline") and not hosted:
        print("this run skipped the hosted baseline (--skip-baseline)")
    for m in cfg["models"] + hosted:
        res = evaluate(run_dir / m["name"], cfg)
        print(f"\n{m['name']}  ({res['rows']} recipes, split {res['method']['split']})")
        for view in ("lenient", "strict"):
            print(f"  -- {view} scoring")
            for k, v in res["scoring"][view].items():
                print(f"  {k:<18} {_fmt(v)}")
        print("  -- before cleanup")
        for k, v in res["before_cleanup"].items():
            print(f"  {k:<18} {_fmt(v)}")
        print("  cleanups applied:", res["cleanups"])
        print("  row status:", {k: v["count"] for k, v in res["row_status"].items()})


if __name__ == "__main__":
    _cli()
