"""Score outputs.jsonl against the dataset's expected ingredients. Reads files only; never
touches a GPU, so a scoring change costs nothing: rerun it on the saved outputs.

    python src/evaluate.py configs/exp01.yaml            # every model in runs/<experiment>/

Writes, per model directory, results.json (summary) and per_row.jsonl (one line per recipe, for
paired comparisons in report.py).

How a model's reply is scored
-----------------------------
Two views of the same outputs, so formatting slips and extraction errors can be told apart:

- strict:  only a reply that is valid JSON and matches output_schema counts. Anything else scores
           zero for that recipe. This is what a consumer using json.loads plus a schema check gets.
- lenient: also accept a reply that becomes valid JSON after mechanical cleanup (code fence
           removed, text around the array removed, bare fractions like 1/4 turned into decimals),
           and turn amounts written as text ("1/4", "¼") into numbers. Replies that are still
           not valid JSON, or were cut off, score zero.

Lines are paired by `original_text`, used only as a join key and never scored: the labels' text
is the JSON-LD version of each line, which can differ from the page ("1/4" vs "¼"), so it is not
a fair target. Two texts pair when their letters-and-digits keys (src/textkey.py) are equal, then
when those keys are at least 80% similar. A line the model dropped counts as wrong for every
field; a line it invented counts against precision. Order is not scored. Per-field rules:

- name: equal after lowercasing and whitespace cleanup, or one name's words are all contained in the
        other's ("almonds" and "slivered almonds" match; "oil" and "olive oil" also match).
        `name_exact_acc` reports the stricter equal-only rate next to it.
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

from textkey import letters_and_digits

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
    "line_recall": ("matched", "n_exp"),
    "line_precision": ("matched", "n_pred"),
    "name_acc": ("name", "n_exp"),
    "name_exact_acc": ("name_exact", "n_exp"),
    "amount_acc": ("amount", "n_exp"),
    "unit_acc": ("unit", "n_exp"),
}
PARSE_METRICS = {
    "strict_parse": ("parsed_strict", "one"),
    "schema_valid": ("schema_valid", "one"),
    "lenient_parse": ("parsed_lenient", "one"),
}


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


def _fraction_to_decimal(m):
    whole = int(m.group(2) or 0)
    num, den = int(m.group(3)), int(m.group(4))
    return f"{m.group(1)}{whole + num / den if den else 0}"


def recover(raw):
    """Try mechanical cleanups in order, each on top of the last. Returns (parsed, fix) where fix
    names the first cleanup after which the text parsed, or (None, 'unparseable')."""
    if not raw or not raw.strip():
        return None, "empty_output"
    text = raw.strip()
    steps = [
        ("code_fence", lambda s: (_FENCE.search(s).group(1) if _FENCE.search(s) else s).strip()),
        ("extra_text", lambda s: s[s.find("["): s.rfind("]") + 1] if "[" in s and "]" in s else s),
        ("bare_fraction", lambda s: _FRACTION.sub(_fraction_to_decimal, s)),
    ]
    for name, fn in steps:
        text = fn(text)
        try:
            return json.loads(text), name
        except ValueError:
            continue
    return None, "unparseable"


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
    c = dict.fromkeys(("matched", "name", "name_exact", "amount", "unit", "exact"), 0)
    c["n_exp"], c["n_pred"] = len(expected), len(predicted)
    for i, j in match_lines(expected, predicted):
        e, p = expected[i], predicted[j]
        ok = {
            "name": _name_ok(e["name"], p.get("name")),
            "amount": _amount_ok(e["amount"], p.get("amount")),
            "unit": _unit_key(e["unit"]) == _unit_key(p.get("unit")),
        }
        c["matched"] += 1
        c["name_exact"] += _norm(e["name"]) == _norm(p.get("name"))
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
    """
    info = {"id": rec["id"], "status": "ok", "fix": None, "parsed_strict": 0, "schema_valid": 0,
            "parsed_lenient": 0, "schema_error": None, "amounts_normalized": 0}
    if rec.get("error"):
        info["status"] = "request_error"
        return info, [], []
    if rec["finish_reason"] == "length":
        info["status"] = "truncated"
        return info, [], []
    parsed, fix = (rec["parsed"], None) if rec["parse_error"] is None else recover(rec["raw_output"])
    info["fix"] = fix
    if parsed is None:
        info["status"] = fix                    # empty_output or unparseable
        return info, [], []
    info["parsed_strict"] = int(rec["parse_error"] is None)
    info["parsed_lenient"] = int(isinstance(parsed, list))
    err = schema_error(parsed, schema)
    info["schema_error"] = err
    info["schema_valid"] = int(info["parsed_strict"] and err is None)
    if fix:
        info["status"] = f"recovered_{fix}"     # lenient scores it, strict does not
    elif err:
        info["status"] = "schema_invalid"
    lenient = parsed if isinstance(parsed, list) else []
    lenient, info["amounts_normalized"] = normalize_amounts(lenient)
    strict = parsed if info["schema_valid"] else []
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
    decode = [(r["latency_s"] - r["ttft_s"]) / (r["completion_tokens"] - 1) * 1000 for r in ok
              if r["ttft_s"] is not None and (r["completion_tokens"] or 0) > 1]
    return {
        "latency_s": {"mean": statistics.mean(lat), "p50": _pct(lat, .5), "p95": _pct(lat, .95)},
        "ttft_s": {"p50": _pct(ttft, .5), "p95": _pct(ttft, .95)},
        "decode_ms_per_token_p50": _pct(decode, .5),
        "prompt_tokens_mean": statistics.mean(r["prompt_tokens"] for r in ok),
        "completion_tokens": {"mean": statistics.mean(comp), "p50": _pct(comp, .5),
                              "max": max(comp), "total": sum(comp)},
    } if ok else {}


def cost(meta, n_rows):
    """Hourly price x run duration / requests. Duration is the time sending requests only:
    server start-up, which is also billed, is not in run_wall_s."""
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
    """Read <model_dir>/outputs.jsonl and run_meta.json (price, duration), write
    <model_dir>/results.json and per_row.jsonl, and return the results dict."""
    from run_experiment import select_rows   # lazy: run_experiment imports this module

    model_dir = Path(model_dir)
    expected = {r["id"]: r["expected"] for r in select_rows(cfg)}
    records = {}
    for line in (model_dir / "outputs.jsonl").read_text().splitlines():
        rec = json.loads(line)
        records[rec["id"]] = rec
    meta_path = model_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    schema = cfg["output_schema"]

    rows, per_row = [], []
    for rid, exp in expected.items():
        rec = records.get(rid) or {"id": rid, "error": "no output line", "finish_reason": None}
        info, strict_list, lenient_list = classify(rec, schema)
        lenient, strict = score_lines(exp, lenient_list), score_lines(exp, strict_list)
        rows.append({**info, **{f"lenient_{k}": v for k, v in lenient.items()},
                     **{f"strict_{k}": v for k, v in strict.items()}, "one": 1})
        per_row.append({**info, "lenient": lenient, "strict": strict})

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
        "parsing": summarize(rows, PARSE_METRICS, rng),
        "scoring": scoring,
        "amount_text_normalized": {"rows": sum(1 for r in rows if r["amounts_normalized"]),
                                   "values": sum(r["amounts_normalized"] for r in rows)},
        "row_status": {k: {"count": len(v), "example_ids": v[:EXAMPLE_IDS]}
                       for k, v in sorted(statuses.items(), key=lambda kv: -len(kv[1]))},
        "performance": performance(list(records.values())),
        "cost": cost(meta, len(rows)),
        "method": {"bootstrap_n": BOOTSTRAP_N, "bootstrap_seed": BOOTSTRAP_SEED,
                   "fuzzy_min": FUZZY_MIN, "split": cfg["dataset"]["split"]},
    }
    (model_dir / "results.json").write_text(json.dumps(results, indent=2))
    with open(model_dir / "per_row.jsonl", "w") as f:
        for r in per_row:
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
    for m in cfg["models"]:
        res = evaluate(run_dir / m["name"], cfg)
        print(f"\n{m['name']}  ({res['rows']} recipes, split {res['method']['split']})")
        for k, v in res["parsing"].items():
            print(f"  {k:<18} {_fmt(v)}")
        for view in ("lenient", "strict"):
            print(f"  -- {view} scoring")
            for k, v in res["scoring"][view].items():
                print(f"  {k:<18} {_fmt(v)}")
        print("  row status:", {k: v["count"] for k, v in res["row_status"].items()})


if __name__ == "__main__":
    _cli()
