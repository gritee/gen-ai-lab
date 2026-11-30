"""Run the hosted reference baseline: the same rows and prompt, sent to a cloud provider's
OpenAI-compatible API. No GPU is involved.

run_experiment.py calls this by default once every vLLM model has run (--skip-baseline opts out).
Run it by hand to add a baseline to a finished run that skipped it or where it failed:

    python src/run_baseline.py configs/<experiment>.yaml
    python src/run_baseline.py configs/<experiment>.yaml --limit 3     # trial, see below

--limit N makes it a trial: only the first N recipes of the config's split are sent, to check
the connection, settings, replies and token use cheaply (the requests are still billed). It
needs no GPU run. Results go to trials/<experiment>/<time>/<baseline>/ (ignored by git), never
into runs/, so a partial baseline cannot end up in a report.

By hand, it first checks that the config's shared settings, the prompt and the rows match what
the run used. It never overwrites a baseline folder: delete runs/<experiment>/<baseline> to retry.

Config (a list, separate from `models`, which are the ones served on the GPU):

    baselines:
      - name: <folder name>
        model_id: <the provider's exact, versioned model ID>
        base_url: https://<host>             # chat_path is appended
        chat_path: /v1/chat/completions      # optional; this is the default
        api_key_env: <NAME OF THE ENVIRONMENT VARIABLE holding the key>
        price_per_1m_input_tokens_usd: <number>
        price_per_1m_output_tokens_usd: <number>
        concurrency: 1                       # optional; default runner.concurrency
        prefill: null                        # optional; default off (runner.prefill is vLLM-only)
        params:                              # optional changes to the request body:
          seed: null                         #   null removes a setting the API rejects
                                             #   any other value adds or replaces one

The key itself never goes in the config and is never written to the run folder.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import send_requests

ROOT = Path(__file__).resolve().parent.parent
INFO_FILE = "experiment_info.json"      # in the run folder: choices and facts about the whole run
REQUIRED = ("name", "model_id", "base_url", "api_key_env",
            "price_per_1m_input_tokens_usd", "price_per_1m_output_tokens_usd")
OPTIONAL = ("chat_path", "concurrency", "prefill", "params")
PROTECTED_PARAMS = ("model", "messages", "stream")
# Settings the baseline must share with the GPU run for the comparison to mean anything.
SHARED_KEYS = ("dataset", "prompt", "output_schema", "sampling", "runner", "constrained_decoding")


def baselines(cfg):
    return cfg.get("baselines") or []


def config_errors(cfg, env=os.environ):
    """Every problem with the `baselines` section that can be found without calling the API."""
    entries = baselines(cfg)
    if not isinstance(entries, list) or not entries:
        return ["no `baselines` are configured"]
    errors = []
    taken = {m["name"] for m in cfg["models"]}
    for i, b in enumerate(entries):
        if not isinstance(b, dict):
            errors.append(f"baselines[{i}] must be a mapping")
            continue
        where = b.get("name") or f"baselines[{i}]"
        missing = [k for k in REQUIRED if b.get(k) in (None, "")]
        if missing:
            errors.append(f"{where}: missing {', '.join(missing)}")
            continue
        unknown = sorted(set(b) - set(REQUIRED) - set(OPTIONAL))
        if unknown:       # a misspelled option, or a key pasted into the config
            errors.append(f"{where}: unknown settings {', '.join(unknown)}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", str(b["name"])):
            errors.append(f"{where}: name is used as a folder name; use letters, digits, . _ -")
        if b["name"] in taken:
            errors.append(f"{where}: name is already used by another model")
        taken.add(b["name"])
        url = urlsplit(str(b["base_url"]))
        local = url.hostname in ("localhost", "127.0.0.1")
        if not url.hostname or not (url.scheme == "https" or (url.scheme == "http" and local)):
            errors.append(f"{where}: base_url must use https, so the key is not sent in clear text")
        if url.username or url.password or url.query:
            errors.append(f"{where}: base_url must not contain credentials or a query string")
        for k in ("price_per_1m_input_tokens_usd", "price_per_1m_output_tokens_usd"):
            if isinstance(b[k], bool) or not isinstance(b[k], (int, float)) or b[k] < 0:
                errors.append(f"{where}: {k} must be a number, 0 or more")
        workers = b.get("concurrency", 1)
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            errors.append(f"{where}: concurrency must be a whole number, 1 or more")
        params = b.get("params") or {}
        if not isinstance(params, dict):
            errors.append(f"{where}: params must be a mapping")
        elif set(params) & set(PROTECTED_PARAMS):
            errors.append(f"{where}: params cannot change {', '.join(PROTECTED_PARAMS)}")
        if not env.get(str(b["api_key_env"])):
            # The value is not echoed: someone may have pasted the key itself here.
            errors.append(f"{where}: the environment variable named by api_key_env is not set")
    return errors


# --- facts about the whole run ---------------------------------------------------------------

def dataset_hash(rows):
    """Identifies the exact rows sent and scored: the dataset is rebuilt in place."""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["id"]):
        h.update(json.dumps([r["id"], r["input"], r["expected"]], sort_keys=True).encode())
    return h.hexdigest()


def read_info(run_dir):
    path = Path(run_dir) / INFO_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def write_info(run_dir, info):
    (Path(run_dir) / INFO_FILE).write_text(json.dumps(info, indent=2))


def record_error(run_dir, name, message):
    """Why a baseline has no results (None clears it), for the report."""
    info = read_info(run_dir)
    errors = info.get("baseline_errors", {})
    if message is None:
        errors.pop(name, None)
    else:
        errors[name] = message
    write_info(run_dir, {**info, "baseline_errors": errors})


def is_complete(model_dir):
    """run_info.json is written only after every row has been sent."""
    return (Path(model_dir) / "run_info.json").exists()


# --- running ---------------------------------------------------------------------------------

def run_baseline(cfg, baseline, rows, model_dir, log=print, dataset_verified=True):
    """Send every row to one hosted model. Writes responses.jsonl, then run_info.json."""
    model_dir = Path(model_dir)
    if model_dir.exists() and any(model_dir.iterdir()):
        raise FileExistsError(f"{model_dir} already has files: delete it to retry this baseline")
    model_dir.mkdir(parents=True, exist_ok=True)
    workers = baseline.get("concurrency", cfg["runner"]["concurrency"])
    prefill = baseline.get("prefill")
    params = baseline.get("params") or {}
    request_cfg = {**cfg, "runner": {**cfg["runner"], "prefill": prefill, "concurrency": workers}}
    started = datetime.now(timezone.utc)
    t0 = time.time()
    counts = send_requests.run(
        rows, baseline["base_url"], baseline["model_id"], request_cfg,
        model_dir / "responses.jsonl", api_key=os.environ[baseline["api_key_env"]], log=log,
        chat_path=baseline.get("chat_path", send_requests.CHAT_PATH), params=params)
    meta = {
        "model": baseline["name"],
        "model_id": baseline["model_id"],
        "billing": "tokens",
        "api_host": urlsplit(baseline["base_url"]).hostname,
        "price_per_1m_input_tokens_usd": baseline["price_per_1m_input_tokens_usd"],
        "price_per_1m_output_tokens_usd": baseline["price_per_1m_output_tokens_usd"],
        "run_wall_s": time.time() - t0,
        "rows": len(rows),
        "request_errors": counts["errors"],
        "concurrency": workers,
        "prefill": prefill,
        "params": params,
        "sampling": cfg["sampling"],
        "dataset_sha256": dataset_hash(rows),
        "dataset_verified": dataset_verified,
        "started_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    (model_dir / "run_info.json").write_text(json.dumps(meta, indent=2))
    return meta


def check_matches_run(cfg, rows, run_dir):
    """For adding a baseline to an existing run. Returns (problems, rows were verified)."""
    import yaml
    run_dir = Path(run_dir)
    snapshot_path = run_dir / "config.snapshot.yaml"
    if not snapshot_path.exists():
        return [f"{run_dir} is not a run folder: run run_experiment.py first"], False
    problems = []
    unfinished = [m["name"] for m in cfg["models"] if not is_complete(run_dir / m["name"])]
    if unfinished:
        problems.append(f"these vLLM models did not finish: {', '.join(unfinished)}")
    snapshot = yaml.safe_load(snapshot_path.read_text())
    changed = [k for k in SHARED_KEYS if cfg.get(k) != snapshot.get(k)]
    if changed:
        problems.append(f"the config differs from the run's snapshot in: {', '.join(changed)}")
    prompt_path = run_dir / "prompt.snapshot.txt"
    if not prompt_path.exists() or prompt_path.read_text() != send_requests.load_prompt(cfg):
        problems.append("the prompt text differs from the run's prompt snapshot, or there is none")
    ids = {r["id"] for r in rows}
    for m in cfg["models"]:
        path = run_dir / m["name"] / "responses.jsonl"
        if path.exists() and {json.loads(x)["id"] for x in path.read_text().splitlines()} != ids:
            problems.append(f"{m['name']} was sent a different set of rows")
    recorded = read_info(run_dir).get("dataset_sha256")
    if recorded and recorded != dataset_hash(rows):
        problems.append("the dataset rows have changed since the run")
    return problems, bool(recorded)


def trial_summary(cfg, rows, meta, model_dir):
    """What a limited trial showed, as lines of text. Nothing here is a benchmark result."""
    from score_responses import classify, token_cost

    records = [json.loads(x) for x in (model_dir / "responses.jsonl").read_text().splitlines()]

    def counts(values):
        values = list(values)
        return ", ".join(f"{v}: {values.count(v)}" for v in sorted(set(values))) or "none"

    ok = [r for r in records if not r["error"]]
    lines = [f"requests: {len(records)}, errors: {len(records) - len(ok)}"]
    errors = [r["error"] for r in records if r["error"]]
    if errors:
        lines.append(f"first error: {errors[0]}")
    lines += [f"finish reasons: {counts(str(r['finish_reason']) for r in ok)}",
              "reply status after cleanup: "
              + counts(classify(r, cfg["output_schema"])[0]["status"] for r in records)]
    cost = token_cost(meta, records, len(records))
    if cost.get("usd_run_only") is None:
        lines.append("cost: unknown, no successful reply with token counts for all of them")
    else:
        largest = max(r["completion_tokens"] for r in ok)
        lines += [f"tokens: {cost['input_tokens']:,} in, {cost['output_tokens']:,} out "
                  f"(largest reply {largest:,} out)",
                  f"cost of successful requests: ${cost['usd_run_only']:.4f}"]
        if len(ok) == len(records):
            lines.append("rough cost for the whole split: "
                         f"${cost['usd_per_request'] * len(rows):.2f} for {len(rows)} recipes, "
                         "extrapolated from this trial")
    return lines


def run_trial(cfg, rows, limit, trial_dir, log=print):
    """Send the first `limit` rows to every configured baseline. Returns True if no request
    failed. Writes only under trial_dir."""
    clean = True
    for b in baselines(cfg):
        model_dir = Path(trial_dir) / b["name"]
        log(f"=== TRIAL {b['name']}: {len(rows[:limit])} of {len(rows)} recipes "
            f"({cfg['dataset']['split']}) ===")
        try:
            meta = run_baseline(cfg, b, rows[:limit], model_dir, log=log)
        except Exception as e:
            clean = False
            log(f"FAILED {b['name']}: {type(e).__name__}: {e}")
            responses = model_dir / "responses.jsonl"
            if responses.exists() and responses.stat().st_size:
                log(f"first error: {json.loads(responses.read_text().splitlines()[0])['error']}")
            continue
        clean = clean and meta["request_errors"] == 0
        for line in trial_summary(cfg, rows, meta, model_dir):
            log(line)
        log(f"saved to {model_dir}")
    return clean


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def main():
    import yaml

    import build_report
    import score_responses
    from run_experiment import load_config, log, select_rows   # lazy: it imports this module

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--run-dir", help="default: runs/<experiment>")
    ap.add_argument("--limit", type=positive_int, metavar="N",
                    help="trial: send only the first N recipes; results are saved under trials/")
    args = ap.parse_args()
    if args.limit and args.run_dir:
        ap.error("--limit saves under trials/ and does not use --run-dir")
    cfg = load_config(args.config)
    run_dir = Path(args.run_dir) if args.run_dir else ROOT / "runs" / cfg["experiment"]
    rows = select_rows(cfg)

    problems = config_errors(cfg)
    if problems:
        sys.exit("Baseline config:\n  " + "\n  ".join(problems))
    if args.limit:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        clean = run_trial(cfg, rows, args.limit, ROOT / "trials" / cfg["experiment"] / stamp, log=log)
        return 0 if clean else 1
    problems, verified = check_matches_run(cfg, rows, run_dir)
    if problems:
        sys.exit("Not sending anything:\n  " + "\n  ".join(problems))
    todo = [b for b in baselines(cfg) if not is_complete(run_dir / b["name"])]
    if not todo:
        sys.exit("Every configured baseline already has results.")
    partial = [str(run_dir / b["name"]) for b in todo
               if (run_dir / b["name"]).exists() and any((run_dir / b["name"]).iterdir())]
    if partial:
        sys.exit("Delete these unfinished baseline folders to retry: " + ", ".join(partial))
    if not verified:
        log("WARNING: this run did not record a dataset hash, so only row ids could be checked, "
            "not their contents. The report will say so.")

    failed = False
    for b in todo:
        log(f"=== {b['name']} (hosted) ===")
        try:
            run_baseline(cfg, b, rows, run_dir / b["name"], log=log, dataset_verified=verified)
            record_error(run_dir, b["name"], None)
            score_responses.evaluate(run_dir / b["name"], cfg)
        except Exception as e:
            failed = True
            message = f"{type(e).__name__}: {e}"
            record_error(run_dir, b["name"], message)
            log(f"FAILED {b['name']}: {message}")
    log(f"wrote {build_report.report(run_dir, cfg)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
