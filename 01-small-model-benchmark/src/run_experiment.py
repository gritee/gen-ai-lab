"""Entry point. Rent one GPU, serve and run each model on it in turn, release the GPU. Score
each model, run the hosted baseline, then report.

    python src/run_experiment.py configs/<experiment>.yaml
    python src/run_experiment.py configs/<experiment>.yaml --skip-baseline

The hosted baseline (the config's `baselines`, see run_baseline.py) runs by default, and only
if every vLLM model ran. The choice to skip it is saved in the run folder, so scoring and the
report know about it later.

One run directory is one complete run. It refuses to start if runs/<experiment> already has
results: rerunning means deleting it or choosing a new experiment name. Partial reruns are not
supported on purpose, because they could mix models measured on different machines. Within a
run, one rented GPU serves every model, so the comparison is on identical hardware.
The GPU is released before scoring and the baseline, so neither can keep it billing. The
baseline can be added later with run_baseline.py: unlike the vLLM models, it does not depend
on which machine was rented.
"""

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

import build_report
import run_baseline
import score_responses
import send_requests
from gpu_server import ProvisionError, VllmServer, validate_config

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_KEYS = ("experiment", "dataset", "prompt", "output_schema", "sampling",
                 "runner", "vllm", "models", "provider")


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        sys.exit(f"Config is missing top-level keys: {', '.join(missing)}")
    bad = [m for m in cfg["models"] if not m.get("name") or not m.get("hf_id")]
    if bad:
        sys.exit(f"Every model needs a name and an hf_id: {bad}")
    names = [m["name"] for m in cfg["models"]]
    if len(set(names)) != len(names):
        sys.exit("Model names must be unique: they are used as directory names.")
    return cfg


def select_rows(cfg):
    """Dataset rows for the configured split."""
    d = cfg["dataset"]
    splits = json.loads((ROOT / d["splits_path"]).read_text())
    ids = {int(i) for i, split in splits["splits"].items() if split == d["split"]}
    rows = []
    with open(ROOT / d["path"]) as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in ids:
                rows.append(row)
    if not rows:
        sys.exit("No dataset rows selected: check dataset.split in the config.")
    return rows


def start_run_dir(config_path, run_dir, cfg):
    """Create a fresh run directory holding the exact config and prompt text about to run.
    The config only names the prompt file; the copy keeps the run reproducible if it changes."""
    run_dir.mkdir(parents=True, exist_ok=True)   # pre-flight already ensured it is empty or absent
    (run_dir / "config.snapshot.yaml").write_text(Path(config_path).read_text())
    (run_dir / "prompt.snapshot.txt").write_text(send_requests.load_prompt(cfg))


def fetch_metrics(base_url, path):
    with urllib.request.urlopen(base_url + "/metrics", timeout=30) as resp:
        path.write_bytes(resp.read())


def run_model(cfg, model, rows, model_dir, server):
    """Serve one model on the already-rented GPU and send the dataset to it.

    Writes outputs, metrics snapshots and run_info.json into model_dir. Raises on failure.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    try:
        server.serve(model["hf_id"])
        fetch_metrics(server.base_url, model_dir / "server_metrics_before.txt")
        t0 = time.time()
        send_requests.run(rows, server.base_url, model["hf_id"], cfg,
                          model_dir / "responses.jsonl", log=log)
        wall_s = time.time() - t0
        fetch_metrics(server.base_url, model_dir / "server_metrics_after.txt")
    finally:
        # The full vLLM log is kept for every model, failed or not: it is the only place a
        # startup crash's root cause appears, and the machine is destroyed afterwards.
        server.save_log(model_dir / "vllm.log")
    meta = {
        "model": model["name"],
        "hf_id": model["hf_id"],
        "instance_id": server.instance_id,
        "price_per_hour_usd": server.price_per_hour,
        "gpu_name": server.gpu_name,
        "machine_id": server.machine_id,
        "run_wall_s": wall_s,
        "rows": len(rows),
        "concurrency": cfg["runner"]["concurrency"],
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    (model_dir / "run_info.json").write_text(json.dumps(meta, indent=2))
    return meta


def run_hosted(cfg, hosted, rows, run_dir, failures):
    """Run and score each baseline. A failure or Ctrl-C here leaves the vLLM results intact."""
    for b in hosted:
        name = b["name"]
        log(f"=== {name} (hosted) ===")
        try:
            meta = run_baseline.run_baseline(cfg, b, rows, run_dir / name, log=log)
            log(f"run finished in {meta['run_wall_s']:.0f}s, "
                f"{meta['request_errors']} request errors")
            score_responses.evaluate(run_dir / name, cfg)
        except KeyboardInterrupt:
            failures[name] = "interrupted"
            run_baseline.record_error(run_dir, name, "interrupted")
            return
        except Exception as e:
            failures[name] = f"{type(e).__name__}: {e}"
            run_baseline.record_error(run_dir, name, failures[name])
            log(f"FAILED {name}: {failures[name]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--skip-baseline", action="store_true",
                    help="do not run the hosted baseline after the vLLM models")
    args = ap.parse_args()

    cfg = load_config(args.config)
    models = cfg["models"]
    run_dir = ROOT / "runs" / cfg["experiment"]

    # Pre-flight: every check that can fail without a GPU runs here, so nothing is rented
    # until all of them pass. select_rows is both a check (the dataset and split exist and
    # are non-empty) and the source of `rows`.
    rows = select_rows(cfg)
    if not args.skip_baseline:
        problems = run_baseline.config_errors(cfg)
        if problems:
            sys.exit("Not renting a GPU. The hosted baseline runs by default, but:\n  "
                     + "\n  ".join(problems)
                     + "\nFix this, or pass --skip-baseline to run without it.")
    hosted = [] if args.skip_baseline else run_baseline.baselines(cfg)
    validate_config(cfg["provider"], cfg["vllm"])
    try:
        send_requests.load_prompt(cfg)
    except ValueError as e:
        sys.exit(str(e))
    if run_dir.exists() and any(run_dir.iterdir()):
        sys.exit(f"{run_dir} already has results. Delete it or use a new experiment name; "
                 f"a run is never extended, so every model is measured the same way.")
    # Only send_requests.py is guarded: without it a rented GPU would be wasted. Scoring and the
    # report work on saved files after the GPU is released, so if they fail the responses are kept.
    if not send_requests.IMPLEMENTED:
        sys.exit("Not renting a GPU: send_requests.py is not implemented yet "
                 "(see its IMPLEMENTED flag).")

    log(f"{cfg['experiment']}: {len(rows)} rows ({cfg['dataset']['split']}), "
        f"concurrency {cfg['runner']['concurrency']}")
    log(f"models: {[m['name'] for m in models]}")
    log("hosted baseline: " + ("skipped (--skip-baseline)" if args.skip_baseline
                               else str([b["name"] for b in hosted])))

    start_run_dir(args.config, run_dir, cfg)
    run_baseline.write_info(run_dir, {"skip_baseline": args.skip_baseline,
                                      "dataset_sha256": run_baseline.dataset_hash(rows)})
    failures = {}

    # Phase 1: GPU work. Rent one GPU, serve each model on it in turn and run the dataset,
    # then destroy the GPU. The `with` destroys it on any exit, including errors and Ctrl-C.
    ran = []
    try:
        with VllmServer(cfg["provider"], cfg["vllm"], log=log) as server:
            for m in models:
                log(f"=== {m['name']} ===")
                try:
                    meta = run_model(cfg, m, rows, run_dir / m["name"], server)
                except Exception as e:
                    # One model failing should not stop the others.
                    failures[m["name"]] = f"{type(e).__name__}: {e}"
                    log(f"FAILED {m['name']}: {failures[m['name']]}")
                    continue
                ran.append(m)
                log(f"run finished in {meta['run_wall_s']:.0f}s")
    except KeyboardInterrupt:
        log("interrupted; GPU released")
        return 130
    log("GPU released")

    # Phase 2: scoring. Files only, no GPU. A bug here costs nothing to fix: the outputs are on
    # disk, so rerun score_responses.py and build_report.py by hand.
    for m in ran:
        log(f"evaluating {m['name']}")
        try:
            score_responses.evaluate(run_dir / m["name"], cfg)
        except Exception as e:
            failures[f"evaluate {m['name']}"] = f"{type(e).__name__}: {e}"
    # Phase 3: the hosted baseline, only after every vLLM model ran: otherwise the run has to be
    # redone, and the API calls would be paid for twice.
    if len(ran) == len(models):
        run_hosted(cfg, hosted, rows, run_dir, failures)
    else:
        for b in hosted:
            run_baseline.record_error(run_dir, b["name"], "not run: a vLLM model failed")
            log(f"not running baseline {b['name']}: a vLLM model failed")

    if ran:
        try:
            build_report.report(run_dir, cfg)
        except Exception as e:
            failures["report"] = f"{type(e).__name__}: {e}"
    if failures:
        log("failures: " + json.dumps(failures, indent=2))
        return 1
    log("done")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ProvisionError as e:
        sys.exit(f"provision error: {e}")
