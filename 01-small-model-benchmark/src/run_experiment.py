"""Entry point: provision -> run -> evaluate -> teardown, for each model, then report.

    python src/run_experiment.py configs/exp01.yaml
    python src/run_experiment.py configs/exp01.yaml --dry-run          # validate, rent nothing
    python src/run_experiment.py configs/exp01.yaml --only qwen2.5-7b-instruct
    python src/run_experiment.py configs/exp01.yaml --force            # redo finished models

Finished models (results.json present) are skipped, so a rerun after a failure only pays for
what is missing. The GPU is released before evaluation, so scoring can never keep it billing.
"""

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

import evaluate
import report
import run
from provision import ProvisionError, VllmServer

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
    names = [m["name"] for m in cfg["models"]]
    if len(set(names)) != len(names):
        sys.exit("Model names must be unique: they are used as directory names.")
    return cfg


def select_rows(cfg):
    """Dataset rows for the configured split (and optional subset such as 'pilot')."""
    d = cfg["dataset"]
    splits = json.loads((ROOT / d["splits_path"]).read_text())
    ids = {int(i) for i, split in splits["splits"].items() if split == d["split"]}
    if d.get("subset"):
        if d["subset"] not in splits:
            sys.exit(f"Subset {d['subset']!r} not found in {d['splits_path']}")
        ids &= set(splits[d["subset"]])
    rows = []
    with open(ROOT / d["path"]) as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in ids:
                rows.append(row)
    if not rows:
        sys.exit("No dataset rows selected: check dataset.split / subset in the config.")
    return rows


def snapshot_config(cfg, config_path, run_dir, force):
    """Save the exact config text next to the results. Refuse to mix runs of different configs."""
    run_dir.mkdir(parents=True, exist_ok=True)
    snap = run_dir / "config.snapshot.yaml"
    text = Path(config_path).read_text()
    if snap.exists() and snap.read_text() != text and not force:
        sys.exit(f"{snap} differs from {config_path}. Use a new experiment name, "
                 f"or --force to overwrite (this also redoes every model).")
    snap.write_text(text)


def fetch_metrics(base_url, path):
    with urllib.request.urlopen(base_url + "/metrics", timeout=30) as resp:
        path.write_bytes(resp.read())


def run_model(cfg, model, rows, model_dir):
    """Provision, run, tear down. Returns metadata about the run. Raises on failure.

    The server is destroyed when the `with` block exits, whatever happens inside it.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    server = VllmServer(cfg["provider"], cfg["vllm"], model["hf_id"])
    with server:
        fetch_metrics(server.base_url, model_dir / "metrics_before.txt")
        t0 = time.time()
        run.run(rows, server.base_url, model["hf_id"], cfg, model_dir / "outputs.jsonl")
        wall_s = time.time() - t0
        fetch_metrics(server.base_url, model_dir / "metrics_after.txt")
        meta = {
            "model": model["name"],
            "hf_id": model["hf_id"],
            "instance_id": server.instance_id,
            "price_per_hour_usd": server.price_per_hour,
            "run_wall_s": wall_s,
            "rows": len(rows),
            "concurrency": cfg["runner"]["concurrency"],
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
    # Server is gone here. Written after teardown so a crash above leaves no half-finished meta.
    (model_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true", help="validate and print the plan; rent nothing")
    ap.add_argument("--only", action="append", metavar="NAME", help="run only this model (repeatable)")
    ap.add_argument("--force", action="store_true", help="redo models that already have results")
    args = ap.parse_args()

    cfg = load_config(args.config)
    models = cfg["models"]
    if args.only:
        unknown = set(args.only) - {m["name"] for m in models}
        if unknown:
            sys.exit(f"Unknown model(s): {', '.join(sorted(unknown))}")
        models = [m for m in models if m["name"] in args.only]

    # Everything that can fail cheaply fails here, before any GPU is rented.
    rows = select_rows(cfg)
    for m in models:
        VllmServer(cfg["provider"], cfg["vllm"], m["hf_id"])   # validates config keys
    run_dir = ROOT / "runs" / cfg["experiment"]
    todo = [m for m in models if args.force or not (run_dir / m["name"] / "results.json").exists()]

    log(f"{cfg['experiment']}: {len(rows)} rows ({cfg['dataset']['split']}"
        f"{'/' + cfg['dataset']['subset'] if cfg['dataset'].get('subset') else ''}), "
        f"concurrency {cfg['runner']['concurrency']}")
    log(f"to run: {[m['name'] for m in todo] or 'nothing'}; "
        f"skipping: {[m['name'] for m in models if m not in todo] or 'nothing'}")
    if args.dry_run:
        return 0

    stubs = [mod.__name__ for mod in (run, evaluate, report) if not mod.IMPLEMENTED]
    if stubs and todo:
        sys.exit(f"Not renting a GPU: {', '.join(stubs)} not implemented yet (see IMPLEMENTED flag).")

    snapshot_config(cfg, args.config, run_dir, args.force)
    failures = {}
    for m in todo:
        model_dir = run_dir / m["name"]
        log(f"=== {m['name']} ===")
        try:
            meta = run_model(cfg, m, rows, model_dir)
            log(f"run finished in {meta['run_wall_s']:.0f}s; GPU released; evaluating")
            evaluate.evaluate(model_dir, cfg)
        except (Exception, KeyboardInterrupt) as e:
            # Teardown already happened in run_model's `with`. One model failing should not
            # stop the others, but Ctrl-C should stop everything.
            if isinstance(e, KeyboardInterrupt):
                log("interrupted; GPU released")
                return 130
            failures[m["name"]] = f"{type(e).__name__}: {e}"
            log(f"FAILED {m['name']}: {failures[m['name']]}")

    try:
        report.report(run_dir, cfg)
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
