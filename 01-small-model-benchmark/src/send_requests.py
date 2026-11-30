"""Send dataset rows to an OpenAI-compatible endpoint and write one line per request.

Knows nothing about Vast.ai or GPUs: it needs a base URL and a model name, so the same code
serves the small models and a hosted reference model. Standard library only.

    python src/send_requests.py configs/exp01.yaml --base-url http://host:8000 --model Qwen/Qwen2.5-0.5B-Instruct \\
        --out /tmp/responses.jsonl --limit 5
    # hosted reference model: --base-url https://api.example.com --api-key-env MY_KEY_VAR

Two optional request settings come from the config (absent means off, so older configs behave as
they did): `runner.prefill` starts the assistant's reply with that text (for example "[") so the
model continues a JSON array instead of opening with a code fence or a sentence, and
`sampling.stop` lists strings that end the reply (for example "```", to cut a trailing fence).
Prefill uses vLLM's `continue_final_message`, which hosted APIs may not support.

Requests are streamed, so time to first token is measured. Failed requests are recorded in the
output file, not raised, and are never retried: a retry would hide the failure and distort latency.
"""

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMPLEMENTED = True


def load_prompt(cfg):
    """The system prompt. Raises if the file is missing or empty, so a bad prompt fails early."""
    path = ROOT / cfg["prompt"]["base_file"]
    text = path.read_text().strip() if path.exists() else ""
    if not text:
        raise ValueError(f"System prompt is missing or empty: {path}")
    return text


def _request_body(row, model, system_prompt, cfg):
    s = cfg["sampling"]
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": row["input"]}],
        "temperature": s["temperature"],
        "max_tokens": s["max_tokens"],
        "seed": s["seed"],
        "stream": True,
        "stream_options": {"include_usage": True},   # usage arrives in the final chunk
    }
    if s.get("stop"):
        body["stop"] = s["stop"]
    prefill = cfg["runner"].get("prefill")
    if prefill:
        # The reply continues this text. The server returns only what the model adds, so
        # _one_request puts the prefill back in front before parsing.
        body["messages"].append({"role": "assistant", "content": prefill})
        body["add_generation_prompt"] = False
        body["continue_final_message"] = True
    if cfg.get("constrained_decoding"):
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "ingredients", "schema": cfg["output_schema"]},
        }
    return body


def _one_request(row, url, headers, body, timeout_s, prefill=None):
    """Send one request. Returns the record to write; never raises.
    raw_output is the prefill (if any) followed by what the model generated."""
    rec = {"id": row["id"], "prefill": prefill, "raw_output": None, "parsed": None, "parse_error": None,
           "prompt_tokens": None, "completion_tokens": None, "finish_reason": None,
           "latency_s": None, "ttft_s": None, "error": None}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    t0 = time.perf_counter()
    parts = []
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for line in resp:
                line = line.decode().strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                if chunk.get("usage"):
                    rec["prompt_tokens"] = chunk["usage"].get("prompt_tokens")
                    rec["completion_tokens"] = chunk["usage"].get("completion_tokens")
                for choice in chunk.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        if rec["ttft_s"] is None:
                            rec["ttft_s"] = time.perf_counter() - t0
                        parts.append(piece)
                    if choice.get("finish_reason"):
                        rec["finish_reason"] = choice["finish_reason"]
    except urllib.error.HTTPError as e:
        rec["error"] = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
    except Exception as e:   # timeouts, connection resets, malformed stream
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["latency_s"] = time.perf_counter() - t0
    if rec["error"] is None:
        rec["raw_output"] = (prefill or "") + "".join(parts)
        try:
            rec["parsed"] = json.loads(rec["raw_output"])   # strict: lenient cleanup is a scoring choice
        except ValueError as e:
            rec["parse_error"] = str(e)
    return rec


def run(rows, base_url, model, cfg, responses_path, api_key=None, log=print):
    """Send every row to `base_url`/v1/chat/completions and write `responses_path` (responses.jsonl).

    rows: list of dataset dicts (id, input, expected).
    model: the model name the server expects in requests (the Hugging Face ID).
    cfg: the full experiment config (prompt, sampling, schema, runner settings).
    api_key: bearer token, only for hosted endpoints.
    Returns {"requests": n, "errors": n}. Raises only if every request failed, which means the
    server or the setup is broken rather than the model being wrong.
    """
    system_prompt = load_prompt(cfg)
    url = base_url.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    timeout_s = cfg["runner"]["request_timeout_s"]
    prefill = cfg["runner"].get("prefill")
    workers = cfg["runner"]["concurrency"]

    lock = threading.Lock()
    done = errors = 0
    with open(responses_path, "w") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        def work(row):
            nonlocal done, errors
            rec = _one_request(row, url, headers, _request_body(row, model, system_prompt, cfg),
                               timeout_s, prefill)
            with lock:   # one line per request, written as it finishes so a crash keeps progress
                out.write(json.dumps(rec) + "\n")
                out.flush()
                done += 1
                errors += rec["error"] is not None
                if done % 25 == 0 or done == len(rows):
                    log(f"  {done}/{len(rows)} requests done, {errors} errors")
        list(pool.map(work, rows))   # list() re-raises anything unexpected from a worker
    if errors == len(rows):
        raise RuntimeError(f"All {len(rows)} requests failed; first error in {responses_path}")
    return {"requests": len(rows), "errors": errors}


def _cli():
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="responses.jsonl path to write")
    ap.add_argument("--limit", type=int, help="only the first N rows, for a quick check")
    ap.add_argument("--api-key-env", help="name of the environment variable holding the API key")
    args = ap.parse_args()

    from run_experiment import select_rows   # lazy: run_experiment imports this module
    cfg = yaml.safe_load(Path(args.config).read_text())
    rows = select_rows(cfg)[: args.limit]
    key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not key:
        sys.exit(f"${args.api_key_env} is not set")
    print(run(rows, args.base_url, args.model, cfg, args.out, api_key=key))


if __name__ == "__main__":
    _cli()
