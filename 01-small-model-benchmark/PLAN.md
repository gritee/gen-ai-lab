# Exercise 01: Small-model benchmark

Compare two small open-weight LLMs on the same structured-output task, and recommend one on accuracy, cost and latency.

Role being practised: applied AI engineer / forward deployed AI engineer.

## Goal

Given a dataset of text inputs with expected structured outputs, answer:

- Which model is more accurate, and on which kinds of input does each fail?
- What does each cost per 1,000 requests at a realistic load?
- How does each compare with a hosted frontier model as a reference point?

The deliverable is a one-page recommendation written for an imaginary customer, backed by the results files.

## Recommendation criteria

The recommendation depends on three things, in this order:

1. **Accuracy.** Set a minimum bar before running (for example, a schema-valid rate and a per-field accuracy the customer could live with). A model below the bar is not recommended, however cheap or fast it is.
2. **Cost** per 1,000 requests, among the models that clear the bar.
3. **Latency**, among the models that clear the bar.

## Principles

- **Scripts and config files, not a UI.** One config file defines an experiment. One command runs it end to end. The script enforces the order of steps, and the config is the record of what ran.
- **Run and evaluate are separate.** The runner writes raw outputs to disk. The evaluator reads them. Scoring can change without paying for GPU time again.
- **Teardown always happens.** The rented GPU is released when the run finishes or fails.
- **Rigor is traded for experience where it is cheap to do so.** One rented GPU for the whole run, models served on it one after the other, files instead of a database.

## Layout

```
01-small-model-benchmark/
  PLAN.md
  README.md               how to run, in order
  configs/
    exp01.yaml            one file per experiment
  pipeline/               builds the dataset (fetch, build, manifest); see README
  data/
    dataset.jsonl         id, input (cleaned page text), expected (ingredient list) per line
    DATASET.md            how it was built, what the labels mean
  prompts/
    base_v1.txt           system prompts are versioned: a new file per change, never edited
    base_v2.txt           after use. Each config names the one it uses.
  src/
    gpu_server.py         rent one GPU, serve each model on it with vLLM, tear down
    send_requests.py      send dataset to an endpoint, write raw responses
    score_responses.py    score raw responses against expected
    build_report.py       build the report comparing models
    line_key.py           key for matching ingredient lines
    run_experiment.py     entry point: rent -> send requests -> tear down -> score -> report
  runs/
    exp01/
      config.snapshot.yaml
      <model>/
        responses.jsonl             one line per request
        server_metrics_before.txt
        server_metrics_after.txt
        run_info.json               model, machine, price, duration, concurrency
        vllm.log
        model_summary.json          aggregated results for one model, built by score_responses.py
        recipe_scores.jsonl         one line per recipe: status and score counts, written by
                                    score_responses.py after the GPU is released (rewritten on rescore)
      report.html                   performance and failure analysis comparing the models,
                                    built by build_report.py
  viewer/                 optional, last: HTML page to browse results
```

## Experiment config

Each config file holds everything needed to reproduce a run:

- Dataset path and prompt file
- Output JSON schema
- Models: Hugging Face ID, plus vLLM launch arguments (for example `--max-model-len`)
- Sampling settings: temperature 0, max tokens, seed
- Whether constrained JSON decoding is on
- Concurrency level for the runner
- Provider settings: GPU type, hourly price, region, SSH key file

## Pipeline

`python src/run_experiment.py configs/exp01.yaml` does the following.

Checks first, before anything is rented: the config, the dataset and split, the provider and vLLM
settings, and that `runs/<experiment>` does not already exist.

**Once:**

1. **Provision.** Rent one GPU from Vast.ai in SSH mode, using the stock `vllm/vllm-openai` image. No custom Docker images. Wait until the machine accepts SSH logins.

**For each model in turn, on that same GPU:**

2. **Serve.** Over SSH, stop the previous model (if any), wait until the GPU memory is free, and start `vllm serve` with the model and launch arguments from the config.
3. **Wait for health.** Poll the server until it reports ready. Abort the model if vLLM exits or the wait times out; the run continues with the next model.
4. **Snapshot metrics.** Save `GET /metrics` to `server_metrics_before.txt`.
5. **Run.** Send every dataset row to the OpenAI-compatible endpoint. Write one line per request to `responses.jsonl`.
6. **Snapshot metrics again.** Save to `server_metrics_after.txt`.

**Once, after the last model:**

7. **Tear down.** Destroy the GPU, in a `finally` block so it runs on failure and Ctrl-C too. Confirm it is gone.
8. **Evaluate.** Score each `responses.jsonl` and write `model_summary.json`. This needs no GPU, so a scoring bug costs nothing to fix: rerun it on the saved outputs.
9. **Report.** `build_report.py` writes `report.html` comparing the models, with performance and failure analysis as separate sections.

One rental serves every model so all models are measured on identical hardware. A run is never extended or partly rerun: if anything needs redoing, delete `runs/<experiment>` and run the whole experiment again, so no model is compared against one measured on a different machine.

## What gets recorded

Per request, in `responses.jsonl`:

- Row ID, raw model output, parsed output (or the parse error)
- `prompt_tokens` and `completion_tokens` from the response's `usage` object
- Client-side latency, and time to first token if streaming
- Any request error

Per model run:

- The difference between the two `/metrics` snapshots: server-side latency, time to first token, queue time, tokens generated. Check metric names against the running server; they vary by vLLM version.
- Wall-clock duration of the run, the GPU's hourly price, and which GPU and machine it ran on (`run_info.json`)

## Evaluation

Reported in two parts of `report.html`.

**Performance**, with accuracy in a lenient view (replies cleaned mechanically first) and a strict view (only replies that are valid and match the schema as received):

- **Recipe exact**, the headline: every ingredient line's name, amount and unit correct, with no extra lines.
- **Line exact**, pooled across recipes.
- **Name, amount and unit accuracy.** Both views use one tolerant name rule, chosen after seeing exp02 dev results: the names are equal, or all the words of one are in the other.
- End-to-end latency, time to first token, output length and cost.

`original_text` is only a join key for pairing predicted and expected lines, never scored; see `data/DATASET.md`.

**Failure analysis:** each request's final status after cleanup (`ok`, `truncated`, `invalid_json`, `schema_invalid`, `request_error`), how many replies were valid JSON and matched the schema before cleanup, and how often each cleanup changed a reply.

Also:

- **Confidence intervals** on each rate, so a small gap is not over-read.
- **Failure analysis:** read the wrong outputs, sort them into categories, and count each. This goes in the write-up.
- **Cost:** hourly price x run duration, divided by requests, reported at the concurrency used. Cost per request depends on throughput, so state the load.

## Reference baseline

Run the same dataset and prompt through a hosted frontier model's API using the same `send_requests.py` (it only needs an OpenAI-compatible endpoint, or a thin adapter). This anchors the small models' accuracy and cost.

## Build order

1. `send_requests.py` and `score_responses.py` against any OpenAI-compatible endpoint, with a handful of dataset rows.
2. Launch vLLM on a rented GPU by hand. Run both models. Check the numbers look sane.
3. `gpu_server.py`: rent, serve models over SSH, and tear down through the provider's API.
4. `run_experiment.py`: tie the steps together.
5. Failure analysis and the one-page recommendation.
6. Optional: HTML results viewer.

## Follow-up experiments

Each is a new config file, not new code:

- Prompt variants on the same model
- Constrained decoding on versus off
- Different concurrency levels, for the cost and latency curve
- Base model versus a fine-tuned LoRA adapter of itself, served by vLLM

## Open decisions

- Provider: RunPod or Vast.ai
- The two models to compare
- GPU type, which sets the size of model that fits
- The minimum accuracy bar for a model to be recommended
