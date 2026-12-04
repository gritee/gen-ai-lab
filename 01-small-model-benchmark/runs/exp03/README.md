# Experiment 03: QLoRA fine-tuning of Qwen2.5-7B-Instruct

**Status: planned.** Nothing has been trained or run. The [config](../../configs/exp03.yaml) is a
draft, and the code it needs is not written yet.

## Question

Does QLoRA fine-tuning on `train` improve Qwen2.5-7B-Instruct on the exp02 extraction task, and
how does accuracy change as training progresses?

The 7B is the model to carry forward from exp02: 19.4% of recipes fully correct on `dev`,
against 63.9% for the hosted reference (see [RECOMMENDATION.md](../../RECOMMENDATION.md)). That
suggests room to improve, not that fine-tuning will close the gap. The base model is rerun in
this experiment; exp02's figure is only a sanity check, since the GPU and concurrency differ.

## Design

| Item | Choice |
|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct`, revision pinned by commit hash |
| Task, prompt, schema | As exp02, with [base_v2.txt](../../prompts/base_v2.txt) unchanged |
| Training data | `train`, 1,392 recipes |
| Benchmark data | `dev`, 465 recipes |
| Compared | Base model and eight adapter snapshots from one training run |
| Dataset build | `dataset.jsonl` sha256 `e5b9a6fa…f8ad2`, as in the [manifest](../../data/dataset.manifest.json). Do not rebuild it |

**Benchmark split:** `dev`, for every model. `test` is the same size, so it would not show a
plateau any more clearly, and it stays unscored for a later final evaluation.

**Headline:** recipes fully correct (lenient, tolerant names, as in exp02) for the base model and
each snapshot. If a snapshot is picked as best from these results, its `dev` score is likely
optimistic.

## Training

One configuration, not tuned.

| Setting | Value |
|---|---|
| Quantization | 4-bit NF4, double quantization, bfloat16 compute |
| Adapter | r = 16, alpha = 16 (scaling factor 1), dropout 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Optimizer | AdamW, learning rate 2e-4: linear warmup over 20 steps, then constant |
| Batch | 1 per step x 8 accumulation = effective 8 |
| Length | 3 epochs, 174 optimizer steps each, 522 in total |
| Seed | 42 |
| Memory | Gradient checkpointing on |
| Loss | On the assistant reply only |

### Training examples

- The same system prompt and user message as inference, rendered with the model's chat template.
- The reply is `expected` as JSON: keys in the order `name`, `amount`, `unit`, `original_text`,
  non-ASCII characters kept (`ensure_ascii=False`), followed by the end-of-turn token.
- Inference starts the reply with `[`. Check that the tokens up to and after that point match
  between a training example and an inference request.
- **No truncation.** A cut-off example would teach the model to drop ingredients. Inputs run to
  8,192 tokens, plus the prompt and reply, so run the longest examples first to confirm they fit
  in GPU memory.

### Snapshots

| Step | 0 | 22 | 44 | 87 | 174 | 261 | 348 | 435 | 522 |
|---|---|---|---|---|---|---|---|---|---|
| Epochs | base | 1/8 | 1/4 | 1/2 | 1 | 1.5 | 2 | 2.5 | 3 |

Spacing is closer early, where change is expected to be fastest. Training runs once, without
restarting between snapshots.

The learning rate stays constant after warmup, so that a flattening curve is not caused by a
shrinking step size. The final model may be a little noisier or weaker than with decay. If
accuracy is still rising at step 522, report that as the result.

An **epoch** is one pass over all 1,392 training recipes. With 8 recipes per optimizer step,
that is 174 steps, and 3 epochs show the model each recipe three times.

Loss on `dev` is logged at each snapshot as a training health check.

## Evaluation

### Serving

- One vLLM server for the base model and all snapshots: `--enable-lora`, one `--lora-modules`
  entry per snapshot, and `--max-lora-rank` at least r. Requests select by model name.
- **bfloat16, no quantization,** for the base and every snapshot, so the adapter is what differs.
  The adapters are trained against a 4-bit base, so this is a deliberate mismatch.
- `max-model-len` 16384, `gpu-memory-utilization` 0.90, vLLM 0.34.0 with the image tag pinned.
- Concurrency 8 for every model. Latency is not measured. Batching can change some outputs even
  at temperature 0, so before the full run, send the same sample of recipes at concurrency 1 and
  8 to one server and compare the replies.

### Sampling

As exp02: temperature 0, `max_tokens` 4096, seed 42, stop at three backticks, reply prefill `[`,
constrained decoding off.

Other settings are left to the model's `generation_config.json`, which for this model sets a
repetition penalty of 1.05. It applies equally to the base model and every snapshot. Its effect on
each is not tested, and could differ. Confirm in the server log that the adapters get the same
defaults as the base.

### Reporting

- Recipes and lines correct for each snapshot, with 95% intervals, strict and lenient.
- Exact-name scores beside the tolerant ones.
- Reply outcomes: cut off, invalid JSON, wrong format.
- For base against each snapshot: a paired bootstrap interval on the difference, and counts of recipes
  that changed from wrong to right and right to wrong.
- A plot of accuracy against training step.

## Hardware

Training and benchmarking may use different GPUs, and neither needs to match exp02's. All nine
models are benchmarked on one machine. Record GPU, driver and library versions for both.

An RTX 4090 (24 GB) is the starting assumption for both. As a rough guide for benchmarking, exp02
took 50 minutes for 465 recipes one at a time; higher concurrency should shorten that. Training
time is unknown until the smoke test.

## What to keep

Copy off the training machine before destroying it:

- Each snapshot's `adapter_model.safetensors` and `adapter_config.json`
- Tokenizer files and chat template
- Training config, code commit, training log and `dev` loss
- Model revision, dataset and split hashes, `pip freeze`
- Optimizer and scheduler state, only if resuming might be needed

Adapter weights stay out of git. Benchmark results go in this folder.

## Work needed

1. **Training script:** build examples, train, save snapshots at the listed steps (a callback,
   since the steps are unevenly spaced), write a manifest. Separate requirements file with pinned
   versions.
2. **Serving:** `gpu_server.py` and `run_experiment.py` assume one server start per model. Add
   adapter upload and LoRA serving. Until then, the config would serve the base model under every
   name.
3. **Run folder:** `run_experiment.py` refuses to start because this folder holds this README.
   Let it accept a folder with only a README.
4. **Report:** add the progress curve and paired comparison; check the tables with nine models.

There is no hosted baseline, so run with `--skip-baseline`.

## Order of work

1. Smoke test: a few steps including the longest examples, save, download, reload, serve.
2. Train once on `train`.
3. Compare concurrency 1 and 8 on a sample.
4. Benchmark all nine models on `dev`.

## Out of scope

- Varying the size of the training or test set
- Hyperparameter sweeps and repeat seeds
- Latency and cost comparison
- Hosted reference model
- Scoring `test`
- Tuning sampling settings
- Constrained decoding and prompt changes

## Limits on conclusions

- One training run with one seed. Small differences between snapshots may be noise.
- Labels are unverified parser output (see [DATASET.md](../../data/DATASET.md)). A gain means closer
  agreement with the parser, including its conventions.
- `original_text` in the labels often differs from the page's own line. It is not scored, but the
  adapter is trained to produce it, which may affect how lines are paired.
- `dev` was used to write the prompt and to choose the name rule in exp02.
- `dev` shares no sites with `train`, but all pages passed the same filters. Results do not
  extend to the open web.
