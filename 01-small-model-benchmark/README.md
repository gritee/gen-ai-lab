# Exercise 01: Small-model benchmark

Compare two small open-weight LLMs on one structured-extraction task: recipe
cleaned recipe-page text in, a list of ingredients out. See [PLAN.md](PLAN.md) for the experiment
design and [data/DATASET.md](data/DATASET.md) for what the dataset is and what
its labels are (and are not).

## Intent: a real scenario, with judgment about where to simplify

The exercise imitates a real decision: a team needs ingredients extracted from recipe pages and
must pick a small model on accuracy, cost and latency. It follows real practice where that is
cheap and keeps the comparison trustworthy, and it simplifies where full rigor would turn a
model comparison into a different project (labeling, product design). Each choice below says
what a real project would do, what this one does, and why. Read the numbers with these in mind.

| Area | A real project would | This exercise | Why |
|---|---|---|---|
| Labels | Have people check them, and define "ingredient" by what the intended use needs (a shopper wants "slivered almonds") | Uses `ingredient-parser-nlp` output as is. It is not ground truth (see [data/DATASET.md](data/DATASET.md)) and treats "slivered" or "chopped" as preparation | Relabeling is a project of its own. The parser's habits are the target |
| Prompt | Tune it to the intended use's definition | Tune it toward the parser's conventions, using train-split labels only, so scores are higher and a later LoRA fine-tune learns the same habits | A cleaner model comparison, and the same target for prompting and fine-tuning |
| Input | Clean pages in the app before the model call | The dataset is already visible text, one block per line with no markers added (no bullets, no heading marks), and nothing more is done to help the model | Finding the ingredient list in that text is part of what is measured |
| Post-processing | Ship fixes for format slips (code fences, `1/4`) as pipeline code | `src/score_responses.py` reports a strict view (no fixes) and a lenient view (mechanical fixes, including bare `1/4` or `¼`), and normalizes casing, unit spelling and amount rounding when comparing, accepts a name when one name's words contain the other's (kept as the only name rule after seeing exp02 dev results), and turns amounts written as text (`"1/4"`, `"¼"`) into numbers. `original_text` only pairs predicted lines with expected ones and is never scored | Not designing a product pipeline. Both views are shown so the rescue is visible |
| Concurrency and cost | Measure at the expected load | Concurrency 1, so latency has no queueing. It is end to end, including the network. Cost is hourly price times run time, excluding server start-up, stated with concurrency | One honest load level now, a sweep later |
| Test data | Touch the test set once | Same: tune on dev, use test once at the end | This rigor is cheap and keeps the final numbers honest |
| Hardware | Compare on the same machine | Same: one rented GPU serves both models | Otherwise the cost and latency comparison is meaningless |
| Reproducibility | Version everything that changes results | Prompts are versioned files (`prompts/base_v1.txt`, ...), and each config names one. Each run folder keeps a copy of its config and prompt | A result can be tied to the exact prompt that produced it. The dataset and splits are not versioned: they are rebuilt in place, so compare runs only on the same build |

When a new choice comes up, the question is whether it helps compare the models or only makes the
project look more like production. The first kind is worth doing. The second is noted here and
left for later.

## Layout

```text
configs/     one file per experiment
data/        dataset, splits, manifests (see data/DATASET.md for the stages)
pipeline/    builds, filters and splits the dataset; `make` runs the stages after the build
prompts/
runs/        results, one folder per experiment
src/         run, evaluate and report code
viewer/      optional results viewer
```

## Running an experiment

```sh
python src/run_experiment.py configs/<experiment>.yaml                  # vLLM models, then the hosted baseline
python src/run_experiment.py configs/<experiment>.yaml --skip-baseline  # vLLM models only
python src/run_baseline.py configs/<experiment>.yaml                    # add the baseline to a finished run
python src/run_baseline.py configs/<experiment>.yaml --limit 3          # paid trial on the first 3 recipes
```

The hosted baseline runs by default. Before the first run, add a `baselines` section to the config
(see the example at the end of [configs/exp02.yaml](configs/exp02.yaml); all options are in
[src/run_baseline.py](src/run_baseline.py)) and set the environment variable it names to your API
key. Never put the key in the config. If the section or the variable is missing, the run stops
before renting a GPU.

Try `--limit` before the first full run. It sends the first N recipes of the config's split, needs
no GPU run, and saves under `trials/` (ignored by git), so it never appears in a report.

See the reference baseline
section of [PLAN.md](PLAN.md) for what is and is not comparable.

## One-time GPU setup (Vast.ai)

`src/gpu_server.py` starts each model by logging in to the rented machine over SSH, so it needs
an SSH key registered with your Vast account:

```sh
ssh-keygen -t ed25519 -f ~/.ssh/vast_ai -N ""
vastai create ssh-key "$(cat ~/.ssh/vast_ai.pub)"
```

`provider.ssh_key_file` in the config points at the private key. The Vast API key is read from
`~/.config/vastai/vast_api_key` (or `$VAST_API_KEY`).

## Dataset row

Each line of `dataset.jsonl` is one JSON object, shown here pretty-printed:

```json
{
  "id": 12,
  "page_url": "https://example.com/recipe",
  "input": "# Recipe title\n- 185 grams all purpose flour\n...",
  "expected": [
    {
      "name": "all purpose flour",
      "amount": 185,
      "unit": "grams",
      "original_text": "185 grams all purpose flour"
    }
  ]
}
```
