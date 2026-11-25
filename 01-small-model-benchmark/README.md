# Exercise 01: Small-model benchmark

Compare two small open-weight LLMs on one structured-extraction task: recipe
cleaned recipe-page text in, a list of ingredients out. See [PLAN.md](PLAN.md) for the experiment
design and [data/DATASET.md](data/DATASET.md) for what the dataset is and what
its labels are (and are not).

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

## One-time GPU setup (Vast.ai)

`src/provision.py` starts each model by logging in to the rented machine over SSH, so it needs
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
