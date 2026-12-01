# Appendix to the recommendation

Supporting detail for [RECOMMENDATION.md](RECOMMENDATION.md). All results are from the `dev`
split of experiment `exp02`.

## Where these figures come from

- Headline accuracy, reply outcomes, latency and cost per 1,000 recipes:
  [report.html](runs/exp02/report.html).
- Exact-name scores, input breakdowns and the monthly forecast:
  `python src/appendix_breakdowns.py runs/exp02`. It rescores the saved replies, checks them
  against the saved per-recipe scores and checks the rows against the hash the hosted run
  recorded.
- Dataset: [DATASET.md](data/DATASET.md), [dataset manifest](data/dataset.manifest.json) and
  [split manifest](data/splits.manifest.json).
- Settings: [run config](runs/exp02/config.snapshot.yaml),
  [prompt](runs/exp02/prompt.snapshot.txt),
  [hosted run settings](runs/exp02/gpt-6.2-sol/run_info.json) and the vLLM logs
  ([0.5B](runs/exp02/qwen2.5-0.5b-instruct/vllm.log),
  [7B](runs/exp02/qwen2.5-7b-instruct/vllm.log)).

The report notes that only row IDs were checked when the hosted run was added, because the GPU
run recorded no dataset hash. Since then, the current `dev` rows have been confirmed to match the
hosted run's hash, and rescoring all three models on them reproduces their saved scores. This
does not prove which inputs the GPU run was sent.

## Dataset

| Item | Detail |
|---|---|
| Page list | Web Data Commons schema.org Recipe table, release 2023-12, part 0 |
| Pages | Fetched 2026-11-13 to 2026-11-15 as rendered HTML; 6,172 saved |
| Model input | Visible page text, one block per line, with recipe markup removed. Raw pages ran to about 100,000 tokens |
| Reference answers | `ingredient-parser-nlp` 2.10.0 applied to each page's JSON-LD ingredient lines; unchecked |
| Final size | 2,321 recipes, 23,477 ingredient lines |
| Splits | `train` 1,392, `dev` 465, `test` 464; seed 42; each site, and copies of a recipe, kept in one split |
| `dev` | 4,667 lines from 309 sites; median 10 ingredients (max 30) and 7,332 input characters (max 30,073) |

Filtering, in order:

| Dropped | Pages or recipes |
|---|---|
| No schema.org Recipe JSON-LD | 678 |
| Not English, no ingredients, or ingredient lines not found in the visible page | 2,954 |
| A line that cannot become one name, amount and unit (section headings, compound or word amounts); whole recipe dropped | 176 |
| Ingredient lines lost during text cleanup | 24 |
| More than one recipe on the page | 8 |
| Input over 8,192 tokens (Qwen2.5 tokenizer) | 11 |

Label conventions that affect scores: ranges use the lower number; lines with several amounts
take the first in text order (about 8% of lines, and the noisiest labels); preparation words are
not extracted. The check that a line appears on the page is loose. See
[DATASET.md](data/DATASET.md).

The dataset is rebuilt in place and not versioned, and a rebuild can reshuffle the splits. The
pages are third-party content and the dataset is for private experimentation.

## Model serving and request settings

| Setting | Qwen2.5-0.5B and 7B (`-Instruct`) | `gpt-6.2-sol` |
|---|---|---|
| Serving | vLLM 0.34.0, stock `vllm/vllm-openai` image (tag not pinned) | Provider API |
| Hardware | One Vast.ai RTX 4090, same machine, one model after the other | Not known |
| vLLM arguments set | `dtype=bfloat16`, `max-model-len=16384`, `gpu-memory-utilization=0.90` | n/a |
| Quantization | None | Not known |
| Temperature | 0 | Rejected by the API, so not sent |
| Seed in config | 42 | 42 |
| Output limit | `max_tokens` 4,096 | `max_completion_tokens` 25,000 |
| Stop sequence | Three backticks | Removed |
| Reply prefill | `[` | Off |
| Constrained decoding | Off | Not requested |
| Reasoning effort | n/a | Low |
| Concurrency | 1 | 1 |

### vLLM defaults that were also in effect

These are not in the run config; they appear in the server logs.

| Default | Value | Why it matters |
|---|---|---|
| Repetition penalty, from each model's `generation_config.json` | 1.1 (0.5B), 1.05 (7B) | Requests did not override it. It differs between the small models, and extraction repeats text (JSON keys, copied lines). It may change accuracy or reply length; neither was tested. `--generation-config vllm` turns these model defaults off |
| Other `generation_config.json` defaults | temperature 0.7, `top_k` 20, `top_p` 0.8 | Requests set temperature 0, which selects the most likely token |
| Prefix caching | On | Every request shares the system prompt. The hit rate in the logs was about 30%, so measured speed and cost benefit from it |
| Chunked prefill | On | An engine scheduling default |
| KV cache space | 18.98 GiB (0.5B), 5.09 GiB (7B) | The 7B log estimates room for 5.81 requests of 16,384 tokens at once. This limits concurrency, which was not tested |

## How ingredient names are scored

Whether "almonds" and "slivered almonds" are the same ingredient depends on the intended use. This
exercise did not define one.

- **Reference answers** follow the parsing library, which treats "slivered" as preparation. The
  prompt was tuned toward the parser's conventions and asks models to drop preparation words.
- **Tolerant matching** (headline figures) accepts two names if all the words of one are in the
  other. It accepts "slivered almonds" for "almonds", but also "oil" for "olive oil". It was kept
  as the headline rule after seeing `dev` results.
- **Exact matching** ignores only capitals and extra spaces, so it rejects both pairs. It also
  counts harmless wording differences and label inconsistencies as errors.

| Recipes correct | 0.5B | 7B | Hosted |
|---|---|---|---|
| Tolerant names | 0.2% | 19.4% | 63.9% |
| Exact names | 0.2% | 8.2% | 26.9% |

The gap shows how much the results depend on the rule. It does not show how many of the extra
accepted names are harmless, because they were not reviewed by hand. A real use would need to
define which differences matter, such as through reviewed examples of acceptable and unacceptable
names.

## Further results

"Lenient" cleans up reply formatting before scoring; "strict" scores only replies that are valid
and match the schema as received. "Tolerant" and "exact" refer to
[how ingredient names are scored](#how-ingredient-names-are-scored). The headline figures are
lenient and tolerant.

| | 0.5B | 7B | Hosted |
|---|---|---|---|
| Name / amount / unit correct | 10.2 / 6.7 / 6.0% | 92.3 / 83.2 / 78.0% | 97.7 / 96.4 / 94.9% |
| Recipe / line correct, strict, tolerant names | 0.2 / 2.5% | 18.5 / 67.9% | 63.9 / 93.3% |
| Recipe / line correct, lenient, exact names | 0.2 / 2.7% | 8.2 / 60.2% | 26.9 / 82.5% |

| Replies out of 465, after cleanup | 0.5B | 7B | Hosted |
|---|---|---|---|
| Readable and in the required format | 285 | 450 | 463 |
| Cut off at the length limit | 95 | 3 | 0 |
| Not valid JSON | 70 | 4 | 2 |
| Wrong format (schema) | 15 | 8 | 0 |

The breakdowns below are exploratory, lenient with tolerant names, and have no confidence
intervals. They show patterns, not causes.

| Recipes correct, by ingredient lines | 0.5B | 7B | Hosted |
|---|---|---|---|
| 1–7 (160 recipes) | 0.6% | 33.1% | 75.0% |
| 8–11 (142 recipes) | 0.0% | 17.6% | 62.0% |
| 12 or more (163 recipes) | 0.0% | 7.4% | 54.6% |

| Lines correct, by reference answer | 0.5B | 7B | Hosted |
|---|---|---|---|
| Amount and unit (3,578 lines) | 4.5% | 80.4% | 94.7% |
| Amount, no unit (663) | 0.2% | 35.1% | 89.4% |
| No amount (426) | 1.4% | 63.8% | 87.3% |

- Of the 430 amount-without-unit lines the 7B got wrong, 347 had a unit in the reply; 112 of
  those units were "small", "medium" or "large".
- Page length showed no consistent pattern for the 7B. In three equal groups by prompt tokens,
  17.4%, 21.9% and 18.7% of recipes were correct, shortest to longest.

## Cost and latency

- **Small models:** the rented GPU's $0.47 per hour times the time spent sending requests.
  Startup, model loading and idle time are excluded.
- **Hosted:** reported tokens at $2.00 per million input and $10.00 per million output, as
  configured for the run.
- **Latency:** measured at the client, so it includes the network. Hosting and network paths
  differ, and concurrent load was not tested.

### Monthly cost forecast

The two volumes are examples. The 30-day forecast is calculated from measured run times and costs.

| Recipes per month | Hosted, pay per token | 7B, one GPU always on |
|---|---|---|
| 10,000 | about $84 | about $338 |
| 100,000 | about $841 | about $338 |

The two cost the same at about 40,000 recipes a month. At its measured average speed, the GPU
could handle at most about 400,000 a month, one at a time with no gaps or peaks. The forecast
omits peaks, queueing, backup capacity, price changes, storage, operations and correction work.
Cost alone does not choose between them: their measured accuracy differs widely.
