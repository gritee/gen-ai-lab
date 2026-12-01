# Recipe ingredient extraction: model recommendation

> **Practice exercise.** Results are from the `dev` (development) split only; the `test` split was
> deliberately not run. No accuracy requirement or traffic level is assumed.

## Task

Given the visible text of a recipe web page, including clutter such as ads and comments, return
the recipe's ingredients. One line from a test page, and its reference answer:

`1 cup slivered almonds` → `{"name": "almonds", "amount": 1, "unit": "cup"}`

Models also copy the source line, which is not scored. Dropping "slivered" follows the labeling
tool's convention; some uses would need it kept. See
[how ingredient names are scored](APPENDIX.md#how-ingredient-names-are-scored). Mapping results to
database records is a separate step that was not built or tested.

## Recommendation

**Of the two small models, carry Qwen2.5-7B forward.** It got 19.4% of recipes fully correct,
against 0.2% for Qwen2.5-0.5B. This does not show that it is ready for any particular use.

Both are Qwen2.5 instruct models, run with the same prompt, GPU type and requested settings, to
focus the comparison on size. Their default repetition penalties differed (see [Limits](#limits)).
The results compare the two models as run. They do not isolate how much of the gap comes from size,
or show how accuracy changes at other sizes.

- **The lead holds under both name rules.** With exact names, it is 8.2% against 0.2%, although the
  7B's own score depends heavily on the rule. Tolerant matching ("oil" matches "olive oil") was
  chosen as the headline rule after seeing `dev` results.
- **The smaller model's savings do not offset the gap.** It cost less in GPU time and had a lower
  median latency, but almost none of its recipes were correct.
- **For reference,** hosted `gpt-6.2-sol` got 63.9% on the same recipes (26.9% with exact names). So
  the same labels and scorer allowed much higher agreement than the 7B reached. This is not a score
  ceiling, and nothing yet shows the 7B can close the gap.
- **To apply these results,** first define what counts as correct and how many wrong recipes the
  use can accept. With tolerant matching, the 7B differed from the reference on about 4 in 5
  recipes.

## Results

465 recipes, 4,667 ingredient lines. A recipe is correct only if every line's name, amount and
unit match, with no extra lines. Formatting slips are fixed before scoring.

| | Qwen2.5-0.5B | Qwen2.5-7B | gpt-6.2-sol (hosted reference) |
|---|---|---|---|
| **Recipes correct** [95% interval] | 0.2% [0.0–0.9] | **19.4% [15.9–23.2]** | 63.9% [59.1–68.2] |
| Recipes correct, exact names | 0.2% | 8.2% | 26.9% |
| Ingredient lines correct | 3.6% | 72.5% | 93.3% |
| Latency, median / 95th percentile | 0.47 / 8.86 s | 5.74 / 10.78 s | 4.02 / 6.65 s |
| Cost per 1,000 recipes (different bases) | $0.30 GPU time | $0.84 GPU time | $8.41 tokens |

Latency and cost were measured with one request at a time, not a realistic load.

### Estimating monthly cost

This compares the 7B's cost with the hosted reference. For N thousand recipes a month:

- **Hosted:** about $8.41 × N in token charges.
- **7B on one always-on GPU:** about $338 over 30 days, up to at most about 400,000 recipes at the
  measured average speed, one at a time with no gaps. This replaces the table's $0.84 per 1,000,
  which counts only the time spent sending requests.
- **Break-even:** about 40,000 recipes a month.

This compares cost only, not equal accuracy. It omits peaks, queueing, backup capacity, price
changes, storage, operations and correction work.

## Where the models fail

- **0.5B:** 180 of its 465 replies failed on form, even after cleanup: 95 were cut off, 70 were
  invalid JSON and 15 were in the wrong format.
- **7B:** 450 replies were in the required format, but only 90 recipes were correct. It got 35.1%
  of lines with an amount but no unit ("2 large eggs") correct. On 112 such lines it returned a
  size word as the unit, although the prompt rules this out.
- **7B and hosted:** longer recipes were less often fully correct. From 1–7 lines to 12 or more,
  the 7B fell from 33.1% to 7.4% and the hosted model from 75.0% to 54.6%.

These are automated counts. Wrong outputs were not read, categorized and counted by hand, as the
plan called for, so causes and reference-answer errors are unconfirmed.

## Dataset and model setup

- **Data:** English recipe pages from URLs in the Web Data Commons recipe table, reduced to
  visible text with recipe markup removed. Of 2,321 recipes (split 60/20/20), the 465 `dev`
  recipes were scored.
- **Small models:** instruct versions, served by vLLM 0.34.0 on one rented RTX 4090; bfloat16, no
  quantization, 16,384-token context, temperature 0, 4,096-token output limit. Replies were
  started with `[`. Constrained JSON decoding was off.
- **Hosted:** low reasoning effort, no reply prefill, and no temperature setting (rejected by the
  API). All three models received the same system prompt.

## Limits

- **Reference answers are unverified.** An ingredient-parsing library produced them from each
  page's own ingredient list, so scores measure agreement with that parser.
- **The data is likely easier than the open web.** Pages needed usable recipe markup and every
  ingredient line in their text. Whole recipes were dropped for section headings, amounts such as
  "1 pound 2 ounces" or "a few", and other reasons, including excessive length.
- **The prompt favors the labels.** It was tuned toward the parser's conventions, which likely
  affects scores. `dev` was also used while building the experiment.
- **A default affected the small models.** vLLM applied each model's repetition penalty (1.1 for
  0.5B, 1.05 for 7B), which the run config did not set. Its effect was not tested.
- **Not like for like:** the hosted model's settings, hosting, network path and cost basis differ.

## Follow-up experiments

None of these has been run. Each would change one thing against a control rerun on the same frozen
data and GPU.

1. **Match the repetition penalty** by turning it off for both small models. This removes a known
   difference from the size comparison.
2. **Turn on constrained decoding** to see how many format failures it prevents and what happens
   to accuracy. Valid JSON can still hold wrong values.
3. **Revise the prompt** to target observed errors, such as size words returned as units.
4. **Add Qwen2.5 1.5B and 3B** to see how accuracy, cost and latency change between the tested
   sizes.
5. **Fine-tune the 7B with a LoRA adapter** on `train` labels and compare it with the unchanged 7B.
6. **Raise concurrency** to measure throughput, latency and cost under load.

Setup notes are in the [plan](PLAN.md#follow-up-experiments).

## If this were a real project

1. Review failures and reference answers by hand, and define what counts as a correct ingredient
   for the intended use.
2. Build the post-processing, fix the dataset and serving settings, then work on improving the 7B,
   using experiments like those above.
3. Set the accuracy requirement, measure cost and latency at realistic load, then score the final
   setups on an untouched test set.

---

Details: [appendix](APPENDIX.md), [exercise notes](../README.md),
[full report](runs/exp02/report.html) (download and open in a browser),
[dataset notes](data/DATASET.md). Small models ran on 2026-11-29 and the hosted model on
2026-11-30.
