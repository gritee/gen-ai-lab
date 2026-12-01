# Exercise notes

This project is practice for applied AI and forward deployed engineering work: compare models on
a structured-output task and recommend one. These notes cover what was learned and where the
exercise departs from a real project. For results, see
[RECOMMENDATION.md](01-small-model-benchmark/RECOMMENDATION.md).

## Preparation and analysis were most of the work

Calling a model was the easy part. Most of the effort went into building and checking the
dataset, deciding how to split it, and working out what to measure. That groundwork determines
the totals that a real decision would rest on, so doing it well or badly carries through to the
customer.

## Finding a dataset

The goal was pairs of messy recipe-page content and structured ingredients derived from it.

- Datasets browsed on Hugging Face and Kaggle did not fit: for example, the unstructured side was
  synthetic, or the data did not use the real schema.org Recipe format.
- Web Data Commons came closest, as a source of pages with recipe markup. Its pages had changed
  since the data was collected, so its stored recipe data could disagree with the live page.
  Some pages also held several recipes.
- The pipeline therefore fetches each page first and derives everything from that saved copy.
- schema.org's Recipe format is suited to publishing a recipe more than to detailed, normalized
  ingredients. Reference answers come from running `ingredient-parser-nlp` on each page's
  ingredient lines. This avoids manual labeling, at the price of unverified labels.
- Raw HTML was too large for the intended context size, so models receive cleaned visible text.

## Keeping extraction separate from the application

The longer-term aim is a recipe project with relational ingredient data. It was tempting to ask
the model for that schema directly. Instead, the benchmark asks only for what is on the page:
name, amount, unit and source line. Mapping to application records belongs in later processing,
so that application logic does not become part of what the models are scored on.

The two cannot be fully separated. Realistic page text limits which models and context sizes can
be tested, so benchmark design sits somewhere between an applied test and one shaped around the
models.

## Trading rigor for progress

Rigor was kept where it was cheap or essential, such as one GPU for both small models and splits
grouped by site. Elsewhere it was traded to finish the whole exercise. This is a difficult line,
because the details being skipped are often the skills worth practicing.

| Shortcut | What a real project would need |
|---|---|
| Labels from a parser, unchecked | Reviewed labels and a customer's definition of an ingredient |
| No accuracy requirement set; tolerant name rule chosen after seeing results | Work with the customer to set a required accuracy and agree on the name rule, both before the final evaluation |
| One request at a time | Cost and latency at expected load |
| No manual failure review | Reading, categorizing and counting wrong outputs |
| Hosted model run once with some different settings | Its settings and variation examined |

## Iterating on the development split

The first `dev` run led to changes to the dataset build, labels, page cleanup, prompt, splits and
scoring before the second run. These improved the experimental method as a learning exercise.
Because many things changed together, a score difference between the two runs cannot be credited
to any one of them.

Reporting also became simpler to explain. Early reporting counted many things across individual
ingredient lines. The focus moved to a per-recipe question, "how many recipes came out fully
correct?", with lenient reply cleanup applied to each recipe. Line scores remain as supporting
detail.

For a real customer with untidy data, this suggests working in stages: for example, first check
that replies can be parsed at all, then measure correctness, then run the final test.

## Why it stops at `dev`

The goal was hands-on experience of the whole path: data, runs, evaluation, analysis and a
recommendation. The `dev` results, including a hosted reference model, were enough to complete
it. Running `test` would have added GPU and API cost, so it was deliberately skipped. The
recommendation is therefore provisional, and `test` remains unscored.

## Found while writing up

vLLM applied each model's own sampling defaults from `generation_config.json`. Requests
overrode temperature, but not the repetition penalty, which stayed on at a different strength for
each small model. The run config did not show this; the server log did. When recording a run,
check the effective settings in the logs as well as the requested ones. Details are in the
[appendix](01-small-model-benchmark/APPENDIX.md#vllm-defaults-that-were-also-in-effect).
