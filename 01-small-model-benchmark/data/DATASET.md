# Dataset card: recipe ingredient extraction

**Task.** Given a recipe web page's visible text (schema.org markup removed, page
cleaned down to text, see below), return its
ingredients as a list of `{name, amount, unit, original_text}`, in page order.

## Source

- Page list: Web Data Commons schema.org Recipe table, release 2023-12, part 0
  (`data/raw/wdc_2023-12_Recipe_part_0.csv`, 62 MB, not committed). Confirm the
  exact download URL and license terms at webdatacommons.org before sharing.
- Pages: fetched 2026-11-13 to 2026-11-15 with a Playwright scraper
  (`pipeline/fetch_pages.py`), saved untouched as rendered HTML (434 MB, not committed).
- The recipe pages are third-party content. This dataset is for private
  experimentation; do not redistribute `dataset.jsonl`.

## How it was built (`pipeline/build_dataset.py`)

| Step | Result |
|---|---|
| WDC rows fetched | 6,172 pages saved |
| No schema.org Recipe JSON-LD on the page | 678 dropped |
| Not English (`inLanguage`, else `langdetect` on the ingredient lines): 2,224. No ingredients: 407. Ingredient lines not found in the visible page: 321 (2 other combinations) | 2,954 dropped |
| An ingredient line that cannot become one name/amount/unit (headings such as "For the crust:", composite amounts like "1 pound 2 ounces", word quantities like "a few") | 176 dropped, whole recipe |
| Ingredient lines present in the page but lost when cleaning it to text | 24 dropped |
| More than one recipe on the page | 8 dropped |
| **Kept** | **2,332 rows, 23,580 ingredient lines** |

### Length filter (`pipeline/filter_long.py`, run after the build)

Rows whose input exceeds 8,192 tokens (Qwen2.5 tokenizer) are removed so every
row fits an 8k-context model with room for the output: 11 rows, 2,332 → 2,321 (23,477 ingredient lines).
The removed rows are kept in full in `data/excluded.jsonl`. Rows between 4,096
and 8,192 tokens are retained. Then rerun `make_manifest.py` (and the split stage).

Dataset hash and counts: `data/dataset.manifest.json`.

## Splits (`pipeline/make_splits.py`)

`data/splits.json` assigns every row to `train` (60%), `dev` (20%) or `test`
(20%).

- **train:** fine-tuning, and any few-shot examples in prompts.
- **dev:** choosing models, prompts, decoding settings and LoRA hyperparameters.
- **test:** final numbers only. Score each final configuration on it once and
  never tune against it.

How the split is built and checked:

- **Grouped:** rows from the same site, or copies of the same recipe (same
  ingredient names, recipes with 4+ ingredients), are always in the same split.
- **Stratified:** input length and ingredient count are balanced across splits.
- **Reproducible:** seed 42, recorded in `splits.json` with the sha256 of the
  `dataset.jsonl` it was built from.
- **Not stable across rebuilds.** The split depends on the whole dataset, so rebuilding it
  reshuffles most rows even when the row set is almost the same: after the rebuilds that stopped
  adding list dashes and heading marks, 1,155 of the 2,320 rows shared with the first build
  changed split and only 122 of that build's 463 dev rows stayed in dev. The dataset and splits are rebuilt in place and not versioned, so compare
  results only between runs on the same build (check the sha256 in the manifests).
- **Checked:** `make_manifest.py --splits` verifies the above, fails if a
  check fails, and writes `data/splits.manifest.json` with a profile per split.
- Because whole sites stay together, the splits' site mixes differ slightly (the
  largest site is 4.8% of dev, 2.8% of test and train).

## Files and stages

| Stage | Script | Reads | Writes |
|---|---|---|---|
| 0 fetch | `fetch_pages.py` | WDC table | `raw/` |
| 1 build | `build_dataset.py` | `raw/` | `dataset.jsonl` |
| 1 filter | `filter_long.py` | `dataset.jsonl` | `dataset.jsonl`, `excluded.jsonl` |
| 1 describe | `make_manifest.py` | `dataset.jsonl` | `dataset.manifest.json` |
| 2 split | `make_splits.py` | `dataset.jsonl` | `splits.json` |
| 2 describe | `make_manifest.py --splits` | `dataset.jsonl`, `splits.json` | `splits.manifest.json` |

Stages 1 filter to 2 describe run with `make` from the experiment folder. Each
manifest records the hash of what it describes, so a stale one is detectable.
Cleaning rules use only properties of the rows themselves, never model results
or split membership.

`input` is the page cleaned in two steps, both in `build_dataset.py`:

1. Schema.org markup removed: JSON-LD blocks, microdata (`itemscope`, `itemprop`,
   ...) and RDFa attributes, so the answer is not sitting in the page.
2. Reduced to visible text with lxml (`html_to_text`): head, script, style,
   svg, nav, footer, aside, form, buttons, images, comments and all attributes
   dropped; one block per line. A list item or a heading is just its own
   line: no bullet or heading marker is added. A recipe is kept only if every ingredient line
   survives this step.

Raw pages ran to ~100,000 tokens, past the context of small models, which is why
the input is text and not HTML. This is the "scrape, then ask the LLM" setup: a
real pipeline would do the same reduction before calling a model. The cleaner is
a plain tag-based strip, not trafilatura or readability, which are tuned for
article bodies and can drop recipe cards.

## Labels: read this before trusting a score

- **The labels are not ground truth.** They are `ingredient-parser-nlp` 2.10.0's
  reading of the page's own `recipeIngredient` strings. Nobody checked them. A
  model that scores 100% agrees with the parser, not necessarily with the recipe.
- `name`: the parser's ingredient name, lowercased as written (no singularizing,
  no merging of "butter" and "unsalted butter").
- `amount`: a number, or null when the line has no amount ("salt to taste").
  Ranges ("2-3 cups") use the lower bound (573 lines).
- `unit`: the unit as written ("cups", "cloves"), not normalized, or null
  (including count items like "2 large eggs"). 18,374 of 23,746 lines have one.
- **Lines with several amounts** ("1 container (8 oz) ...") use the first amount
  in text order (1,921 lines, 8%). This is the noisiest part of the labels.
- Preparation notes ("diced", "thawed") are not extracted.
- **The labels are the parser's reading of the JSON-LD string, not of the page text.** The
  parser's input is the ingredient string from the page's JSON-LD, with any leading bullet or
  checkbox symbol (`-`, `*`, `•`, `▢`, `☐`, ...) removed first so it is not read as part of the
  amount or unit. The model reads the page. Where the two differ in layout (`¼` vs `1/4`,
  parentheses vs commas), the label can differ from a correct reading of the page.
- **`original_text` is not verbatim.** It is the JSON-LD string, whitespace-cleaned, with any
  leading symbol kept. Only 56.8% of label lines appear on the page as a whole line character
  for character, another 37.6% appear as a whole line only when compared by letters and digits,
  and the rest (about 6%) only inside a longer line. A model copying the page's line exactly can
  therefore not always reproduce it, so `original_text` is not scored. Scoring uses it only to
  pair each predicted ingredient with an expected one, and scores name, amount and unit.
- **"On the page" is a loose check.** For a row to be kept, each label line's letters-and-digits
  key (`src/line_key.py`, the same key the scorer uses for pairing) must occur anywhere in the
  page's text with punctuation, spacing and line breaks removed. It does not need to be a line
  of its own, so a label line can be "present" only inside a longer line or split across
  elements, and a short line such as "1 egg" can match by chance (list items are exempt from the
  minimum length). The key is also loose by construction: "¼" equals "1/4", and "1 1/4" equals
  "114".

Unit synonyms (`tbsp` vs `tablespoons`) are not normalized in the labels;
that is left to scoring.

## Known limits

- **English-only**, and biased toward whatever sites WDC and the scraper reached.
- **Input size.** Raw HTML was a median 411,000 characters (about 100,000 tokens),
  so inputs are cleaned text instead; current sizes are in `data/dataset.manifest.json`
  (`input_chars`). Count tokens with the target model's tokenizer and decide a
  context budget before running; some pages may still exceed it, and those
  should be counted and reported, not silently truncated.
- **Selection bias.** Every kept page had usable JSON-LD, and its ingredient
  lines were found in the page text. Pages without good markup, the case where
  an LLM is most needed in practice, are not represented. The dataset is
  easier than the open web.
- Only the ingredient list is labelled, not the rest of the recipe.
- Pages that publish several recipes, or an ingredient list that differs from the
  page text, are excluded.
- Row counts above are from the latest rebuild. The dataset, splits and manifests are rewritten in
  place, not versioned; each manifest records the sha256 of what it describes.
