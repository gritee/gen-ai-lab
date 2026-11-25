"""Send dataset rows to an OpenAI-compatible endpoint and write one line per request.

PLACEHOLDER: run_experiment.py depends on this interface only.
"""

IMPLEMENTED = False  # run_experiment.py refuses to rent a GPU while this is False; set True when done


def run(rows, base_url, model, cfg, outputs_path):
    """Send every row to `base_url`/v1 and write `outputs_path` (outputs.jsonl).

    rows: list of dataset dicts (id, input, expected).
    model: the model name the server expects in requests (the Hugging Face ID).
    cfg: the full experiment config (prompt, sampling, schema, runner settings).
    Per-request errors are recorded in the output file, not raised.
    """
    raise NotImplementedError
