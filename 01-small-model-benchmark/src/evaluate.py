"""Score outputs.jsonl against expected values. Reads files only; never touches a GPU.

PLACEHOLDER: run_experiment.py depends on this interface only.
"""

IMPLEMENTED = False


def evaluate(model_dir, cfg):
    """Read <model_dir>/outputs.jsonl and run_meta.json (price, duration), write
    <model_dir>/results.json, and return the results dict."""
    raise NotImplementedError
