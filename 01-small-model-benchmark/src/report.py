"""Aggregate results.json across models into summary.md. Reads files only.

PLACEHOLDER: run_experiment.py depends on this interface only.
"""

IMPLEMENTED = False


def report(run_dir, cfg):
    """Read <run_dir>/<model>/results.json for each model in cfg and write <run_dir>/summary.md."""
    raise NotImplementedError
