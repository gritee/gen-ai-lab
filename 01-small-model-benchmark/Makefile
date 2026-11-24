# Dataset stages, in order. `make` reruns everything after the build.
# Fetching and building are slow and need the scraper, so they are run by hand:
#   python pipeline/fetch_pages.py --scraper-dir <dir>      -> data/raw/
#   python pipeline/build_dataset.py                        -> data/dataset.jsonl
# See data/DATASET.md for the stage table.

PYTHON ?= python

.PHONY: all filter manifest splits splits-manifest

all: filter manifest splits splits-manifest

# stage 1: drop rows over the token limit (appends them to data/excluded.jsonl).
# Not idempotent: rerunning on an already filtered file drops nothing more.
filter:
	$(PYTHON) pipeline/filter_long.py

# stage 1: describe the full dataset
manifest:
	$(PYTHON) pipeline/make_manifest.py

# stage 2: assign rows to train/dev/test
splits:
	$(PYTHON) pipeline/make_splits.py

# stage 2: verify the split and compare the parts
splits-manifest:
	$(PYTHON) pipeline/make_manifest.py --splits
