"""Group rows that must stay in the same split.

Shared by make_splits.py (to build the split) and make_manifest.py (to check it).
Two rows are in one group if they come from the same site, or if they are the same
recipe (same ingredient names) copied across sites. Groups are the connected
components of those two links (union-find).
"""

import hashlib
import re
from urllib.parse import urlparse

# A recipe with a handful of ingredients ("salt", "water") would match unrelated
# sites and chain them into one huge group, so short recipes only link by site.
MIN_INGREDIENTS_FOR_CONTENT_KEY = 4


def domain(row):
    return urlparse(row["page_url"]).netloc.lower().removeprefix("www.")


def content_key(row):
    names = sorted(re.sub(r"\W+", " ", item["name"].lower()).strip() for item in row["expected"])
    return hashlib.sha1("|".join(names).encode()).hexdigest()


def group_ids(rows):
    """Return one group id per row, in row order."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    for row in rows:
        site = find("site:" + domain(row))
        if len(row["expected"]) >= MIN_INGREDIENTS_FOR_CONTENT_KEY:
            parent[site] = find("recipe:" + content_key(row))
    return [find("site:" + domain(row)) for row in rows]
