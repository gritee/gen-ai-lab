"""The one definition of "the same text" used by both the dataset build and the scorer.

Standard library only, so pipeline/ and src/ can both import it.
"""

import re
import unicodedata


def letters_and_digits(text):
    """Only the letters and digits of `text`, for layout-proof comparison.

    Text is normalized (NFKC) and lowercased first, so "¼" becomes "1⁄4" and then "14", the same
    as "1/4". Spaces, punctuation, bullets and checkbox symbols are removed, so
    "1/2 cup onion, diced" equals "½ cup onion (diced)".

    The key is loose: "1 1/4 cup" and "114 cup" collide. That is acceptable for asking "is this
    the same line", which is its only use: the build asks whether a label line is on the page, and
    the scorer asks which predicted ingredient belongs to which expected line.
    """
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())
