"""Token estimate used everywhere the project has no tokenizer.

chars/4 undercounts badly for code and for non-English text, which made the
compaction trigger fire too late. A model's tokenizer spends roughly a third
of a token per ASCII character in code and prose, and a token or more per
non-ASCII character (CJK, emoji, accented text), so:

    tokens = 0.33 * ascii_chars + 1.5 * non_ascii_chars
"""

from __future__ import annotations

import math

ASCII_TOKENS_PER_CHAR = 0.33
NON_ASCII_TOKENS_PER_CHAR = 1.5


def estimate_tokens(text: str | None) -> int:
    """Estimated token count of ``text`` (0 for empty)."""
    if not text:
        return 0
    if text.isascii():
        return math.ceil(len(text) * ASCII_TOKENS_PER_CHAR)
    ascii_chars = len(text.encode("ascii", "ignore"))
    non_ascii = len(text) - ascii_chars
    return math.ceil(ascii_chars * ASCII_TOKENS_PER_CHAR + non_ascii * NON_ASCII_TOKENS_PER_CHAR)
