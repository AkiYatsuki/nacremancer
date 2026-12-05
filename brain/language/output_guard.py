"""Guard against degenerate model output entering the TTS/history pipeline.

Small/quantized models occasionally collapse into symbol soup (mathematical
symbols, box drawing, Greek letters, repeated punctuation). This module decides
whether a generated sentence carries enough natural-language content to be
kept.

Important: Python's ``\\w`` matches many Unicode letters/digits (Greek, math
alphanumeric symbols, ...), so it cannot be used to tell "real words" from
degenerate symbol soup. Instead we whitelist the scripts we actually expect a
voice conversation to use (Latin, CJK, kana, Hangul) and require that natural
characters make up a reasonable share of the fragment.
"""

import re
import string

# Script ranges treated as natural conversational language. Deliberately does
# NOT include Greek (U+0370-U+03FF) or Mathematical Alphanumeric Symbols
# (U+1D400-U+1D7FF), which are common in degeneration artifacts.
_NATURAL_RANGES = (
    (0x0030, 0x0039),  # digits
    (0x0041, 0x005A),  # A-Z
    (0x0061, 0x007A),  # a-z
    (0x00C0, 0x024F),  # Latin-1 Supplement / Latin Extended A+B letters
    (0x3040, 0x30FF),  # Hiragana + Katakana
    (0x3400, 0x4DBF),  # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xAC00, 0xD7AF),  # Hangul Syllables
)

# Minimum share of non-space characters that must be natural-language
# characters. Symbol-dominated fragments fall below this; normal short phrases
# ("ok", "yeah", "huh?") stay well above it.
MEANINGFUL_RATIO = 0.5

# A word is a run of >= 2 natural letters/digits. Single interspersed letters
# (as seen inside degeneration artifacts) do not count as a word.
_WORD_RE = re.compile(
    r"[0-9A-Za-z\u00C0-\u024F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]{2,}"
)

# A degenerate suffix is cut only when it contains a run of at least this many
# junk characters. This keeps normal punctuation / emoji endings intact.
JUNK_MIN_RUN = 6

# ASCII punctuation plus common typographic / CJK punctuation is treated as
# neutral (neither natural nor junk).
_ALLOWED_PUNCT = set(string.punctuation) | set(
    "„…—–―‥‘’‚‛“”„‟«»‹›，。！？、；：（）【】《》「」〈〉"
)

# Emoji blocks are neutral so a legitimate emoji ending is not mistaken for a
# degenerate suffix.
_EMOJI_RANGES = (
    (0x1F000, 0x1FAFF),
    (0x2600, 0x27BF),
    (0x2B00, 0x2BFF),
    (0xFE00, 0xFE0F),
)


def _is_natural(ch: str) -> bool:
    cp = ord(ch)
    for lo, hi in _NATURAL_RANGES:
        if lo <= cp <= hi:
            return True
    return False


def is_meaningful_output(text: str) -> bool:
    """Return True if ``text`` carries enough natural-language content."""
    stripped = text.strip()
    if not stripped:
        return False
    natural = sum(1 for ch in stripped if _is_natural(ch))
    if natural == 0:
        return False
    non_space = sum(1 for ch in stripped if not ch.isspace())
    return natural / non_space >= MEANINGFUL_RATIO


def classify(sentence: str, said: str) -> str:
    """Route one generated sentence.

    Args:
        sentence: Raw sentence as produced by the model.
        said: Sentence after stripping ``*action*`` markup, as used for TTS.

    Returns:
        ``"speak"``  - keep in history, analyze emotion, send to TTS.
        ``"silent"`` - keep in history, do not speak (action-only filler).
        ``"reject"`` - degenerate fragment; keep out of history and TTS.
    """
    stripped = said.strip()
    if not stripped:
        return "silent"
    if not is_meaningful_output(stripped):
        return "reject"
    return "speak"


def _is_emoji(ch: str) -> bool:
    cp = ord(ch)
    for lo, hi in _EMOJI_RANGES:
        if lo <= cp <= hi:
            return True
    return False


def _is_junk(ch: str) -> bool:
    return (
        not ch.isspace()
        and not _is_natural(ch)
        and ch not in _ALLOWED_PUNCT
        and not _is_emoji(ch)
    )


def _max_junk_run(text: str) -> int:
    longest = current = 0
    for ch in text:
        if _is_junk(ch):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def sanitize(text: str) -> str:
    """Strip a degenerate symbol suffix while keeping the valid prefix.

    The line-248 incident is a single sentence: a long, coherent English
    paragraph followed by a large Unicode symbol sequence. Such a fragment
    passes :func:`is_meaningful_output` (English dominates the ratio), so the
    symbol tail would otherwise reach TTS and history. This cuts everything
    after the last real word when the remaining tail contains a run of junk
    characters, and leaves normal endings (punctuation, emoji) untouched.

    Returns the cleaned text, or the input unchanged when no degenerate suffix
    is detected. Fully degenerate input is handled by :func:`classify`.
    """
    matches = list(_WORD_RE.finditer(text))
    if not matches:
        return text
    last_end = matches[-1].end()
    tail = text[last_end:]
    if _max_junk_run(tail) >= JUNK_MIN_RUN:
        return text[:last_end].rstrip()
    return text
