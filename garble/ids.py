"""Short, unique, readable ids made from the words of each row's text (or dataframe columns) (#1).

Give :func:`short_ids` the text of each row and get the smallest id per row that tells it apart from every
other row, built from the row's own words:

- **small**: greedy, not a proven minimum: every row starts with its single most distinctive word, and only
  the rows whose ids still collide get the next word, until ids are unique or a row has no words left;
- **never breaks a word** (the default): a word goes into the id whole or not at all, so ``max_len`` skips
  a word that would not fit instead of cutting it (``break_words=True`` allows cutting a prefix as a last
  resort);
- **tf-idf-weighted word choice**: the words that make a row most distinctive (highest tf-idf over all the
  rows) go in first, then are shown in the row's own word order. ``word_score`` takes any other scorer;
- **fall-back strategies**: when the words cannot make a row unique (identical rows, or ``max_len`` too
  tight), ``fallback="index"`` appends an enumerated index to the best candidate, ``"error"`` raises
  :class:`NotUniqueError`, or pass your own ``(candidate, n) -> id``.

>>> rows = ["red apple pie", "green apple tart", "red cherry pie", "red apple tart"]
>>> short_ids(rows)  # one word each is enough, and it is the most telling one
['pie', 'green', 'cherry', 'tart']
>>> short_ids(["red apple pie", "red apple tart", "red apple crumble"])
['pie', 'tart', 'crumble']
>>> short_ids(rows, max_len=4)  # "green" and "cherry" do not fit, are not cut, so two rows need the fallback
['pie-1', 'tart-1', 'pie-2', 'tart-2']
>>> short_ids(["same", "same"], fallback="index")
['same-1', 'same-2']

For a dataframe, :func:`df_short_ids` joins the chosen columns first (pandas is imported only there).
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Sequence

__all__ = [
    "DFLT_SEP",
    "DFLT_WORD_PATTERN",
    "NotUniqueError",
    "df_short_ids",
    "enumerate_fallback",
    "short_ids",
    "tfidf_word_scores",
]

DFLT_SEP = " "
DFLT_WORD_PATTERN = r"\w+"
#: ``scores(texts) -> one {word: score} dict per text``, higher = more distinctive.
WordScorer = Callable[[Sequence[str]], Sequence[dict]]
#: ``fallback(candidate, n) -> id``: the id for the n-th (1-based) row that shares ``candidate``.
Fallback = Callable[[str, int], str]


class NotUniqueError(ValueError):
    """Some rows cannot be told apart under the given constraints and ``fallback="error"``."""


def enumerate_fallback(candidate: str, n: int) -> str:
    """``candidate`` with its enumeration: ``('pie', 2)`` -> ``'pie-2'``; ``('', 2)`` -> ``'2'``."""
    return f"{candidate}-{n}" if candidate else str(n)


def tfidf_word_scores(
    texts: Sequence[str], *, word_pattern: str = DFLT_WORD_PATTERN
) -> list[dict]:
    """tf-idf of each word of each text over all the texts (scikit-learn), keyed by the word as written.

    >>> scores = tfidf_word_scores(["red apple", "red pear"])
    >>> scores[0]["apple"] > scores[0]["red"]  # a word shared by every row says least about this one
    True
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(token_pattern=word_pattern, lowercase=True)
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:  # no words at all
        return [{} for _ in texts]
    vocabulary = vectorizer.get_feature_names_out()
    result = []
    for i in range(len(texts)):
        row = matrix.getrow(i)
        result.append({vocabulary[j]: float(v) for j, v in zip(row.indices, row.data)})
    return result


def _is_missing(value) -> bool:
    """None, NaN, pandas NA/NaT: the values that are not equal to themselves, or whose comparison has no truth value."""
    try:
        return value is None or bool(value != value)
    except (TypeError, ValueError):
        return True


def _ranked_words(text: str, scores: dict, word_pattern: str) -> list[tuple[int, str]]:
    """The row's distinct words as ``(position, word)``, most distinctive first (ties: earlier first)."""
    seen: dict[str, int] = {}
    for position, match in enumerate(re.finditer(word_pattern, text)):
        seen.setdefault(match.group().lower(), position)
    words = {w.lower(): w for w in (m.group() for m in re.finditer(word_pattern, text))}
    ordered = sorted(seen, key=lambda w: (-scores.get(w, 0.0), seen[w]))
    return [(seen[w], words[w]) for w in ordered]


def _candidate(
    ranked: list[tuple[int, str]],
    k: int,
    *,
    sep: str,
    max_len: int | None,
    break_words: bool,
) -> str:
    """The id from the ``k`` most distinctive words that fit ``max_len``, in the row's own order.

    Whole words only; when none fits and ``break_words`` is on, a prefix of the most distinctive one.
    """
    chosen: list[tuple[int, str]] = []
    length = 0
    for position, word in ranked:
        if len(chosen) == k:
            break
        extra = len(word) + (len(sep) if chosen else 0)
        if max_len is not None and length + extra > max_len:
            continue  # all or nothing: this word is skipped, a shorter one may still fit
        chosen.append((position, word))
        length += extra
    if not chosen and break_words and max_len and ranked:
        chosen.append((ranked[0][0], ranked[0][1][:max_len]))
    return sep.join(w for _, w in sorted(chosen))


def short_ids(
    texts: Sequence[str],
    *,
    max_len: int | None = None,
    sep: str = DFLT_SEP,
    break_words: bool = False,
    word_score: WordScorer | None = None,
    word_pattern: str = DFLT_WORD_PATTERN,
    fallback: str | Fallback = "index",
) -> list[str]:
    """One short id per text: the fewest of its most distinctive words that make it unique among ``texts``.

    Parameters
    ----------
    max_len: longest id allowed, in characters (``None``: no limit).
    sep: what joins the words of an id.
    break_words: allow cutting a word's prefix to fit ``max_len`` when not even one whole word fits.
    word_score: ``texts -> [{word: score}]``, higher meaning more distinctive; default
        :func:`tfidf_word_scores`.
    word_pattern: what a word is (regex), for both the scoring and the ids.
    fallback: what to do for rows the words cannot separate: ``"index"`` (enumerate: ``pie-1``, ``pie-2``),
        ``"error"`` (raise :class:`NotUniqueError`), or a ``(candidate, n) -> id`` callable.

    The result is in the order of ``texts`` and deterministic. Ids made by the fallback are not held to
    ``max_len`` (making rows distinct is what they are for).
    """
    texts = [
        "" if _is_missing(t) else str(t) for t in texts
    ]  # None and NaN are no text
    scorer = word_score or (lambda ts: tfidf_word_scores(ts, word_pattern=word_pattern))
    scores = scorer(texts)
    ranked = [_ranked_words(t, s, word_pattern) for t, s in zip(texts, scores)]
    max_words = [len(r) for r in ranked]

    k = [1] * len(texts)
    ids = [
        _candidate(r, 1, sep=sep, max_len=max_len, break_words=break_words)
        for r in ranked
    ]
    while True:
        groups: dict[str, list[int]] = defaultdict(list)
        for i, candidate in enumerate(ids):
            groups[candidate].append(i)
        grew = False
        for members in groups.values():
            if len(members) < 2:
                continue
            for i in members:
                if k[i] < max_words[i]:
                    k[i] += 1
                    new = _candidate(
                        ranked[i],
                        k[i],
                        sep=sep,
                        max_len=max_len,
                        break_words=break_words,
                    )
                    grew = grew or new != ids[i]
                    ids[i] = new
        if not grew:
            break

    groups = defaultdict(list)
    for i, candidate in enumerate(ids):
        groups[candidate.casefold()].append(
            i
        )  # ids differing only in case clash as filenames and urls
    clashes = {
        c: m for c, m in groups.items() if len(m) > 1 or not c
    }  # an empty id is never acceptable
    if clashes:
        if fallback == "error":
            examples = ", ".join(
                f"{c!r} x{len(m)}" for c, m in list(clashes.items())[:3]
            )
            raise NotUniqueError(
                f"{len(clashes)} id(s) cannot be made unique ({examples}); use a fallback"
            )
        make = enumerate_fallback if fallback == "index" else fallback
        if not callable(make):
            raise ValueError(
                f"fallback must be 'index', 'error' or a callable, got {fallback!r}"
            )
        taken = {c for c in groups if c not in clashes}
        for key, members in clashes.items():
            for i in members:
                n = 1
                while True:
                    new = make(ids[i], n)
                    if new and new.casefold() not in taken:
                        break
                    n += 1
                    if (
                        n > len(texts) + 1
                    ):  # an enumerating fallback needs at most one try per row
                        raise NotUniqueError(
                            f"the fallback cannot make {ids[i]!r} unique"
                        )
                ids[i] = new
                taken.add(new.casefold())
    return ids


def df_short_ids(
    df, columns: Sequence[str] | None = None, **short_ids_kwargs
) -> list[str]:
    """:func:`short_ids` of a dataframe's rows: the ``columns`` (default all) joined as text, one id per row.

    Returns a list in row order; assign it back with ``df.assign(id=df_short_ids(df))`` (or ``df.index = ...``).
    Missing values contribute nothing.
    """
    columns = list(df.columns) if columns is None else list(columns)
    if len(df) == 0:
        return []

    texts = [
        " ".join("" if _is_missing(v) else str(v) for v in row)
        for row in df[columns].itertuples(index=False, name=None)
    ]
    return short_ids(texts, **short_ids_kwargs)
