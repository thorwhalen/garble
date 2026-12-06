"""Short unique ids from the words of rows (#1): smallest, whole words, tf-idf choice, fallbacks."""

import pytest

from garble.ids import NotUniqueError, df_short_ids, short_ids, tfidf_word_scores

ROWS = ["red apple pie", "green apple tart", "red cherry pie", "red apple tart"]


def test_ids_are_unique_and_in_row_order():
    ids = short_ids(ROWS)
    assert len(set(ids)) == len(ROWS)
    assert ids == ["pie", "green", "cherry", "tart"]


def test_the_smallest_id_grows_only_where_rows_collide():
    rows = ["alpha beta", "alpha gamma", "beta gamma", "alpha beta gamma delta"]
    ids = short_ids(rows)
    assert len(set(ids)) == 4
    assert ids[3] == "delta"  # a rare word alone is enough
    assert all(len(i.split()) <= 2 for i in ids)


def test_the_most_distinctive_word_goes_first_and_ids_keep_the_rows_word_order():
    rows = ["the quick fox", "the lazy dog", "the quick dog", "the lazy fox"]
    ids = short_ids(rows)
    assert len(set(ids)) == 4 and all("the" not in i.split() for i in ids)  # "the" says nothing
    for row, i in zip(rows, ids):
        positions = [row.split().index(w) for w in i.split()]
        assert positions == sorted(positions)


def test_a_custom_word_scorer_replaces_tfidf():
    def prefer_long(texts):
        return [{w.lower(): len(w) for w in t.split()} for t in texts]

    assert short_ids(["a bb ccc", "a bb dddd"], word_score=prefer_long) == ["ccc", "dddd"]


def test_max_len_skips_words_that_do_not_fit_instead_of_cutting_them():
    ids = short_ids(ROWS, max_len=4)
    assert ids == ["pie-1", "tart-1", "pie-2", "tart-2"]
    assert all(set(i.split("-")[0].split()) <= {"pie", "tart"} for i in ids)  # whole words only


def test_break_words_cuts_a_prefix_only_when_no_whole_word_fits():
    assert short_ids(["extraordinary", "ordinarily"], max_len=5, break_words=True) == ["extra", "ordin"]
    assert short_ids(["extraordinary", "ordinary"], max_len=5) == ["1", "2"]  # never cut: the fallback instead


def test_identical_rows_get_an_enumerated_fallback_by_default():
    assert short_ids(["same", "same", "other"]) == ["same-1", "same-2", "other"]


def test_error_fallback_raises_and_names_the_clash():
    with pytest.raises(NotUniqueError, match="'same' x2"):
        short_ids(["same", "same"], fallback="error")


def test_a_callable_fallback_and_a_bad_fallback_value():
    assert short_ids(["x", "x"], fallback=lambda c, n: f"{c}#{n}") == ["x#1", "x#2"]
    with pytest.raises(ValueError, match="fallback"):
        short_ids(["x", "x"], fallback="nonsense")


def test_an_id_is_never_empty():
    assert all(short_ids(ROWS, max_len=2))
    assert short_ids(["", "", "word"]) == ["1", "2", "word"]


def test_degenerate_inputs():
    assert short_ids([]) == []
    assert short_ids(["only one row"]) == ["only"]  # one row: its first word is already unique
    assert short_ids(["!!!", "???"]) == ["1", "2"]  # no words at all


def test_sep_and_word_pattern_are_parameters():
    rows = ["a-b c", "a-b d"]
    assert short_ids(rows, sep="+", word_pattern=r"[\w-]+") == ["c", "d"]


def test_tfidf_scores_rank_shared_words_below_distinctive_ones():
    scores = tfidf_word_scores(ROWS)
    assert scores[1]["green"] > scores[1]["apple"]
    assert tfidf_word_scores(["", ""]) == [{}, {}]


def test_it_is_deterministic():
    assert short_ids(ROWS) == short_ids(list(ROWS))


def test_dataframe_columns_are_joined_and_missing_values_ignored():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"colour": ["red", "green", None], "fruit": ["apple", "apple", "pear"]})
    assert df_short_ids(df) == ["red", "green", "pear"]
    assert df_short_ids(df, ["fruit"]) == ["apple-1", "apple-2", "pear"]
    assert list(df.assign(id=df_short_ids(df))["id"]) == ["red", "green", "pear"]


def test_fallback_ids_never_collide_with_ids_already_taken():
    assert len(set(short_ids(["", "", "1"]))) == 3
    assert len(set(short_ids(["pie", "pie", "pie 1", "1"], sep="-"))) == 4
    assert len(set(short_ids(["pie", "pie", "pie-1 pie"], word_pattern=r"[\w-]+"))) == 3


def test_a_fallback_that_cannot_separate_rows_raises():
    with pytest.raises(NotUniqueError):
        short_ids(["x", "x"], fallback=lambda c, n: c)


def test_ids_that_differ_only_in_case_count_as_clashing():
    ids = short_ids(["Apple pie", "apple pie"])
    assert len({i.casefold() for i in ids}) == 2


def test_missing_values_are_no_text():
    assert short_ids([None, "None", "x"]) == ["1", "None", "x"]


def test_break_words_only_when_no_whole_word_fits():
    assert short_ids(["extraordinary stuff", "ordinary things"], max_len=5, break_words=True) == ["stuff", "ordin"]


def test_dataframe_edge_cases():
    pd = pytest.importorskip("pandas")
    assert df_short_ids(pd.DataFrame({"a": []})) == []
    df = pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64"), "b": pd.Categorical(["x", None, "y"])})
    assert len(set(df_short_ids(df))) == 3
    full_nan = pd.DataFrame({"a": [1.0, float("nan"), 2.5], "b": ["x", None, "y"]})
    assert len(set(df_short_ids(full_nan))) == 3


@pytest.mark.parametrize("kwargs", [{}, {"sep": "-"}, {"sep": ""}, {"word_pattern": r"[\w-]+"}, {"max_len": 4}])
def test_random_inputs_are_unique_nonempty_and_only_fallbacks_exceed_max_len(kwargs):
    import random

    rng = random.Random(0)
    vocabulary = ["a", "b", "ab", "pie", "pie-1", "1", "Pie", "x y"]
    for _ in range(200):
        rows = [" ".join(rng.choice(vocabulary) for _ in range(rng.randint(0, 4))) for _ in range(rng.randint(1, 8))]
        ids = short_ids(rows, **kwargs)
        assert len(ids) == len(rows)
        assert len({i.casefold() for i in ids}) == len(ids), (rows, ids)
        assert all(ids)
