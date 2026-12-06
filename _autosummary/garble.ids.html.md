# garble.ids

Short, unique, readable ids made from the words of each row’s text (or dataframe columns) (#1).

Give [`short_ids()`](#garble.ids.short_ids) the text of each row and get the smallest id per row that tells it apart from every
other row, built from the row’s own words:

- **small**: greedy, not a proven minimum: every row starts with its single most distinctive word, and only
  the rows whose ids still collide get the next word, until ids are unique or a row has no words left;
- **never breaks a word** (the default): a word goes into the id whole or not at all, so `max_len` skips
  a word that would not fit instead of cutting it (`break_words=True` allows cutting a prefix as a last
  resort);
- **tf-idf-weighted word choice**: the words that make a row most distinctive (highest tf-idf over all the
  rows) go in first, then are shown in the row’s own word order. `word_score` takes any other scorer;
- **fall-back strategies**: when the words cannot make a row unique (identical rows, or `max_len` too
  tight), `fallback="index"` appends an enumerated index to the best candidate, `"error"` raises
  [`NotUniqueError`](#garble.ids.NotUniqueError), or pass your own `(candidate, n) -> id`.

```pycon
>>> rows = ["red apple pie", "green apple tart", "red cherry pie", "red apple tart"]
>>> short_ids(rows)  # one word each is enough, and it is the most telling one
['pie', 'green', 'cherry', 'tart']
>>> short_ids(["red apple pie", "red apple tart", "red apple crumble"])
['pie', 'tart', 'crumble']
>>> short_ids(rows, max_len=4)  # "green" and "cherry" do not fit, are not cut, so two rows need the fallback
['pie-1', 'tart-1', 'pie-2', 'tart-2']
>>> short_ids(["same", "same"], fallback="index")
['same-1', 'same-2']
```

For a dataframe, [`df_short_ids()`](#garble.ids.df_short_ids) joins the chosen columns first (pandas is imported only there).

### Functions

| [`df_short_ids`](#garble.ids.df_short_ids)(df[, columns])                  | [`short_ids()`](#garble.ids.short_ids) of a dataframe's rows: the `columns` (default all) joined as text, one id per row.   |
|-----------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------|
| [`enumerate_fallback`](#garble.ids.enumerate_fallback)(candidate, n)             | `candidate` with its enumeration: `('pie', 2)` -> `'pie-2'`; `('', 2)` -> `'2'`.                                                                  |
| [`short_ids`](#garble.ids.short_ids)(texts, \*[, max_len, sep, ...])    | One short id per text: the fewest of its most distinctive words that make it unique among `texts`.                                                |
| [`tfidf_word_scores`](#garble.ids.tfidf_word_scores)(texts, \*[, word_pattern]) | tf-idf of each word of each text over all the texts (scikit-learn), keyed by the word as written.                                                 |

### Exceptions

| [`NotUniqueError`](#garble.ids.NotUniqueError)   | Some rows cannot be told apart under the given constraints and `fallback="error"`.   |
|-------------------------------------------------------------------|--------------------------------------------------------------------------------------|

### *exception* garble.ids.NotUniqueError

Bases: [`ValueError`](https://docs.python.org/3/builtins/exceptions.html#ValueError)

Some rows cannot be told apart under the given constraints and `fallback="error"`.

### garble.ids.df_short_ids(df, columns=None, \*\*short_ids_kwargs)

[`short_ids()`](#garble.ids.short_ids) of a dataframe’s rows: the `columns` (default all) joined as text, one id per row.

Returns a list in row order; assign it back with `df.assign(id=df_short_ids(df))` (or `df.index = ...`).
Missing values contribute nothing.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### garble.ids.enumerate_fallback(candidate, n)

`candidate` with its enumeration: `('pie', 2)` -> `'pie-2'`; `('', 2)` -> `'2'`.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### garble.ids.short_ids(texts, , max_len=None, sep=' ', break_words=False, word_score=None, word_pattern='\\\\w+', fallback='index')

One short id per text: the fewest of its most distinctive words that make it unique among `texts`.

* **Parameters:**
  * **max_len** ([`int`](https://docs.python.org/3/builtins/functions.html#int) | [`None`](https://docs.python.org/3/builtins/constants.html#None))
  * **sep** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str))
  * **break_words** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool))
  * **word_score** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – [`tfidf_word_scores()`](#garble.ids.tfidf_word_scores).
  * **word_pattern** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str))
  * **fallback** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – `"error"` (raise [`NotUniqueError`](#garble.ids.NotUniqueError)), or a `(candidate, n) -> id` callable.
  * **to** (*The result is in the order* *of* *texts and deterministic. Ids made by the fallback are not held*)
  * **for****)****.** (*max_len* *(**making rows distinct is what they are*)
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### garble.ids.tfidf_word_scores(texts, , word_pattern='\\\\w+')

tf-idf of each word of each text over all the texts (scikit-learn), keyed by the word as written.

```pycon
>>> scores = tfidf_word_scores(["red apple", "red pear"])
>>> scores[0]["apple"] > scores[0]["red"]  # a word shared by every row says least about this one
True
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]
