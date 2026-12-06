
# garble
Make bags of words and do stuff with them for make benefit


To install:	```pip install garble```

## Short unique ids

`garble.short_ids` makes the smallest readable id per row from the row's own words: the most distinctive words (tf-idf) first, whole words only, with an enumerated fallback when words cannot tell rows apart.

```python
>>> from garble import short_ids
>>> short_ids(["red apple pie", "green apple tart", "red cherry pie", "red apple tart"])
['pie', 'green', 'cherry', 'tart']
```

`df_short_ids(df, columns)` does the same for dataframe columns. Constraints are parameters: `max_len`, `break_words`, `word_score`, `fallback` (`"index"`, `"error"` or a callable).
