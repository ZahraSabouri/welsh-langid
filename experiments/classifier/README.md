# Experimental classifier: Welsh / English / other

A fastText classifier trained on our own data. **Not used by `detect.py`**; kept here to compare and develop.

## How it was made

- 1.2 million pieces of 1 to 25 words, weighted towards short pieces:
  - Welsh: CorCenCC texts (part-of-speech tags removed) and Tatoeba Welsh sentences
  - English: Tatoeba English sentences
  - Other: Tatoeba sentences in 28 Latin-alphabet languages, including Irish, Scottish Gaelic, Breton and Cornish, plus generated keyboard mashing
- fastText supervised: word pairs and letter pieces of 2 to 5 characters, 10 epochs, then quantised to 8 MB. About 2 minutes on a laptop.
- `scripts/train_classifier.py` rebuilds it from the downloads.

## Results

On the first 1, 2, 3 and 5 words, and the whole, of the held-out test sentences in `tests/data` (never used in training). Capitalised words after the first are skipped as names. `scripts/evaluate_classifier.py` prints this table.

| Text length | English wrongly blocked | Welsh wrongly blocked |
|---|---|---|
| 1 word | 12.1% | 3.9% |
| 2 words | 7.9% | 0.6% |
| 3 words | 5.8% | 0.1% |
| 5 words | 3.5% | 0.0% |
| Full sentence | 0.4% | 0.0% |

- Strong on Welsh, on word order ("I am a student" is English) and on other languages and romanised text.
- Weaker than `detect.py` on one- to three-word English, and it has no mixed result.
- Used inside `detect.py` in place of Lingua and lid.176, it gave the same results with about 200 MB less memory.

## Next steps

- More varied English (formal and short) and Welsh-English mixed pieces in training.
- Compare with a fine-tuned neural model, e.g. EuroBERT.

## Licence

Trained partly on CorCenCC, so the model is CC BY-NC-SA 4.0 (non-commercial). Tatoeba data is CC BY 2.0 FR. See `SOURCES.md`.
