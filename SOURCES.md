# Data sources and licences

The code is MIT licensed (`LICENSE`). Each data file keeps the licence of the data it was made from.

## Shipped with the package (`src/welsh_langid/data`)

| File | Made from | Licence |
|---|---|---|
| `welsh-amliadur.tsv` | Word forms and frequency per million from the rank-order sheet of `corcencc_words.xlsx`, *Yr Amliadur: Frequency Lists for Contemporary Welsh*, CorCenCC (Knight et al. 2020), Cardiff University. https://doi.org/10.17035/d.2020.0120164107 | CC BY-SA 4.0 |
| `welsh-bangor.txt.gz` | Word forms from `lecsicon_cc0.txt`, *Lecsicon Cymraeg Bangor / Bangor Welsh Lexicon* 25.03, Prys, Jones, Prys and Watkins, Bangor University. https://doi.org/10.5281/zenodo.15111703 | CC0 1.0 |
| `english-wordfreq.tsv` | English word forms with Zipf frequency 2.5 or more, *wordfreq* 3.1.1 (Speer), `large` list. https://github.com/rspeer/wordfreq | CC BY-SA 4.0 |
| `lm-welsh.json.gz` | Word-pair language model trained on the texts of *CorCenCC: Corpws Cenedlaethol Cymraeg Cyfoes* v1.0.0 (Knight et al. 2020), Cardiff University, https://doi.org/10.17035/d.2020.0119878310, and the Welsh sentences of Tatoeba, https://tatoeba.org | CC BY-NC-SA 4.0 (from CorCenCC) |
| `lm-english.json.gz` | Word-pair language model trained on the English sentences of Tatoeba, https://tatoeba.org | CC BY 2.0 FR |
| `lid.176.ftz` | fastText language identification model (Joulin et al. 2016), unchanged. https://fasttext.cc/docs/en/language-identification.html | CC BY-SA 3.0 |

- Word lists are lower-cased, with entries containing digits or symbols removed. `scripts/build_data.py` rebuilds every file above from the original downloads.
- The language models keep word pairs seen 5 or more times between the 20,000 most frequent words, plus letter trigrams for unseen words.

## Experimental (`experiments/classifier`)

| File | Made from | Licence |
|---|---|---|
| `cy_en_other.ftz` | fastText classifier trained on CorCenCC v1.0.0 texts (tags removed), Tatoeba sentences in Welsh, English and 28 other languages (https://tatoeba.org), and generated keyboard mashing | CC BY-NC-SA 4.0 (from CorCenCC); Tatoeba data CC BY 2.0 FR |

## Test data (`tests/data`)

| File | Made from | Licence |
|---|---|---|
| `ud-welsh-ccg.txt` | The 2,717 sentences of UD Welsh-CCG v2.16, Heinecke and Tyers (2019), *Development of a Universal Dependencies treebank for Welsh*. https://github.com/UniversalDependencies/UD_Welsh-CCG | CC BY-SA 4.0 |
| `ud-welsh-ccg-en.txt` | The 2,469 English translations in the same treebank | CC BY-SA 4.0 |
| `language_cases.csv` | Written for these tests | MIT |

## What this means for users

- **Non-commercial use only, as shipped.** `lm-welsh.json.gz` comes from CorCenCC, which is licensed CC BY-NC-SA 4.0. Commercial users need to replace it, for example by rebuilding it from openly licensed Welsh text with `scripts/build_data.py`.
- **Share-alike.** Changed versions of the CC BY-SA and CC BY-NC-SA files must be shared under the same licence.
- **Credit.** Anything built with this package should credit CorCenCC, Yr Amliadur, the Bangor Welsh Lexicon, wordfreq, Tatoeba and fastText, as listed above.
