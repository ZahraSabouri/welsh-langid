# Welsh / English / other classifier

The detector loads `src/welsh_langid/data/cy_en_other.ftz`. The file with the same name **in this folder** is the earlier baseline from v0.1.0. Neither model directly predicts mixed or unsure. The detector uses word votes, abstention rules and two word-order models for those decisions.

## Comparison on UD Welsh-CCG

These are counts of wrong blocks on 2,717 Welsh sentences and 2,469 English translations, using prefixes of each sentence and the whole sentence. A wrong block means the opposite language or other. Each classifier alone abstains if the highest score is below 0.5. Prefixes inherit the sentence label even when a name or a quotation is ambiguous. We inspected errors while refining the rules, so this is a regression benchmark.

| Language | Words | Old classifier | New classifier | v0.1.0 detector | Local detector |
|---|---|---:|---:|---:|---:|
| Welsh | 1 | 107 | 132 | 5 | 4 |
| Welsh | 2 | 16 | 10 | 2 | 2 |
| Welsh | 3 | 4 | 4 | 0 | 0 |
| Welsh | 5 | 1 | 1 | 0 | 0 |
| Welsh | full | 0 | 0 | 0 | 0 |
| English | 1 | 299 | 215 | 84 | 84 |
| English | 2 | 195 | 175 | 66 | 66 |
| English | 3 | 144 | 117 | 23 | 22 |
| English | 5 | 86 | 68 | 1 | 1 |
| English | full | 11 | 10 | 0 | 0 |

The new classifier alone regressed on Welsh single words. Word checks protect them. At three English words the number of unsure results fell from 31 to 17. One former rejection became mixed. On complete English sentences there were nine mixed and three unsure results in each detector. Four mixed examples in the case file are too few to estimate general accuracy on code-switching.

From the repository root with the local package installed, run these commands to compare the classifier columns. The detector column always runs the installed detector. The historical detector column is a recorded baseline from v0.1.0.

```powershell
python scripts/evaluate_classifier.py experiments/classifier/cy_en_other.ftz
python scripts/evaluate_classifier.py
```

## Training recipe

Use Python 3.11 in a separate environment. From the repository root, put the original CorCenCC archive `d.2020.0119878310.zip` in a data directory outside the repository. From [Tatoeba](https://downloads.tatoeba.org/exports/per_language/), put `cym_sentences.tsv.bz2` and `eng_sentences.tsv.bz2` in that same directory. Use its `tatoeba/` subdirectory for the other exports named `<code>_sentences.tsv.bz2`. This run used bre, cat, ces, cor, dan, deu, est, eus, fin, fra, gla, gle, hrv, hun, ind, ita, lat, nld, nob, pol, por, ron, slk, spa, swe, tur and vie.

```powershell
py -3.11 -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install fasttext-wheel==0.9.2 numpy==1.26.4
.\.venv-train\Scripts\python.exe scripts/train_classifier.py ..\data ..\candidate
```

The example assumes your data directory is `..\data`. The trainer only writes to the specified output directory. Use a fresh directory per run. Switch back to the regular project environment for evaluation.

```powershell
python scripts/evaluate_classifier.py ..\candidate\cy_en_other.ftz --test-pieces ..\candidate\clf_test.txt
```

The normalised source sentence determines the split by hash. We sample pieces of 1–25 words, add distinctive single words from training counts and paired contexts with Welsh names, then remove exact fragment overlap between splits, giving training priority. This does not guarantee separation by document or author. Similar sentences can remain and common short pieces are underrepresented outside training. Sampling uses seed 13. Parallel training and refreshed public exports can change results.

The 17 December run used 1,276,687 training rows, 42,906 development rows and 43,372 test rows. The test set included 2,251 single-word pieces. The quantised model's forced top-1 score on these test rows was 42,775/43,372 (98.62%). This is a classifier metric, separate from application-level wrong blocks.

| True label | Predicted cy | Predicted en | Predicted other |
|---|---:|---:|---:|
| cy | 12047 | 217 | 101 |
| en | 64 | 15090 | 53 |
| other | 100 | 62 | 15638 |

The active model is 8,497,787 bytes. SHA-256 is `679518a6b43de3eac7d8e511fa473f4bea9e873c6bbb2b19bda3008b7645fde5`. Both classifier files use CorCenCC (CC BY-NC-SA 4.0) and Tatoeba (CC BY 2.0 FR). See [SOURCES.md](../../SOURCES.md).
