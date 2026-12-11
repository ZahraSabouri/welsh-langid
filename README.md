# welsh-langid

Is a text Welsh, English, both, or neither? Built for short text, where most language detectors guess.

```python
from welsh_langid import detect_language

detect_language("Mae hi'n braf heddiw")            # 'cy'
detect_language("I am a student")                  # 'en'
detect_language("Dw i'n mynd to the shop heddiw")  # 'mixed'
detect_language("Je voudrais un café, s'il vous plaît.")  # 'other'
detect_language("man")                             # 'unsure': a word in both languages
detect_language("")                                # None
```

| Result | Meaning |
|---|---|
| `cy` | Welsh |
| `en` | English |
| `mixed` | Welsh and English together |
| `other` | Another language, another alphabet, or keyboard mashing |
| `unsure` | Not enough evidence, e.g. one word that exists in both languages |

A language is only claimed on clear evidence, so an app can block an action on `cy`, `en` or `other` and treat `unsure` with a caution.

## How it works

Cheapest evidence first:

1. **Alphabet.** Text mostly outside the Latin alphabet is `other`.
2. **Word lists.** Each word is Welsh only, English only, both, or unknown. Welsh: Yr Amliadur (CorCenCC) and the Bangor Welsh Lexicon, with mutations (*nheulu* → *teulu*). English: wordfreq. A word belongs to one language if it is at least 20 times more frequent there; *i*, *am* and *a* are in both.
3. **Keyboard mashing.** Letter sequences that are rare in Welsh and English, e.g. *kjkdlwsp*.
4. **Detectors.** fastText (176 languages) recognises other languages; Lingua backs Welsh and English.
5. **Word order.** When every word is in both languages, Welsh and English word-pair language models decide: "I am a student" is English because *I am a* is common in English and not in Welsh.

## Results

On the first 1, 2, 3 and 5 words, and the whole, of 2,717 Welsh sentences and their 2,469 English translations (UD Welsh-CCG):

| Text length | English wrongly labelled Welsh or other | Welsh wrongly labelled English or other |
|---|---|---|
| 1 word | 3.4% | 0.2% |
| 2 words | 2.7% | 0.1% |
| 3 words | 0.9% | 0.0% |
| 5 words | 0.0% | 0.0% |
| Full sentence | 0.0% | 0.0% |

Most remaining short English cases are Welsh names that start an English sentence, such as *Plaid Cymru*. `tests/test_detect.py` checks these limits.

## Install

Python 3.11.

```bash
pip install "welsh-langid @ git+https://github.com/ZahraSabouri/welsh-langid@v0.1.0"
```

About 300 MB of memory once loaded; a check takes about 1 ms.

## Web service

For apps in other languages, or to keep the memory out of an app:

```bash
pip install -e ".[service]"
uvicorn service.app:app --app-dir src --port 8000
```

```bash
curl -X POST localhost:8000/detect -H "Content-Type: application/json" -d '{"text": "Bore da"}'
# {"language": "cy"}
```

API docs at `/docs`. With Docker: `docker build -f src/service/Dockerfile -t welsh-langid .` then `docker run -p 8000:8000 welsh-langid`.

## Development

```bash
pip install -e ".[service,test]"
pytest
```

`scripts/build_data.py` rebuilds the data files from the original downloads listed in `SOURCES.md` (`pip install -e ".[build]"`).

## Experiments

`experiments/classifier` holds our own trained Welsh / English / other classifier, with its results. It is not used by `detect_language` yet.

## Licences

The code is MIT. The data files keep their own licences: see `SOURCES.md`. The Welsh language model is made from CorCenCC (CC BY-NC-SA 4.0), so the package as shipped is for **non-commercial use**.

## Credits

CorCenCC and Yr Amliadur (Cardiff University), the Bangor Welsh Lexicon (Bangor University), wordfreq, Tatoeba, fastText, Lingua and UD Welsh-CCG. Full references in `SOURCES.md`.
