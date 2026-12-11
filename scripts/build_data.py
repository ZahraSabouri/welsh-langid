"""Rebuild the word lists and language models in src/welsh_langid/data from their sources.

    python scripts/build_data.py corcencc_words.xlsx lecsicon_cc0.txt \
        CorCenCC.zip cym_sentences.tsv.bz2 eng_sentences.tsv.bz2

Needs the build extras (pip install -e ".[build]"). Sources and licences: SOURCES.md
"""
import bz2
import collections
import gzip
import io
import json
import math
import os
import re
import sys
import zipfile

import openpyxl

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src', 'welsh_langid', 'data')
# Rarer English forms in wordfreq are mostly names and foreign words from web text
ENGLISH_MIN_ZIPF = 2.5
# Same word pattern as src/welsh_langid/detect.py, so entries with digits or symbols are left out
WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
# Language models: same word pattern as detect.py's LM_WORD_RE
LM_WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
SENTENCE_RE = re.compile(r'[.!?;:\n]+')
LM_MIN_PAIR = 5        # word pairs seen fewer times are left out
LM_TOP_WORDS = 20000   # word pairs are kept only between the most frequent words
CORCENCC_TEXTS = 'd.2020.0119878310/CorCenCCcorpus/CorCenCC_corpus/complete_corpus.zip'


def norm(word):
    word = word.lower().strip("'’-.,")
    return word if WORD_RE.fullmatch(word) else ''


def write_gzip(name, text):
    # mtime=0 so rebuilding the same data gives the same file
    with open(os.path.join(OUT_DIR, name), 'wb') as raw, \
            gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as f:
        f.write(text.encode('utf-8'))


def build_amliadur(path):
    """Yr Amliadur rank-order sheet -> word form and frequency per million."""
    sheet = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    per_million = {}
    for row in sheet.iter_rows(min_row=2, values_only=True):
        word = norm(str(row[1])) if row[1] is not None else ''
        if word:
            per_million[word] = max(per_million.get(word, 0), float(row[3]))
    with open(os.path.join(OUT_DIR, 'welsh-amliadur.tsv'), 'w', encoding='utf-8', newline='\n') as f:
        f.writelines(f'{w}\t{per_million[w]}\n' for w in sorted(per_million))
    return len(per_million)


def build_bangor(path):
    """Bangor lexicon -> unique word forms, names included."""
    forms = set()
    with open(path, encoding='utf-8') as f:
        for line in f:
            word = norm(line.split('\t', 1)[0])
            if word:
                forms.add(word)
    write_gzip('welsh-bangor.txt.gz', ''.join(w + '\n' for w in sorted(forms)))
    return len(forms)


def build_english():
    """wordfreq English -> word form and Zipf frequency (log10 of uses per billion words)."""
    import wordfreq
    zipf = {}
    for word in wordfreq.iter_wordlist('en', wordlist='large'):  # most frequent first
        z = wordfreq.zipf_frequency(word, 'en', wordlist='large')
        if z < ENGLISH_MIN_ZIPF:
            break
        w = norm(word)
        if w:
            zipf[w] = max(zipf.get(w, 0), z)
    with open(os.path.join(OUT_DIR, 'english-wordfreq.tsv'), 'w', encoding='utf-8', newline='\n') as f:
        f.writelines(f'{w}\t{zipf[w]}\n' for w in sorted(zipf))
    return len(zipf)


def untag(token):
    """CorCenCC tokens are word_TAG; keep the word, drop markup like [saib] and numbers."""
    word = token.rsplit('_', 1)[0]
    return '' if word.startswith('[') or any(ch.isdigit() for ch in word) else word


def corcencc_texts(path):
    """CorCenCC texts, one sentence per line, without part-of-speech tags."""
    outer = zipfile.ZipFile(path)
    inner = zipfile.ZipFile(io.BytesIO(outer.read(CORCENCC_TEXTS)))
    for info in inner.infolist():
        if info.filename.startswith('complete_corpus/') and info.filename.endswith('.txt'):
            text = inner.read(info.filename).decode('utf-8', 'replace')
            yield '\n'.join(' '.join(untag(t) for t in line.split()) for line in text.splitlines())


def tatoeba_texts(path):
    with bz2.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            yield line.rstrip('\n').split('\t')[2]


def build_language_model(texts, name):
    """Word and word-pair counts, plus letter trigrams for scoring unseen words by their spelling."""
    words, pairs = collections.Counter(), collections.Counter()
    for text in texts:
        for sentence in SENTENCE_RE.split(text):
            tokens = ['<s>'] + [w.lower().replace('’', "'") for w in LM_WORD_RE.findall(sentence)]
            if len(tokens) > 1:
                words.update(tokens[1:])
                pairs.update(zip(tokens, tokens[1:]))
                words['<s>'] += 1
    total = sum(c for w, c in words.items() if w != '<s>')
    singletons = sum(1 for w, c in words.items() if c == 1 and w != '<s>')
    letters = collections.defaultdict(collections.Counter)
    for w, c in words.items():
        if w != '<s>':
            s = '^^' + w + '$'
            for i in range(2, len(s)):
                letters[s[i - 2:i]][s[i]] += 1 + math.log(c)
    top = {w for w, _ in words.most_common(LM_TOP_WORDS)}
    model = {
        'total': total,
        'singletons': singletons,
        'words': {w: c for w, c in words.items() if c >= 2 or w == '<s>'},
        'pairs': {f'{a} {b}': c for (a, b), c in pairs.items()
                  if c >= LM_MIN_PAIR and b in top and (a in top or a == '<s>')},
        'letters': {k: {c: round(v, 3) for c, v in counts.items()} for k, counts in letters.items()},
    }
    write_gzip(name, json.dumps(model, ensure_ascii=False, sort_keys=True))
    return len(model['words']), len(model['pairs'])


if __name__ == '__main__':
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    amliadur, bangor, corcencc, tatoeba_cym, tatoeba_eng = sys.argv[1:]
    os.makedirs(OUT_DIR, exist_ok=True)
    print('Yr Amliadur:', build_amliadur(amliadur), 'forms')
    print('Bangor:', build_bangor(bangor), 'forms')
    print('wordfreq English:', build_english(), 'forms')
    welsh = lambda: (t for src in (corcencc_texts(corcencc), tatoeba_texts(tatoeba_cym)) for t in src)
    print('Welsh language model (words, word pairs):', build_language_model(welsh(), 'lm-welsh.json.gz'))
    print('English language model (words, word pairs):', build_language_model(tatoeba_texts(tatoeba_eng), 'lm-english.json.gz'))
