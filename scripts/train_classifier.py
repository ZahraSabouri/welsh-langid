"""Train a fastText classifier for Welsh / English / other on short pieces of real sentences.

Experimental, not used by detect.py yet. Needs the full fastText package (pip install
fasttext-wheel "numpy<2"; the package itself uses the predict-only fasttext-predict):
    python scripts/train_classifier.py DATA_DIR OUT_DIR
DATA_DIR holds the CorCenCC zip (d.2020.0119878310.zip), Tatoeba cym_ and eng_sentences.tsv.bz2,
and tatoeba/ with the other languages' files. Test texts (tests/data) are never used here.
"""
import bz2
import io
import random
import re
import sys
import time
import zipfile
from pathlib import Path

import fasttext

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('data')
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('models')
WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
SENTENCE_RE = re.compile(r'[.!?;:\n]+')
# Piece lengths in words, weighted towards short text, the hard case
LENGTHS = [1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 8, 10, 15, 25]
PER_CLASS = 400_000
PER_OTHER_LANGUAGE = 15_000
MASHING = 40_000
KEYBOARD_ROWS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm']


def words(text):
    return [w.lower().replace('’', "'") for w in WORD_RE.findall(text)]


def tatoeba(path):
    with bz2.open(path, 'rt', encoding='utf-8') as f:
        return [line.rstrip('\n').split('\t')[2] for line in f]


def corcencc():
    outer = zipfile.ZipFile(DATA / 'd.2020.0119878310.zip')
    inner = zipfile.ZipFile(io.BytesIO(outer.read('d.2020.0119878310/CorCenCCcorpus/CorCenCC_corpus/complete_corpus.zip')))
    out = []
    for info in inner.infolist():
        if info.filename.startswith('complete_corpus/') and info.filename.endswith('.txt'):
            text = inner.read(info.filename).decode('utf-8', 'replace')
            # Tokens are word_TAG: keep the word, drop markup like [saib] and numbers
            for line in text.splitlines():
                kept = [t.rsplit('_', 1)[0] for t in line.split()]
                kept = [w for w in kept if not w.startswith('[') and not any(ch.isdigit() for ch in w)]
                out += SENTENCE_RE.split(' '.join(kept))
    return out


def pieces(sentences, n, rng):
    """n random pieces of 1 to 25 words, from the start or the middle of a sentence."""
    rng.shuffle(sentences)
    out = []
    for s in sentences:
        w = words(s)
        if not w:
            continue
        k = rng.choice(LENGTHS)
        start = rng.randint(0, max(0, len(w) - k)) if rng.random() < 0.5 else 0
        out.append(' '.join(w[start:start + k]))
        if len(out) >= n:
            break
    return out


def mashing(n, rng):
    out = []
    for _ in range(n):
        piece = []
        for _ in range(rng.choice([1, 1, 2, 3, 4])):
            row, word = rng.choice(KEYBOARD_ROWS), ''
            for _ in range(rng.randint(3, 14)):
                if rng.random() < 0.3:
                    row = rng.choice(KEYBOARD_ROWS)
                word += rng.choice(row)
            piece.append(word)
        out.append(' '.join(piece))
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(13)
    t = time.time()
    welsh = pieces(corcencc() + tatoeba(DATA / 'cym_sentences.tsv.bz2'), PER_CLASS, rng)
    english = pieces(tatoeba(DATA / 'eng_sentences.tsv.bz2'), PER_CLASS, rng)
    other = []
    for path in sorted((DATA / 'tatoeba').glob('*_sentences.tsv.bz2')):
        got = pieces(tatoeba(path), PER_OTHER_LANGUAGE, rng)
        print(f'  {path.name[:3]}: {len(got)} pieces')
        other += got
    other += mashing(MASHING, rng)
    print(f'pieces: Welsh {len(welsh)}, English {len(english)}, other {len(other)} ({round(time.time() - t)} s)')

    rows = ([f'__label__cy {p}' for p in welsh] + [f'__label__en {p}' for p in english]
            + [f'__label__other {p}' for p in other])
    rng.shuffle(rows)
    split = len(rows) // 20
    (OUT / 'clf_valid.txt').write_text('\n'.join(rows[:split]) + '\n', encoding='utf-8')
    (OUT / 'clf_train.txt').write_text('\n'.join(rows[split:]) + '\n', encoding='utf-8')

    t = time.time()
    model = fasttext.train_supervised(
        input=str(OUT / 'clf_train.txt'), lr=0.5, epoch=10, dim=64,
        wordNgrams=2, minn=2, maxn=5, bucket=2_000_000, loss='softmax', thread=8, verbose=1)
    print(f'trained in {round(time.time() - t)} s; validation (n, precision, recall):',
          model.test(str(OUT / 'clf_valid.txt')))
    model.save_model(str(OUT / 'cy_en_other.bin'))
    model.quantize(input=str(OUT / 'clf_train.txt'), retrain=True, cutoff=200_000, qnorm=True)
    print('quantized validation:', model.test(str(OUT / 'clf_valid.txt')))
    model.save_model(str(OUT / 'cy_en_other.ftz'))
    for f in ('cy_en_other.bin', 'cy_en_other.ftz'):
        print(f, round((OUT / f).stat().st_size / 2**20, 1), 'MB')


if __name__ == '__main__':
    main()
