"""Evaluate the experimental classifier on the held-out test sentences in tests/data.

    python scripts/evaluate_classifier.py experiments/classifier/cy_en_other.ftz

Needs fasttext-predict (installed with the package).
"""
import re
import sys
from pathlib import Path

import fasttext

WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
TESTS = Path(__file__).resolve().parent.parent / 'tests' / 'data'


def classify(model, text, other=0.5, language=0.5):
    """'cy', 'en', 'other' or 'unsure'; names (capitalised after the first word) are skipped."""
    raw = WORD_RE.findall(text)
    kept = [w for i, w in enumerate(raw) if i == 0 or not w[:1].isupper()] or raw
    words = ' '.join(w.lower().replace('’', "'") for w in kept)
    if not words:
        return 'unsure'
    labels, probs = model.predict(words, k=3)
    p = {label.replace('__label__', ''): float(x) for label, x in zip(labels, probs)}
    if p.get('other', 0) >= other:
        return 'other'
    if p.get('cy', 0) >= language:
        return 'cy'
    if p.get('en', 0) >= language:
        return 'en'
    return 'unsure'


def lines(name):
    return [line.strip() for line in (TESTS / name).read_text(encoding='utf-8').splitlines() if line.strip()]


def main():
    model = fasttext.load_model(sys.argv[1])
    welsh, english = lines('ud-welsh-ccg.txt'), lines('ud-welsh-ccg-en.txt')
    print('| Text length | English wrongly blocked | Welsh wrongly blocked |')
    print('|---|---|---|')
    for n in (1, 2, 3, 5, None):
        cut = lambda s: ' '.join(s.split()[:n]) if n else s
        en = sum(classify(model, cut(s)) in ('cy', 'other') for s in english) / len(english)
        cy = sum(classify(model, cut(s)) in ('en', 'other') for s in welsh) / len(welsh)
        length = 'Full sentence' if n is None else f"{n} word{'s' if n > 1 else ''}"
        print(f'| {length} | {100 * en:.1f}% | {100 * cy:.1f}% |')


if __name__ == '__main__':
    main()
