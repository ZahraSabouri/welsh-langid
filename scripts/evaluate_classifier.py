"""Compare a three-way classifier with the complete installed detector.

    python scripts/evaluate_classifier.py [path/to/model.ftz] [--test-pieces clf_test.txt]

Run after installing the local package. A custom path changes only the
classifier-alone column. The detector always uses its own packaged model.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path

import fasttext

from welsh_langid.detect import _classifier, _classifier_input, detect_language

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests' / 'data'


def classify(model, text):
    clean = _classifier_input(text)
    if not clean:
        return 'unsure'
    labels, scores = model.predict(clean, k=1)
    return labels[0].removeprefix('__label__') if scores[0] >= 0.5 else 'unsure'


def report(name, lang, labels):
    counts = Counter(labels)
    blocked = counts['other'] + counts['en' if lang == 'cy' else 'cy']
    return (f'{name}: {blocked}/{len(labels)} blocked ({100 * blocked / len(labels):.2f}%), '
            f"{counts['unsure']} unsure, {counts['mixed']} mixed, {counts[lang]} correct")


def test_pieces(model, path):
    # Score the first prediction even if the classifier would have returned unsure
    counts = Counter()
    with path.open(encoding='utf-8') as f:
        for line in f:
            label, text = line.rstrip('\n').split(' ', 1)
            predicted = model.predict(text, k=1)[0][0]
            counts[label, predicted] += 1
    if not counts:
        raise ValueError(f'No test pieces in {path}')
    labels = sorted({label for pair in counts for label in pair})
    print('Rows are true labels, columns predicted:', *labels)
    for label in labels:
        print(label, *(counts[label, predicted] for predicted in labels))
    correct = sum(counts[label, label] for label in labels)
    print(f'Classifier top-1: {correct}/{counts.total()} ({100 * correct / counts.total():.2f}%)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, nargs='?', help='defaults to the packaged classifier')
    parser.add_argument('--test-pieces', type=Path)
    args = parser.parse_args()
    model = fasttext.load_model(str(args.model)) if args.model else _classifier
    for lang, filename in [('cy', 'ud-welsh-ccg.txt'), ('en', 'ud-welsh-ccg-en.txt')]:
        with (TESTS / filename).open(encoding='utf-8') as f:
            sentences = [s.strip() for s in f if s.strip()]
        for n in (1, 2, 3, 5, None):
            texts = [' '.join(s.split()[:n]) if n else s for s in sentences]
            print(lang, n or 'full', report('classifier', lang, [classify(model, t) for t in texts]),
                  report('detector', lang, [detect_language(t) for t in texts]), sep=' | ')
    with (TESTS / 'language_cases.csv').open(encoding='utf-8-sig') as f:
        cases = {}
        for row in csv.DictReader(f):
            counts = cases.setdefault(row['category'], Counter())
            counts[detect_language(row['text'])] += 1
    for category, counts in sorted(cases.items()):
        print(category, dict(counts))
    if args.test_pieces:
        test_pieces(model, args.test_pieces)


if __name__ == '__main__':
    main()
