"""Train the short-text fastText model. See experiments/classifier/README.md.

Use a separate environment with fasttext-wheel and numpy<2. The runtime only
needs fasttext-predict. No benchmark texts are read here.
"""
import argparse
import bz2
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import re
import zipfile

WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
SENTENCE_RE = re.compile(r'[.!?;:\n]+')
LENGTHS = [1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 8, 10, 15, 25]
KEYBOARD_ROWS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm']


def words(text):
    return [w.lower().replace('’', "'") for w in WORD_RE.findall(text)]


def tatoeba(path):
    with bz2.open(path, 'rt', encoding='utf-8') as f:
        return [line.rstrip('\n').split('\t')[2] for line in f]


def corcencc(path):
    with zipfile.ZipFile(path) as outer:
        archive = outer.read('d.2020.0119878310/CorCenCCcorpus/CorCenCC_corpus/complete_corpus.zip')
    out = []
    with zipfile.ZipFile(io.BytesIO(archive)) as inner:
        for info in inner.infolist():
            if info.filename.startswith('complete_corpus/') and info.filename.endswith('.txt'):
                text = inner.read(info.filename).decode('utf-8', 'replace')
                for line in text.splitlines():
                    tokens = [t.rsplit('_', 1)[0] for t in line.split()]
                    kept = [w for w in tokens if not w.startswith('[') and not any(c.isdigit() for c in w)]
                    out.extend(SENTENCE_RE.split(' '.join(kept)))
    return out


def split_for(sentence):
    # Split before sampling so two pieces of the same sentence stay together
    bucket = int.from_bytes(hashlib.blake2b(sentence.encode(), digest_size=8).digest(), 'big') % 100
    return 'dev' if bucket < 5 else 'test' if bucket < 10 else 'train'


def sample(sentences, limit, lang, rng, rows, counts):
    rng.shuffle(sentences)
    used = 0
    for sentence in sentences:
        tokens = words(sentence)
        if not tokens:
            continue
        split = split_for(' '.join(tokens))
        if split == 'train' and lang in counts:
            counts[lang].update(tokens)
        k = rng.choice(LENGTHS)
        start = rng.randint(0, max(0, len(tokens) - k)) if rng.random() < 0.5 else 0
        rows[split].append((lang, ' '.join(tokens[start:start + k])))
        used += 1
        if used >= limit:
            break


def mashing(rng):
    piece = []
    for _ in range(rng.choice([1, 1, 2, 3, 4])):
        row, word = rng.choice(KEYBOARD_ROWS), ''
        for _ in range(rng.randint(3, 14)):
            if rng.random() < 0.3:
                row = rng.choice(KEYBOARD_ROWS)
            word += rng.choice(row)
        piece.append(word)
    return ' '.join(piece)


def augment(train, counts):
    # Include distinctive words on their own as well as in sentences
    for lang, other in [('en', 'cy'), ('cy', 'en')]:
        for token, count in counts[lang].items():
            if len(token) >= 3 and count >= 5 and count >= 20 * counts[other][token]:
                train.extend([(lang, token)] * 2)
    # Use the same names in Welsh and English so the words around them matter
    names = ('aled elin rhys carys gareth siân emyr owain gwyn megan sian alun '
             'dewi ieuan dafydd dylan gethin nessa eleri huw ioan osian hywel '
             'ceri angharad fflur bethan gwen lowri gruffudd elis').split()
    places = 'aberystwyth caerdydd bangor abertawe llanelli caerfyrddin conwy caernarfon'.split()
    for name in names + places:
        for en, cy in [('is', 'yw'), ('was', 'oedd'), ('has', 'sydd'), ('and', 'a'),
                       ('will be', 'fydd'), ('was the first', 'oedd y cyntaf'),
                       ('is also', 'hefyd'), ('was in', 'oedd yn')]:
            train.extend([('en', f'{name} {en}'), ('cy', f'{name} {cy}')])
    for name in names:
        for place in places:
            for en, cy in [('likes', 'yn hoffi'), ('loves', 'yn caru'),
                           ('knows', 'yn adnabod'), ('visits', 'yn ymweld â')]:
                train.append(('en', f'{name} {en} {place}'))
                train.append(('cy', f'mae {name} {cy} {place}'))


def disjoint(rows):
    # Different sentences can still give us the same short piece in both sets
    seen = set()
    for split in ('train', 'dev', 'test'):
        if split != 'train':
            rows[split] = [(lang, p) for lang, p in rows[split] if p not in seen]
        seen.update(p for _, p in rows[split])


def build(data, corpus, out):
    rng = random.Random(13)
    rows = {s: [] for s in ('train', 'dev', 'test')}
    counts = {'cy': Counter(), 'en': Counter()}
    sample(corcencc(corpus) + tatoeba(data / 'cym_sentences.tsv.bz2'), 450_000, 'cy', rng, rows, counts)
    sample(tatoeba(data / 'eng_sentences.tsv.bz2'), 500_000, 'en', rng, rows, counts)
    for path in sorted((data / 'tatoeba').glob('*_sentences.tsv.bz2')):
        sample(tatoeba(path), 16_000, 'other', rng, rows, counts)
    for _ in range(40_000):
        noise = mashing(rng)
        rows[split_for(noise)].append(('other', noise))
    augment(rows['train'], counts)
    disjoint(rows)
    summary = {}
    for split, pairs in rows.items():
        rng.shuffle(pairs)
        summary[split] = Counter(lang for lang, _ in pairs)
        with (out / f'clf_{split}.txt').open('w', encoding='utf-8', newline='\n') as f:
            for lang, piece in pairs:
                f.write(f'__label__{lang} {piece}\n')
    print(summary, flush=True)
    (out / 'counts.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


def main():
    import fasttext
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--corpus', type=Path)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    corpus = args.corpus or args.data / 'd.2020.0119878310.zip'
    if args.threads < 1:
        parser.error('--threads must be positive')
    if not any((args.data / 'tatoeba').glob('*_sentences.tsv.bz2')):
        parser.error('Expected other-language sentence files under data/tatoeba/')
    build(args.data, corpus, args.out)
    training = str(args.out / 'clf_train.txt')
    model = fasttext.train_supervised(
        input=training, lr=0.5, epoch=10, dim=64, wordNgrams=2, minn=2, maxn=5,
        bucket=2_000_000, loss='softmax', thread=args.threads, verbose=0)
    print('Dev before quantisation:', model.test(str(args.out / 'clf_dev.txt')), flush=True)
    model.quantize(input=training, retrain=True, cutoff=200_000, qnorm=True, verbose=0)
    print('Dev after quantisation:', model.test(str(args.out / 'clf_dev.txt')), flush=True)
    model.save_model(str(args.out / 'cy_en_other.ftz'))


if __name__ == '__main__':
    main()
