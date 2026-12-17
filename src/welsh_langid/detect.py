"""Is a text Welsh, English, both, or neither?

Start with the alphabet and the words we recognise in each language.
Use the three-way fastText classifier when we need a second opinion.
When the words are common in both languages, their order can help.
For example, "i" and "am" are shared, but "I am" reads as English.
Data files and their licences: SOURCES.md at the repository root.
"""
import collections
import gzip
import json
import math
import os
import re
import unicodedata

import fasttext

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# Thresholds, chosen on the benchmark in Dec 2026 and checked by tests/test_detect.py
SHORT_TEXT_WORDS = 3          # shorter texts cannot be blocked by the classifier
WELSH_WORDS_WIN_UNDER = 4     # below this many words, Welsh-only words outweigh the classifier
LONG_WORD_LETTERS = 4         # words this long carry the evidence...
MIN_LONG_WORDS = 3            # ...when the text has at least this many of them
FREQUENCY_RATIO = 20          # a word belongs to one language if this many times more frequent there
MIXED_SHARE = 0.25            # Welsh-only and English-only words both above this share: mixed
KNOWN_SHARE = 0.5             # Welsh share protecting a text from classifier refusal
UNKNOWN_CAUTION = 0.3         # from this share of unknown words, Welsh needs a model to agree
UNKNOWN_HIGH = 0.6            # warn at this unknown share unless already refused
MASHING_SHARE = 0.8           # share of keyboard-mashing words to refuse
MASHING_SCORE = -2.2          # average log10 probability of each letter after the previous one; mashing scores lower
MODEL_BACKING = 0.5           # model probability that backs Welsh or English
MODEL_OTHER = 0.95            # require strong evidence before blocking a different language
SHORT_OTHER = 0.9             # on short English candidates, warn instead of blocking
CONTEXT_BACKING = 0.95        # strong evidence needed when ignoring a possible initial name
UNSEEN_WELSH_PER_MILLION = 0.05  # Welsh forms missing from the 11M-word corpus are rarer than this
WORD_ORDER_ODDS = 2.0         # log10 odds (100 to 1) for word order to decide Welsh or English
WORD_ORDER_FLUENCY = -1.3     # below this log10 probability per letter, the text reads like neither

WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
LM_WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")  # as in scripts/build_data.py
WELSH_CLITICS = {'n', 'r', 'm', 'th', 'w', 'i', 'ch', 'u', 's'}
ENGLISH_CLITICS = {'s', 't', 're', 've', 'll', 'd', 'm'}
# Mutated start of a word -> its possible radical start (soft, nasal, aspirate, h-prefix)
MUTATIONS = [('ngh', 'c'), ('mh', 'p'), ('nh', 't'), ('ng', 'g'), ('ph', 'p'), ('th', 't'),
             ('ch', 'c'), ('dd', 'd'), ('g', 'c'), ('b', 'p'), ('d', 't'), ('f', 'b'), ('f', 'm'),
             ('l', 'll'), ('r', 'rh'), ('m', 'b'), ('n', 'd'), ('h', '')]
VOWELS = 'aeiouwyâêîôûŵŷáéíóúàèìòùäëïöü'


def _norm(word):
    return word.lower().strip("'’-.,")


def _load_welsh():
    words, per_million = set(), {}
    with open(os.path.join(DATA_DIR, 'welsh-amliadur.tsv'), encoding='utf-8') as f:
        for line in f:
            word, freq = line.rstrip('\n').split('\t')
            words.add(word)
            per_million[word] = float(freq)
    with gzip.open(os.path.join(DATA_DIR, 'welsh-bangor.txt.gz'), 'rt', encoding='utf-8') as f:
        words.update(line.rstrip('\n') for line in f)
    return words, per_million


def _load_english():
    per_million = {}
    with open(os.path.join(DATA_DIR, 'english-wordfreq.tsv'), encoding='utf-8') as f:
        for line in f:
            word, zipf = line.rstrip('\n').split('\t')
            per_million[word] = 10 ** (float(zipf) - 3)  # Zipf is log10 of uses per billion words
    return per_million


def _word_parts(word):
    return [p for p in re.split(r"['’-]", word) if p]


def _letter_transitions():
    """How often each letter follows another in Welsh and English, weighted by word frequency."""
    counts = collections.defaultdict(collections.Counter)
    for per_million in (WELSH_PER_MILLION, ENGLISH_PER_MILLION):
        for word, freq in per_million.items():
            for part in _word_parts(word):
                w = '^' + part + '$'
                for a, b in zip(w, w[1:]):
                    counts[a][b] += freq
    letters = set(counts) | {b for c in counts.values() for b in c}
    return counts, {a: sum(c.values()) for a, c in counts.items()}, len(letters)


WELSH, WELSH_PER_MILLION = _load_welsh()
ENGLISH_PER_MILLION = _load_english()
_TRANSITIONS, _TRANSITION_TOTALS, _LETTERS = _letter_transitions()

class _LanguageModel:
    """Word-pair language model with discounting; unseen words are scored by their spelling."""
    DISCOUNT = 0.75

    def __init__(self, name):
        with gzip.open(os.path.join(DATA_DIR, name), 'rt', encoding='utf-8') as f:
            model = json.load(f)
        self.words, self.pairs, self.letters = model['words'], model['pairs'], model['letters']
        self.total = model['total']
        self.unseen = model['singletons'] / model['total']  # chance of a new word (Good-Turing)
        self.letter_totals = {k: sum(v.values()) for k, v in self.letters.items()}
        self.alphabet = len({c for v in self.letters.values() for c in v}) + 1
        self.after, self.followers = collections.Counter(), collections.Counter()
        for pair, count in self.pairs.items():
            first = pair.split(' ', 1)[0]
            self.after[first] += count
            self.followers[first] += 1

    def _spelling(self, word):
        s = '^^' + word + '$'
        return sum(math.log10((self.letters.get(s[i - 2:i], {}).get(s[i], 0) + 0.1)
                              / (self.letter_totals.get(s[i - 2:i], 0) + 0.1 * self.alphabet))
                   for i in range(2, len(s)))

    def _word(self, word):
        count = self.words.get(word, 0)
        if count:
            return math.log10((1 - self.unseen) * count / self.total)
        return math.log10(self.unseen) + self._spelling(word)

    def scores(self, words):
        """log10 probability of each word, given the word before it."""
        out, prev = [], '<s>'
        for word in words:
            alone = self._word(word)
            after = self.after.get(prev, 0)
            if after:
                pair = self.pairs.get(f'{prev} {word}', 0)
                weight = self.DISCOUNT * self.followers[prev] / after
                alone = math.log10(max(pair - self.DISCOUNT, 0) / after + weight * 10 ** alone)
            out.append(alone)
            prev = word
        return out


_classifier = fasttext.load_model(os.path.join(DATA_DIR, 'cy_en_other.ftz'))
_welsh_model = _LanguageModel('lm-welsh.json.gz')
_english_model = _LanguageModel('lm-english.json.gz')


def _radicals(word):
    """Possible unmutated forms, e.g. nheulu -> teulu."""
    out = [rad + word[len(mut):] for mut, rad in MUTATIONS if word.startswith(mut) and len(word) > len(mut)]
    if word[:1] in VOWELS:
        out.append('g' + word)  # soft mutation drops g
    return out


def _is_welsh(word):
    def one(w):
        return w in WELSH or w in WELSH_CLITICS or any(r in WELSH for r in _radicals(w))
    if one(word):
        return True
    parts = _word_parts(word)
    return len(parts) > 1 and all(one(p) for p in parts)


def _welsh_per_million(word):
    if word in WELSH_PER_MILLION:
        return WELSH_PER_MILLION[word]
    for r in _radicals(word):
        if r in WELSH_PER_MILLION:
            return WELSH_PER_MILLION[r] / 4  # a mutated form is rarer than its radical
    return UNSEEN_WELSH_PER_MILLION


def _english_per_million(word):
    if word in ENGLISH_PER_MILLION:
        return ENGLISH_PER_MILLION[word]
    parts = [p for p in word.replace('’', "'").split("'") if p]
    if len(parts) > 1 and parts[0] in ENGLISH_PER_MILLION and parts[1] in ENGLISH_CLITICS:
        return ENGLISH_PER_MILLION[parts[0]] / 10  # e.g. teacher's
    return 0.0


def word_language(word):
    """'cy' or 'en' if a lower-case word belongs to one language, 'both' if common in both, None if unknown."""
    welsh = _is_welsh(word)
    english = _english_per_million(word)
    if not welsh:
        return 'en' if english else None
    if not english:
        return 'cy'
    ratio = _welsh_per_million(word) / english
    return 'cy' if ratio >= FREQUENCY_RATIO else 'en' if ratio <= 1 / FREQUENCY_RATIO else 'both'


def _mashing(word):
    """Letters that rarely follow each other in Welsh or English, e.g. kjkdlwsp."""
    scores = []
    for part in _word_parts(word):
        w = '^' + part + '$'
        logs = [math.log10((_TRANSITIONS[a][b] + 0.01) / (_TRANSITION_TOTALS.get(a, 0) + 0.01 * _LETTERS))
                for a, b in zip(w, w[1:])]
        scores.append(sum(logs) / len(logs))
    return bool(scores) and min(scores) < MASHING_SCORE


def _word_shares(text):
    raw = WORD_RE.findall(text)
    # Capitalised words after the first are usually names, which are in neither list
    kept = [w for i, w in enumerate(raw) if i == 0 or not w[0].isupper()]
    words = [word for word in map(_norm, kept) if word]
    # Short words (o, to, man) exist in many languages, so judge by longer ones when there are enough
    long_words = [w for w in words if sum(ch.isalpha() for ch in w) >= LONG_WORD_LETTERS]
    judged = long_words if len(long_words) >= MIN_LONG_WORDS else words
    counts = dict(cy=0, en=0, both=0, unknown=0, mashing=0)
    for w in judged:
        lang = word_language(w) or 'unknown'
        counts[lang] += 1
        if lang == 'unknown' and _mashing(w):
            counts['mashing'] += 1
    n = len(judged) or 1
    shares = {k: v / n for k, v in counts.items()}
    shares.update(words=len(words), n_cy=counts['cy'], n_en=counts['en'],
                  repeated=len(raw) >= 3 and len({w.lower() for w in raw}) == 1,
                  name_only=len(raw) > 1 and len(words) == 1,
                  initial_capital=bool(raw and raw[0][0].isupper()))
    return shares


def _other_alphabet(text):
    letters = [ch for ch in text if ch.isalpha()]
    return bool(letters) and sum(not unicodedata.name(ch, '').startswith('LATIN') for ch in letters) > len(letters) / 2


def _classifier_input(text, *, skip_first=False):
    """Keep the first word unless we're checking the rest of a sentence for context."""
    raw = LM_WORD_RE.findall(text)
    kept = ([] if skip_first else raw[:1]) + [w for w in raw[1:] if not w[0].isupper()]
    return ' '.join(w.lower().replace('’', "'") for w in kept)


def _model_scores(text, *, skip_first=False):
    """Return scores in Welsh, English, other order. fastText sorts by probability."""
    clean = _classifier_input(text, skip_first=skip_first)
    if not clean:
        return 0.0, 0.0, 0.0
    labels, probs = _classifier.predict(clean, k=3)
    scores = {label.removeprefix('__label__'): float(p) for label, p in zip(labels, probs)}
    return scores.get('cy', 0.0), scores.get('en', 0.0), scores.get('other', 0.0)


def word_order_language(text):
    """'cy' or 'en' if one language model finds the word sequence far more likely, else None."""
    raw = LM_WORD_RE.findall(text)
    words = [w.lower().replace('’', "'") for w in raw]
    if len(words) < 2:
        return None  # one word has no word order
    cy, en = _welsh_model.scores(words), _english_model.scores(words)
    # Names (capitalised after the first word) are unknown to both, so fluency leaves them out
    kept = [i for i, w in enumerate(raw) if i == 0 or not w[0].isupper()]
    letters = sum(len(words[i]) + 1 for i in kept)
    if max(sum(cy[i] for i in kept), sum(en[i] for i in kept)) / letters < WORD_ORDER_FLUENCY:
        return None
    odds = sum(cy) - sum(en)
    return 'cy' if odds >= WORD_ORDER_ODDS else 'en' if odds <= -WORD_ORDER_ODDS else None


def detect_language(text):
    """'cy', 'en', 'mixed', 'other' (refuse), 'unsure' (analyse with a caution), or None for no text."""
    if not text.strip():
        return None
    # Welsh and English use the Latin alphabet, so other alphabets are caught at any length
    if _other_alphabet(text):
        return 'other'
    s = _word_shares(text)
    if s['words'] == 0:
        return 'unsure'
    if s['mashing'] >= MASHING_SHARE:
        return 'other'
    if s['repeated']:
        return 'unsure'  # repetition alone does not provide independent evidence
    short = s['words'] < SHORT_TEXT_WORDS
    # A few Welsh words with no English votes can be enough, e.g. "Bore da"
    welsh_words_win = (s['words'] < WELSH_WORDS_WIN_UNDER and s['n_cy'] >= 1 and s['n_en'] == 0
                       and s['unknown'] < UNKNOWN_HIGH)
    scores = None
    if not short and not welsh_words_win:
        scores = cy, en, other = _model_scores(text)
        if other >= MODEL_OTHER and s['cy'] < KNOWN_SHARE:
            if s['words'] == SHORT_TEXT_WORDS and s['unknown']:
                return 'unsure'  # little context and a possible name or unseen word
            return 'other'
    if s['unknown'] >= UNKNOWN_HIGH:
        return 'unsure'
    if s['n_cy'] == 0 and s['n_en'] == 0:
        return word_order_language(text) or 'unsure'  # only words common in both, e.g. "i am"
    welsh_share = s['n_cy'] / (s['n_cy'] + s['n_en'])
    if MIXED_SHARE < welsh_share < 1 - MIXED_SHARE:
        return 'mixed'
    language = 'cy' if welsh_share >= 1 - MIXED_SHARE else 'en'
    if language == 'cy' and (short or s['unknown'] < UNKNOWN_CAUTION):
        return 'cy'
    cy, en, other = scores or _model_scores(text)
    if short:
        if s['name_only'] and cy >= CONTEXT_BACKING:
            return 'unsure'  # the remaining name alone is conflicting evidence
        # e.g. "Merci beaucoup": words used in English text, but the classifier favours other
        return 'unsure' if other >= SHORT_OTHER else 'en'
    # A Welsh name at the start can make an English sentence look Welsh
    if language == 'en' and en < MODEL_BACKING:
        if s['initial_capital'] and s['en'] >= KNOWN_SHARE and other < MODEL_BACKING:
            _, context_en, _ = _model_scores(text, skip_first=True)
            if context_en >= CONTEXT_BACKING:
                return 'en'
        return 'en' if word_order_language(text) == 'en' else 'unsure'
    if language == 'cy' and cy < MODEL_BACKING:
        return 'cy' if word_order_language(text) == 'cy' else 'unsure'
    return language
