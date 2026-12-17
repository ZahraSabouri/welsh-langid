import csv
import os

import pytest

from welsh_langid import detect as detector
from welsh_langid import detect_language, word_language

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
WELSH = {'welsh_word', 'welsh_short', 'welsh_sentence', 'welsh_learner'}
ENGLISH = {'english_word', 'english_short', 'english_sentence'}
BAD_INPUT = {'other_latin', 'romanised', 'nonsense'}


def cases(categories):
    """Texts of data/language_cases.csv in the given categories."""
    with open(os.path.join(DATA_DIR, 'language_cases.csv'), encoding='utf-8-sig') as f:
        return [row['text'] for row in csv.DictReader(f) if row['category'] in categories]


def lines(name):
    with open(os.path.join(DATA_DIR, name), encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


@pytest.mark.parametrize('text', cases(WELSH))
def test_welsh_never_refused(text):
    assert detect_language(text) not in ('en', 'other')


@pytest.mark.parametrize('text', cases(ENGLISH))
def test_english(text):
    assert detect_language(text) == 'en'


@pytest.mark.parametrize('text', cases({'mixed'}))
def test_mixed(text):
    assert detect_language(text) == 'mixed'


@pytest.mark.parametrize('text', cases(BAD_INPUT))
def test_bad_input_never_analysed_silently(text):
    # Refused, or analysed with a caution
    assert detect_language(text) in ('other', 'unsure')


@pytest.mark.parametrize('text', cases({'other_script'}))
def test_other_alphabet_refused(text):
    assert detect_language(text) == 'other'


# The first 1, 2, 3 and 5 words and the whole of 2,717 Welsh sentences and their 2,469 English
# translations. Wrong blocks on very short English are mostly Welsh names (Plaid Cymru, Aled).
@pytest.mark.parametrize('words, english_limit, welsh_limit', [
    (1, 5.0, 0.5),
    (2, 3.0, 0.5),
    (3, 1.5, 0.1),
    (5, 0.5, 0.1),
    (None, 0.5, 0.0),
])
def test_wrong_blocks_on_real_text(words, english_limit, welsh_limit):
    def blocked(sentences, wrong):
        texts = [' '.join(s.split()[:words]) if words else s for s in sentences]
        return 100 * sum(detect_language(t) in wrong for t in texts) / len(texts)
    assert blocked(lines('ud-welsh-ccg-en.txt'), ('cy', 'other')) <= english_limit
    assert blocked(lines('ud-welsh-ccg.txt'), ('en', 'other')) <= welsh_limit


def test_real_welsh_sentences_rarely_unsure():
    results = [detect_language(s) for s in lines('ud-welsh-ccg.txt')]
    assert results.count('unsure') < len(results) / 100


# Single words, mutated forms and names are found in the word lists
@pytest.mark.parametrize('word', ['ysgol', 'nheulu', 'ngardd', 'gath', 'mhlant', 'cymdogaeth',
                                  'Caerdydd', 'Llanfairpwllgwyngyll'])
def test_single_welsh_word(word):
    assert detect_language(word) == 'cy'


@pytest.mark.parametrize('text, language', [
    ('i am', 'en'),              # both words are common Welsh words too; word order decides
    ('I am a student', 'en'),
    ('a man', 'unsure'),         # Welsh too: 'and a place'
    ('man', 'unsure'),           # one word in both languages: no word order to go on
    ('i am happy', 'en'),        # "happy" is English only
    ('Dim problem', 'cy'),
    ('Mae gen i', 'cy'),         # the Welsh words win without consulting the classifier
    ('cwtch', 'unsure'),         # in neither list: analysed with a caution, never refused
])
def test_short_text(text, language):
    assert detect_language(text) == language


def test_random_letters_refused():
    assert detect_language('kjkdlwspjnofveojwncfoewnf') == 'other'


def test_romanised_farsi_is_unsure():
    # "man", "o" and "to" are Welsh words too, so the longer words decide
    assert detect_language('man agar nikam o gar bad, to boro khod ra bash aye doctor') == 'unsure'


@pytest.mark.parametrize('text', ["Je voudrais un café, s'il vous plaît.",
                                  "Tha mi a' fuireach ann an Glaschu."])  # Scottish Gaelic
def test_other_language_refused(text):
    assert detect_language(text) == 'other'


def test_foreign_words_used_in_english_are_not_english():
    assert detect_language('Merci beaucoup') != 'en'


def test_names_are_skipped():
    assert detect_language("Mae'n fab i'r hanesydd Richard Cyril Hughes.") == 'cy'


@pytest.mark.parametrize('word, language', [
    ('the', 'en'),      # in both lists, far more frequent in English
    ('i', 'both'),      # common in both
    ('am', 'both'),
    ('nheulu', 'cy'),   # mutated form of teulu
    ('house', 'en'),
    ('cwtch', None),
])
def test_word_language(word, language):
    assert word_language(word) == language


@pytest.mark.parametrize('text', ['', '   '])
def test_no_text(text):
    assert detect_language(text) is None


@pytest.mark.parametrize('text, expected', [
    ('Wales is also', 'en'),
    ('Was it', 'en'),
    ('Je suis français', 'other'),
    ('blah blah blah', 'unsure'),
    ('STOP stop Stop!', 'unsure'),
    ('Gareth: Helô Mair,', 'unsure'),
    ('Ab urbe condita', 'unsure'),
    ('school ysgol', 'mixed'),
])
def test_classifier_context(text, expected):
    assert detect_language(text) == expected


def test_training_tokenisation():
    assert detector._classifier_input("Mae’n\nbyw yng Nghaerdydd.") == "mae'n byw yng"
    assert detector._classifier_input("Wales is also", skip_first=True) == "is also"
    assert detector._model_scores("...") == (0.0, 0.0, 0.0)


def test_classifier_scores_are_in_fixed_label_order():
    for language, text in enumerate(("Mae hi'n braf heddiw", 'I love you', 'Je suis français')):
        scores = detector._model_scores(text)
        assert scores[language] > 0.9
        assert sum(scores) == pytest.approx(1, abs=0.001)


def test_welsh_word_and_shared_words_can_skip_classifier(monkeypatch):
    def unexpected_call(*args, **kwargs):
        pytest.fail('No classifier needed here')
    monkeypatch.setattr(detector, '_model_scores', unexpected_call)
    assert detect_language('fy nheulu') == 'cy'
    assert detect_language('i am') == 'en'
    assert detect_language('man') == 'unsure'


def test_initial_name_retry_needs_strong_context(monkeypatch):
    calls = []

    def model(text, *, skip_first=False):
        calls.append(skip_first)
        return (0.2, 0.8, 0.0) if skip_first else (0.99, 0.01, 0.0)

    monkeypatch.setattr(detector, '_model_scores', model)
    monkeypatch.setattr(detector, 'word_order_language', lambda text: None)
    assert detect_language('Wales is also') == 'unsure'
    assert calls == [False, True]
