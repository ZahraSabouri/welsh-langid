from scripts.train_classifier import disjoint, words
from welsh_langid.detect import _classifier_input


def test_same_words_at_training_and_prediction():
    text = "Dw i’n mynd i'r ysgol."
    assert words(text) == _classifier_input(text).split() == ['dw', "i'n", 'mynd', "i'r", 'ysgol']


def test_initial_name():
    assert _classifier_input('Rhys lives in Cardiff') == 'rhys lives in'
    assert _classifier_input('Rhys lives in Cardiff', skip_first=True) == 'lives in'


def test_keep_shared_pieces_in_one_split_even_if_the_labels_differ():
    rows = {
        'train': [('cy', 'i am')],
        'dev': [('en', 'i am'), ('cy', 'ysgol')],
        'test': [('cy', 'ysgol'), ('cy', 'i am'), ('en', 'school')],
    }
    disjoint(rows)
    assert rows['train'] == [('cy', 'i am')]
    assert rows['dev'] == [('cy', 'ysgol')]
    assert rows['test'] == [('en', 'school')]
