import pytest

pytest.importorskip('fastapi')
from fastapi.testclient import TestClient  # noqa: E402

from service.app import MAX_TEXT_CHARS, app  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'


@pytest.mark.parametrize('text, language', [
    ("Mae hi'n braf heddiw", 'cy'),
    ('I am a student', 'en'),
    ('kjkdlwspjnofveojwncfoewnf', 'other'),
    ('', None),
])
def test_detect(text, language):
    r = client.post('/detect', json={'text': text})
    assert r.status_code == 200
    assert r.json() == {'language': language}


@pytest.mark.parametrize('body', [{}, {'text': 5}, {'text': 'a' * (MAX_TEXT_CHARS + 1)}])
def test_detect_refuses_bad_input(body):
    assert client.post('/detect', json=body).status_code == 422
