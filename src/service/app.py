"""Web API for welsh-langid, so apps in any language can use it.

    uvicorn service.app:app --app-dir src --port 8000

Docs at /docs. User text is not stored or logged.
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from welsh_langid import __version__, detect_language

# About 10 pages of text; longer input is refused before detection
MAX_TEXT_CHARS = 50_000

app = FastAPI(
    title='welsh-langid',
    version=__version__,
    description='Is a text Welsh, English, both, or neither? Built for short text.',
)


class DetectRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT_CHARS, examples=["Mae hi'n braf heddiw"])


class DetectResponse(BaseModel):
    language: str | None = Field(
        description="'cy' Welsh, 'en' English, 'mixed' both, 'other' neither, "
                    "'unsure' not enough evidence, or null for empty text")


@app.get('/health')
def health():
    return {'status': 'ok', 'version': __version__}


@app.post('/detect', response_model=DetectResponse)
def detect(request: DetectRequest):
    return {'language': detect_language(request.text)}
