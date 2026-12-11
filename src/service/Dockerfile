# Build from the repository root:
#   docker build -f src/service/Dockerfile -t welsh-langid .
#   docker run -p 8000:8000 welsh-langid
FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE SOURCES.md ./
COPY src ./src
# Ready-made wheels only, so the image needs no compiler
RUN pip install --no-cache-dir --only-binary=:all: ".[service]"

RUN useradd --create-home langid
USER langid

EXPOSE 8000
CMD ["uvicorn", "service.app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
