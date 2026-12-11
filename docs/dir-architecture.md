welsh-langid/
  README.md            what it does, how to install, how to call it, licences
  LICENSE              MIT (code only)
  SOURCES.md           every data file, its source and licence
  pyproject.toml       makes it an installable Python package
  src/welsh_langid/    the installable package
    detect.py          today's language.py: detect_language(text)
    data/              word lists, fastText model, the two language models
  src/service/         separate app, not installed with the package
    app.py             web API: POST /detect {"text": ...} → {"language": "cy", ...}
    Dockerfile         to run it as its own container on a server
  experiments/
    classifier/        our trained Welsh / English / other classifier (not used yet), with results
  scripts/             rebuild the data, train and evaluate the classifier
  tests/               the 26,000+ checks and the case tests