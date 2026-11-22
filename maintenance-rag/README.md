# Maintenance Knowledge Base and Vector Search

The search index retrieves relevant sections from synthetic CNC maintenance notes. Each result includes the document ID, source file, section, excerpt and cosine distance. Lower distance indicates a closer vector match.

> These documents are synthetic. Do not use them as factory manuals or for actual machinery troubleshooting.

## Run search and tests

```sh
python -m pip install -r requirements.txt
python rag_pipeline.py "The coolant jet is weak and supply pressure has fallen."
python -m pytest test_search.py
RUN_EMBEDDING_TEST=1 python -m pytest test_search.py
```

The CLI encodes Markdown sections with Sentence Transformers and searches a persistent Chroma collection in `chroma_db/`. The first live run downloads the embedding model. The default tests use deterministic vectors with Chroma, and the optional test checks a paraphrase with the real model.
