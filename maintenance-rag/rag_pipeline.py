"""Index synthetic maintenance notes and return source-linked matches."""

import argparse
import json
import re
from pathlib import Path
from hashlib import sha256
from uuid import uuid4

DOCS = Path(__file__).with_name("docs")
FACTORY = "factory_docs"
CITY = "city_docs"
CORPORA = {
    FACTORY: (DOCS, DOCS.with_name("docs_factory")),
    CITY: (DOCS.with_name("docs_city"),),
}
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class MaintenanceSearch:
    def __init__(self, docs_dir=DOCS, *, collection_name=FACTORY, encoder=None, client=None):
        encoder_key = MODEL if encoder is None else uuid4().hex
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(MODEL)
        if client is None:
            import chromadb

            client = chromadb.EphemeralClient()

        self.encoder = encoder
        self.client = client
        chunks = []
        metadata = []
        ids = []
        directories = (docs_dir,) if isinstance(docs_dir, (str, Path)) else docs_dir
        for directory in directories:
            if not Path(directory).is_dir():
                raise ValueError(f"Document directory does not exist: {directory}")
        paths = sorted(path for directory in directories for path in Path(directory).glob("*.md"))
        for path in paths:
            header, *sections = re.split(r"(?m)^## ", path.read_text(encoding="utf-8"))
            title = (header.strip().splitlines()[0] if header.strip() else path.stem)
            title = title.removeprefix("# ").strip()
            doc_id = re.search(r"\*\*Document ID:\*\* (SYN-(?:(?:FAC|CITY)-)?\d+)", header)
            if doc_id is None:
                raise ValueError(f"Missing synthetic document ID in {path.name}")
            for number, section in enumerate(sections, start=1):
                heading, _, body = section.partition("\n")
                if not body.strip():
                    continue
                ids.append(f"{doc_id.group(1)}:{number}")
                chunks.append(f"{title}\n{heading}\n{body.strip()}")
                metadata.append({
                    "document_id": doc_id.group(1), "source": path.name,
                    "section": heading.strip(),
                })
        if not chunks:
            raise ValueError("No maintenance sections to index")

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate document IDs in collection")

        signature = sha256(json.dumps([encoder_key, ids, chunks, metadata]).encode()).hexdigest()
        self.collection = client.get_or_create_collection(
            name=f"{collection_name}_{signature[:32]}",
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        if self.collection.count() == len(chunks):
            return

        self.collection.upsert(
            ids=ids, documents=chunks, metadatas=metadata,
            embeddings=self.encoder.encode(chunks, normalize_embeddings=True).tolist(),
        )

    def search(self, query: str, limit: int = 3) -> list[dict]:
        query = query.strip()
        if not query:
            raise ValueError("Query must contain text")
        if type(limit) is not int or limit < 1:
            raise ValueError("Limit must be a positive integer")

        result = self.collection.query(
            query_embeddings=self.encoder.encode([query], normalize_embeddings=True).tolist(),
            n_results=min(limit, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {**source, "excerpt": excerpt, "distance": distance}
            for source, excerpt, distance in zip(
                result["metadatas"][0], result["documents"][0], result["distances"][0],
                strict=True,
            )
        ]


_indexes = {}


def _corpus(collection_name):
    if collection_name not in CORPORA:
        raise ValueError(f"Unknown collection: {collection_name}")
    return CORPORA[collection_name]


def build_collection(collection_name, docs_folder=None, *, db_path="./chroma_db",
                     encoder=None, client=None):
    """Build or reopen the requested domain's collection."""
    default_folders = _corpus(collection_name)

    if client is None:
        import chromadb

        client = chromadb.PersistentClient(path=str(db_path))
    index = MaintenanceSearch(
        default_folders if docs_folder is None else docs_folder,
        collection_name=collection_name, encoder=encoder, client=client,
    )
    _indexes[collection_name] = index
    return index


def build_index(docs_folder=None, *, db_path="./chroma_db"):
    """Build the factory index through the original entry point."""
    return build_collection(FACTORY, docs_folder, db_path=db_path)


def search(query: str, top_k: int = 2, *, collection_name: str = FACTORY) -> list[dict]:
    index = _indexes.get(collection_name)
    if index is None:
        index = build_collection(collection_name)
    return [
        {"text": hit["excerpt"], "distance": hit["distance"],
         "metadata": {key: hit[key] for key in ("source", "section", "document_id")}}
        for hit in index.search(query, top_k)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--collection", choices=tuple(CORPORA), default=FACTORY)
    args = parser.parse_args()
    print(json.dumps(search(args.query, args.limit, collection_name=args.collection), indent=2))


if __name__ == "__main__":
    main()
