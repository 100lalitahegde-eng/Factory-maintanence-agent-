"""Index synthetic maintenance notes and return source-linked matches."""

import argparse
import json
import re
from pathlib import Path
from hashlib import sha256
from uuid import uuid4

DOCS = Path(__file__).with_name("docs")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class MaintenanceSearch:
    def __init__(self, docs_dir=DOCS, *, encoder=None, client=None):
        encoder_key = MODEL if encoder is None else uuid4().hex
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(MODEL)
        if client is None:
            import chromadb

            client = chromadb.EphemeralClient()

        self.encoder = encoder
        chunks = []
        metadata = []
        ids = []
        for path in sorted(Path(docs_dir).glob("*.md")):
            header, *sections = re.split(r"(?m)^## ", path.read_text(encoding="utf-8"))
            title = header.splitlines()[0].removeprefix("# ").strip()
            doc_id = re.search(r"\*\*Document ID:\*\* (SYN-\d+)", header)
            if doc_id is None:
                raise ValueError(f"Missing synthetic document ID in {path.name}")
            for number, section in enumerate(sections, start=1):
                heading, _, body = section.partition("\n")
                if not body.strip():
                    continue
                ids.append(f"{path.stem}:{number}")
                chunks.append(f"{title}\n{heading}\n{body.strip()}")
                metadata.append({
                    "document_id": doc_id.group(1), "source": path.name,
                    "section": heading.strip(),
                })
        if not chunks:
            raise ValueError("No maintenance sections to index")

        signature = sha256(json.dumps([encoder_key, ids, chunks, metadata]).encode()).hexdigest()
        self.collection = client.get_or_create_collection(
            name=f"maintenance_notes_{signature[:32]}",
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


_index = None


def build_index(docs_folder=DOCS, *, db_path="./chroma_db"):
    """Build or open the index for this version of the documents."""
    import chromadb

    global _index
    _index = MaintenanceSearch(docs_folder, client=chromadb.PersistentClient(path=db_path))
    return _index


def search(query: str, top_k: int = 2) -> list[dict]:
    index = _index if _index is not None else build_index()
    return [
        {"text": hit["excerpt"], "distance": hit["distance"],
         "metadata": {key: hit[key] for key in ("source", "section", "document_id")}}
        for hit in index.search(query, top_k)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(search(args.query, args.limit), indent=2))


if __name__ == "__main__":
    main()
