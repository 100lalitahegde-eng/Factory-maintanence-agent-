"""Rank records within one asset and return LangChain documents."""

import json
import re
from collections import Counter
from importlib.resources import files

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

TOKEN = re.compile(r"[a-z0-9_]+")
STOPWORDS = set(
    "a an and are at could did do does for had has have how i in is it "
    "me of on or reported seeing that the their this to was were what "
    "when where which with you after got during line shift record "
    "issue problem asset alarm station please".split()
)


def terms(value: str) -> set[str]:
    return set(TOKEN.findall(value.lower())) - STOPWORDS


def load_documents() -> list[Document]:
    resource = files("factory_maintenance").joinpath("data", "records.json")
    return [
        Document(
            id=record["id"],
            page_content=record["text"],
            metadata={key: value for key, value in record.items() if key != "text"},
        )
        for record in json.loads(resource.read_text(encoding="utf-8"))
    ]


class AssetRetriever(BaseRetriever):
    asset_id: str
    documents: list[Document]
    limit: int = 3

    def _get_relevant_documents(self, query: str) -> list[Document]:
        query_terms = terms(query) - terms(self.asset_id)
        candidates = [
            (document, terms(document.page_content) - terms(self.asset_id))
            for document in self.documents
            if document.metadata["asset_id"] == self.asset_id
        ]
        frequency = Counter(word for _, words in candidates for word in words)
        ranked = []
        for document, words in candidates:
            score = sum(
                (2 if any(char.isdigit() for char in word) or "_" in word else 1)
                / frequency[word]
                for word in sorted(words & query_terms)
            )
            if score:
                ranked.append((score, document))
        ranked.sort(key=lambda row: (-row[0], row[1].metadata["id"]))
        return [document for _, document in ranked[:self.limit]]
