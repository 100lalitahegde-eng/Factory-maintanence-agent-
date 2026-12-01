"""Evaluate filename hits in the vector top three and in the final answer."""
import csv
import json
from functools import lru_cache
from pathlib import Path

import rag_chain


def score(expected, retrieved, answer):
    return expected in retrieved, (expected in answer["sources"] and
                                  f"[{expected}]" in answer["answer"])


def main():
    # Both calls reuse the same immutable corpus and encoder within this evaluation.
    rag_chain.get_vectorstore = lru_cache(maxsize=2)(rag_chain.get_vectorstore)
    with Path(__file__).with_name("eval_cases.csv").open(encoding="utf8") as handle:
        cases = list(csv.DictReader(handle))
    counts = [0, 0, 0]
    for case in cases:
        domain, query, expected = case["domain"], case["question"], case["source"]
        matches = rag_chain.get_vectorstore(domain).similarity_search_with_score(query, k=3)
        retrieved = [doc.metadata["source"] for doc, _ in matches]
        answer = rag_chain.ask_rag(query, collection_name=domain, k=3)
        hit, cited = score(expected, retrieved, answer)
        counts = [a + b for a, b in zip(counts, (hit, cited, hit and cited), strict=True)]
        print(json.dumps({**case, "retrieved": retrieved, "cited": answer["sources"],
                          "retrieval_hit": hit, "citation_hit": cited}), flush=True)
    for label, count in zip(("retrieval@3", "citation", "both"), counts, strict=True):
        print(f"{label}: {count}/{len(cases)} ({100 * count / len(cases):.1f}%)")


if __name__ == "__main__":
    main()
