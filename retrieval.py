import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


_TOKEN_RE = re.compile(r"[\w']+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def _jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


@dataclass
class RetrievedChunk:
    text: str
    score: float
    region: Optional[str] = None


class InMemoryRetriever:
    """
    Minimal regional retriever that ranks docs by token Jaccard overlap.
    Intended as a placeholder for a vector DB.
    """

    def __init__(self) -> None:
        self._region_to_docs: Dict[str, List[str]] = {}

    def add_document(self, region: str, text: str) -> None:
        self._region_to_docs.setdefault(region, []).append(text)

    def search(self, query: str, k: int = 5, region: Optional[str] = None) -> List[RetrievedChunk]:
        tokens_q = _tokenize(query)
        results: List[Tuple[float, str, str]] = []  # (score, region, text)

        regions = [region] if region else list(self._region_to_docs.keys())
        for r in regions:
            for doc in self._region_to_docs.get(r, []):
                score = _jaccard(tokens_q, _tokenize(doc))
                if score > 0.0:
                    results.append((score, r, doc))

        results.sort(key=lambda x: x[0], reverse=True)
        top = results[: max(0, k)]
        return [RetrievedChunk(text=doc, score=score, region=r) for score, r, doc in top]
