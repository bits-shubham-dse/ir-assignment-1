"""Inverted, biword, and positional indexes."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


class InvertedIndex:
    def __init__(self):
        self.index: Dict[str, Set[str]] = defaultdict(set)
        self.doc_tokens: Dict[str, List[str]] = {}

    def build(self, tokenized_docs: Dict[str, List[str]]) -> None:
        self.index.clear()
        self.doc_tokens = dict(tokenized_docs)
        for doc_id, tokens in tokenized_docs.items():
            for tok in tokens:
                self.index[tok].add(doc_id)

    def search(self, query_tokens: Sequence[str]) -> Set[str]:
        if not query_tokens:
            return set()
        postings = [self.index.get(t, set()) for t in query_tokens]
        result = set(postings[0])
        for p in postings[1:]:
            result &= p
        return result

    def as_table(self, limit: int = 50) -> List[Dict[str, object]]:
        rows = []
        for term in sorted(self.index.keys())[:limit]:
            docs = sorted(self.index[term])
            rows.append({"term": term, "df": len(docs), "postings": ", ".join(docs)})
        return rows


class BiwordIndex:
    def __init__(self):
        self.index: Dict[str, Set[str]] = defaultdict(set)
        self.doc_biwords: Dict[str, List[str]] = {}

    @staticmethod
    def biwords(tokens: Sequence[str]) -> List[str]:
        return [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]

    def build(self, tokenized_docs: Dict[str, List[str]]) -> None:
        self.index.clear()
        self.doc_biwords = {}
        for doc_id, tokens in tokenized_docs.items():
            bw = self.biwords(tokens)
            self.doc_biwords[doc_id] = bw
            for pair in bw:
                self.index[pair].add(doc_id)

    def search_phrase(self, phrase_tokens: Sequence[str]) -> Set[str]:
        """AND of consecutive biwords. May produce false positives for longer phrases."""
        if len(phrase_tokens) < 2:
            # Single term: no biword; return empty to force positional for unigrams
            return set()
        pairs = self.biwords(phrase_tokens)
        postings = [self.index.get(p, set()) for p in pairs]
        result = set(postings[0])
        for p in postings[1:]:
            result &= p
        return result

    def as_table(self, limit: int = 50) -> List[Dict[str, object]]:
        rows = []
        for term in sorted(self.index.keys())[:limit]:
            docs = sorted(self.index[term])
            rows.append({"biword": term, "df": len(docs), "postings": ", ".join(docs)})
        return rows


class PositionalIndex:
    def __init__(self):
        # term -> doc_id -> sorted positions
        self.index: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))

    def build(self, tokenized_docs: Dict[str, List[str]]) -> None:
        self.index.clear()
        for doc_id, tokens in tokenized_docs.items():
            for pos, tok in enumerate(tokens):
                self.index[tok][doc_id].append(pos)

    def search_phrase(self, phrase_tokens: Sequence[str]) -> Set[str]:
        if not phrase_tokens:
            return set()
        if len(phrase_tokens) == 1:
            return set(self.index.get(phrase_tokens[0], {}).keys())

        first = phrase_tokens[0]
        if first not in self.index:
            return set()

        candidates = set(self.index[first].keys())
        for tok in phrase_tokens[1:]:
            candidates &= set(self.index.get(tok, {}).keys())
        if not candidates:
            return set()

        hits: Set[str] = set()
        for doc_id in candidates:
            if self._phrase_in_doc(doc_id, phrase_tokens):
                hits.add(doc_id)
        return hits

    def _phrase_in_doc(self, doc_id: str, phrase_tokens: Sequence[str]) -> bool:
        positions = [self.index[t][doc_id] for t in phrase_tokens]
        # Walk possible starts from first term positions
        for start in positions[0]:
            ok = True
            for offset, pos_list in enumerate(positions[1:], start=1):
                if (start + offset) not in pos_list:
                    ok = False
                    break
            if ok:
                return True
        return False

    def as_table(self, limit_terms: int = 30, limit_docs: int = 3) -> List[Dict[str, object]]:
        rows = []
        for term in sorted(self.index.keys())[:limit_terms]:
            doc_map = self.index[term]
            parts = []
            for doc_id in sorted(doc_map.keys())[:limit_docs]:
                parts.append(f"{doc_id}:{doc_map[doc_id][:8]}")
            more = "" if len(doc_map) <= limit_docs else f" (+{len(doc_map) - limit_docs} docs)"
            rows.append(
                {
                    "term": term,
                    "df": len(doc_map),
                    "positions_sample": "; ".join(parts) + more,
                }
            )
        return rows


def phrase_comparison_example(
    biword: BiwordIndex,
    positional: PositionalIndex,
    phrase_tokens: Sequence[str],
) -> Dict[str, object]:
    bw_hits = biword.search_phrase(phrase_tokens)
    pos_hits = positional.search_phrase(phrase_tokens)
    false_pos = sorted(bw_hits - pos_hits)
    return {
        "phrase": " ".join(phrase_tokens),
        "biword_hits": sorted(bw_hits),
        "positional_hits": sorted(pos_hits),
        "false_positives_biword_only": false_pos,
        "biword_may_false_positive": len(phrase_tokens) > 2,
        "explanation": (
            "Biword index ANDs consecutive pairs. For phrases longer than two words, "
            "documents can contain each pair non-contiguously as a chain and still match, "
            "producing false positives. Positional index checks exact consecutive offsets, "
            "so it is more accurate for phrase queries."
        ),
    }
