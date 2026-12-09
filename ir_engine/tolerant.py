"""Tolerant retrieval: wildcards, k-grams, edit distance, phonetic correction."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def soundex(word: str) -> str:
    word = re.sub(r"[^A-Za-z]", "", word).upper()
    if not word:
        return ""
    first = word[0]
    mapping = {
        **dict.fromkeys(list("BFPV"), "1"),
        **dict.fromkeys(list("CGJKQSXZ"), "2"),
        **dict.fromkeys(list("DT"), "3"),
        **dict.fromkeys(list("L"), "4"),
        **dict.fromkeys(list("MN"), "5"),
        **dict.fromkeys(list("R"), "6"),
    }
    digits = []
    prev = mapping.get(first, "0")
    for ch in word[1:]:
        code = mapping.get(ch)
        if code is None:
            prev = "0"
            continue
        if code != prev:
            digits.append(code)
            prev = code
        if len(digits) == 3:
            break
    return (first + "".join(digits) + "000")[:4]


class TolerantRetriever:
    def __init__(self, vocabulary: Iterable[str], k: int = 3):
        self.vocab: List[str] = sorted(set(vocabulary))
        self.vocab_set: Set[str] = set(self.vocab)
        self.k = k
        self.kgram_index: Dict[str, Set[str]] = defaultdict(set)
        self.soundex_index: Dict[str, Set[str]] = defaultdict(set)
        self._build()

    def _kgrams(self, term: str) -> List[str]:
        padded = f"${term}$"
        if len(padded) < self.k:
            return [padded]
        return [padded[i : i + self.k] for i in range(len(padded) - self.k + 1)]

    def _build(self) -> None:
        for term in self.vocab:
            for kg in self._kgrams(term):
                self.kgram_index[kg].add(term)
            self.soundex_index[soundex(term)].add(term)

    def wildcard_to_regex(self, pattern: str) -> re.Pattern:
        # Support * (any sequence) and ? (single char)
        escaped = ""
        for ch in pattern:
            if ch == "*":
                escaped += ".*"
            elif ch == "?":
                escaped += "."
            else:
                escaped += re.escape(ch)
        return re.compile(f"^{escaped}$")

    def wildcard_search(self, pattern: str) -> List[str]:
        rx = self.wildcard_to_regex(pattern.lower())
        # Optimize with k-grams from non-wildcard segments when possible
        segments = [s for s in re.split(r"[*?]+", pattern.lower()) if s]
        candidates: Optional[Set[str]] = None
        for seg in segments:
            grams = self._kgrams(seg) if len(seg) >= self.k - 2 else []
            # For short segments just scan vocab later
            local: Set[str] = set()
            if grams:
                postings = [self.kgram_index.get(g, set()) for g in grams]
                local = set.intersection(*postings) if postings else set()
            if candidates is None:
                candidates = local if local else None
            elif local:
                candidates &= local
        pool = sorted(candidates) if candidates else self.vocab
        return [t for t in pool if rx.match(t)]

    def edit_distance_corrections(self, term: str, max_dist: int = 2, limit: int = 10) -> List[Tuple[str, int]]:
        term = term.lower()
        scored = []
        # Candidate generation via k-grams for efficiency
        grams = self._kgrams(term)
        candidates: Set[str] = set()
        for g in grams:
            candidates |= self.kgram_index.get(g, set())
        if not candidates:
            candidates = set(self.vocab)
        for cand in candidates:
            d = levenshtein(term, cand)
            if d <= max_dist:
                scored.append((cand, d))
        scored.sort(key=lambda x: (x[1], x[0]))
        return scored[:limit]

    def phonetic_corrections(self, term: str, limit: int = 10) -> List[str]:
        code = soundex(term)
        hits = sorted(self.soundex_index.get(code, set()))
        return hits[:limit]

    def spell_correct(self, term: str, max_dist: int = 2) -> Dict[str, object]:
        term = term.lower()
        exact = term in self.vocab_set
        edits = self.edit_distance_corrections(term, max_dist=max_dist)
        phonetic = self.phonetic_corrections(term)
        suggestion = edits[0][0] if edits else (phonetic[0] if phonetic else None)
        return {
            "term": term,
            "exact_match": exact,
            "suggestion": suggestion,
            "edit_candidates": edits,
            "phonetic_candidates": phonetic,
            "soundex": soundex(term),
        }

    def demonstrate(self, query: str, max_dist: int = 2) -> Dict[str, object]:
        tokens = [t for t in re.findall(r"[A-Za-z0-9*?]+", query.lower())]
        per_token = []
        corrected = []
        for tok in tokens:
            if "*" in tok or "?" in tok:
                hits = self.wildcard_search(tok)
                per_token.append({"token": tok, "mode": "wildcard", "matches": hits[:20], "count": len(hits)})
                corrected.append(hits[0] if hits else tok)
            else:
                info = self.spell_correct(tok, max_dist=max_dist)
                per_token.append({"token": tok, "mode": "spell/edit/phonetic", **info})
                corrected.append(info["suggestion"] or tok)
        return {
            "original_query": query,
            "corrected_query": " ".join(corrected),
            "token_analysis": per_token,
            "k": self.k,
            "vocab_size": len(self.vocab),
        }

    def kgram_table(self, limit: int = 40) -> List[Dict[str, object]]:
        rows = []
        for kg in sorted(self.kgram_index.keys())[:limit]:
            terms = sorted(self.kgram_index[kg])
            rows.append(
                {
                    "kgram": kg,
                    "df": len(terms),
                    "terms_sample": ", ".join(terms[:8]) + ("…" if len(terms) > 8 else ""),
                }
            )
        return rows
