"""Text preprocessing pipeline with step-by-step visibility."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize


@dataclass
class PreprocessConfig:
    lowercase: bool = True
    remove_stopwords: bool = True
    handle_hyphens: bool = True
    normalize: str = "lemma"  # none | stem | lemma
    language: str = "english"


@dataclass
class PreprocessTrace:
    raw: str
    tokens: List[str] = field(default_factory=list)
    after_lowercase: List[str] = field(default_factory=list)
    after_hyphen: List[str] = field(default_factory=list)
    after_stopwords: List[str] = field(default_factory=list)
    after_normalize: List[str] = field(default_factory=list)
    final: List[str] = field(default_factory=list)


class Preprocessor:
    def __init__(self, config: Optional[PreprocessConfig] = None):
        self.config = config or PreprocessConfig()
        self._stemmer = PorterStemmer()
        self._lemmatizer = WordNetLemmatizer()
        try:
            self._stopwords: Set[str] = set(stopwords.words(self.config.language))
        except LookupError:
            self._stopwords = {
                "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
                "for", "of", "is", "are", "was", "were", "be", "been", "being",
                "have", "has", "had", "do", "does", "did", "will", "would",
                "could", "should", "may", "might", "must", "shall", "can",
                "this", "that", "these", "those", "i", "you", "he", "she",
                "it", "we", "they", "me", "him", "her", "us", "them", "my",
                "your", "his", "its", "our", "their", "with", "from", "by",
                "as", "into", "about", "than", "then", "so", "if", "not",
            }

    def tokenize(self, text: str) -> List[str]:
        # Keep hyphenated forms initially; punctuation stripped via word_tokenize
        try:
            tokens = word_tokenize(text)
        except LookupError:
            tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", text)
        return [t for t in word_tokenize(text) if re.search(r"[A-Za-z0-9]", t)]

    def handle_hyphens(self, tokens: Sequence[str]) -> List[str]:
        """Split hyphenated tokens into parts and also keep joined form optionally.

        Strategy: replace hyphen with space-equivalent by expanding into parts.
        Example: 'state-of-the-art' -> ['state', 'of', 'the', 'art']
        """
        out: List[str] = []
        for tok in tokens:
            if "-" in tok:
                parts = [p for p in tok.split("-") if p]
                out.extend(parts if parts else [tok.replace("-", "")])
            else:
                out.append(tok)
        return out

    def normalize_token(self, token: str, mode: Optional[str] = None) -> str:
        mode = mode if mode is not None else self.config.normalize
        if mode == "stem":
            return self._stemmer.stem(token)
        if mode == "lemma":
            return self._lemmatizer.lemmatize(token)
        return token

    def process(self, text: str, config: Optional[PreprocessConfig] = None) -> PreprocessTrace:
        cfg = config or self.config
        trace = PreprocessTrace(raw=text)
        tokens = self.tokenize(text)
        trace.tokens = tokens

        current = tokens
        if cfg.lowercase:
            current = [t.lower() for t in current]
        trace.after_lowercase = list(current)

        if cfg.handle_hyphens:
            current = self.handle_hyphens(current)
        trace.after_hyphen = list(current)

        if cfg.remove_stopwords:
            current = [t for t in current if t.lower() not in self._stopwords]
        trace.after_stopwords = list(current)

        if cfg.normalize and cfg.normalize != "none":
            current = [self.normalize_token(t, cfg.normalize) for t in current]
        trace.after_normalize = list(current)
        trace.final = list(current)
        return trace

    def process_docs(
        self, docs: Dict[str, str], config: Optional[PreprocessConfig] = None
    ) -> Dict[str, List[str]]:
        return {doc_id: self.process(text, config).final for doc_id, text in docs.items()}


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def compare_stem_vs_lemma(
    docs: Dict[str, str],
    queries: Sequence[str],
    base_config: Optional[PreprocessConfig] = None,
) -> Dict[str, object]:
    """Compare stemming vs lemmatization via Jaccard overlap of retrieved term sets
    and average query-document similarity on tokenized terms.
    """
    base = base_config or PreprocessConfig()
    stem_cfg = PreprocessConfig(
        lowercase=base.lowercase,
        remove_stopwords=base.remove_stopwords,
        handle_hyphens=base.handle_hyphens,
        normalize="stem",
    )
    lemma_cfg = PreprocessConfig(
        lowercase=base.lowercase,
        remove_stopwords=base.remove_stopwords,
        handle_hyphens=base.handle_hyphens,
        normalize="lemma",
    )
    prep = Preprocessor()
    stem_docs = prep.process_docs(docs, stem_cfg)
    lemma_docs = prep.process_docs(docs, lemma_cfg)

    rows = []
    stem_scores: List[float] = []
    lemma_scores: List[float] = []

    for q in queries:
        q_stem = prep.process(q, stem_cfg).final
        q_lemma = prep.process(q, lemma_cfg).final
        # Rank by Jaccard against each doc; take mean of top-3
        s_sims = sorted((jaccard(q_stem, toks) for toks in stem_docs.values()), reverse=True)
        l_sims = sorted((jaccard(q_lemma, toks) for toks in lemma_docs.values()), reverse=True)
        s_mean = sum(s_sims[:3]) / max(1, min(3, len(s_sims)))
        l_mean = sum(l_sims[:3]) / max(1, min(3, len(l_sims)))
        stem_scores.append(s_mean)
        lemma_scores.append(l_mean)
        rows.append(
            {
                "query": q,
                "stem_top3_jaccard": round(s_mean, 4),
                "lemma_top3_jaccard": round(l_mean, 4),
                "better": "stemming" if s_mean > l_mean else ("lemmatization" if l_mean > s_mean else "tie"),
            }
        )

    avg_stem = sum(stem_scores) / max(1, len(stem_scores))
    avg_lemma = sum(lemma_scores) / max(1, len(lemma_scores))
    winner = (
        "stemming"
        if avg_stem > avg_lemma
        else ("lemmatization" if avg_lemma > avg_stem else "tie")
    )
    justification = (
        "Lemmatization preserves linguistically valid base forms and usually "
        "reduces over-aggressive conflation (e.g., university/universe), which "
        "helps semantic retrieval on topical prose."
        if winner == "lemmatization"
        else (
            "Stemming is more aggressive and can improve recall on short technical "
            "queries by collapsing morphological variants into a shared stem."
            if winner == "stemming"
            else "Both methods produced similar Jaccard retrieval quality on this corpus."
        )
    )
    return {
        "rows": rows,
        "avg_stem_jaccard": round(avg_stem, 4),
        "avg_lemma_jaccard": round(avg_lemma, 4),
        "winner": winner,
        "justification": justification,
        "vocab_stem": len({t for toks in stem_docs.values() for t in toks}),
        "vocab_lemma": len({t for toks in lemma_docs.values() for t in toks}),
    }
