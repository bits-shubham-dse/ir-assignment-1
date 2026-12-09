"""Generate >=50 mixed-format IR documents for Assignment 1."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "documents"


TOPICS = [
    ("information_retrieval", "Information Retrieval (IR) is the activity of obtaining information system resources that are relevant to an information need from a collection of those resources. Searches can be based on full-text or other content-based indexing. IR also studies the process of ranking documents by relevance to a user query."),
    ("boolean_model", "The Boolean retrieval model uses Boolean algebra to match documents with queries. Documents are represented as sets of terms. Queries combine terms with AND, OR, and NOT. The model is precise but does not rank documents by relevance strength."),
    ("vector_space_model", "In the vector space model, documents and queries are vectors in a high-dimensional term space. Similarity is often measured with cosine similarity. Term weighting schemes such as TF-IDF improve discrimination among documents."),
    ("tf_idf", "TF-IDF combines term frequency with inverse document frequency. Rare terms receive higher weight because they are more discriminative. TF-IDF is widely used for ranking in classical IR systems and as a baseline feature for learning to rank."),
    ("inverted_index", "An inverted index maps each term to a posting list of documents containing that term. It enables fast Boolean and ranked retrieval. Postings may store document frequency, term frequency, and positional information for phrase queries."),
    ("positional_index", "A positional index stores the positions of each term within documents. This supports phrase queries and proximity search. Positional indexes are larger than simple inverted indexes but more accurate for multi-word phrases."),
    ("biword_index", "A biword index stores consecutive term pairs as index keys. Phrase queries of length two map directly to a single biword lookup. Longer phrases may create false positives because biword pairs can match without exact phrase contiguity."),
    ("tokenization", "Tokenization splits text into units called tokens. Challenges include punctuation, hyphenated words, numbers, URLs, and language-specific scripts. Tokenization choices strongly affect recall and precision of retrieval."),
    ("stopwords", "Stop words are extremely common words such as the, is, and of. Removing stop words reduces index size and can improve precision for some tasks. In phrase search and sentiment analysis, stop words may still be informative."),
    ("stemming", "Stemming reduces words to a crude root form by chopping endings. The Porter stemmer is a classic English stemmer. Stemming increases recall but may conflate unrelated words, harming precision."),
    ("lemmatization", "Lemmatization maps words to their dictionary lemma using vocabulary and morphological analysis. It is slower than stemming but usually produces linguistically valid forms. Lemmatization often yields better semantic coherence."),
    ("wildcard_query", "Wildcard queries contain special characters such as * or ?. They support prefix, suffix, and infix matching. Permuterm indexes and k-gram indexes help answer wildcards efficiently over large dictionaries."),
    ("spelling_correction", "Spelling correction suggests dictionary terms close to a misspelled query. Edit distance, k-gram overlap, and noisy channel models are common techniques. Correction improves usability of search systems."),
    ("edit_distance", "Levenshtein edit distance counts insertions, deletions, and substitutions needed to transform one string into another. It is a foundation of spelling correction and approximate string matching in IR."),
    ("kgram_index", "A k-gram index maps character k-grams to terms containing them. It supports wildcard queries and candidate generation for spelling correction. Trigrams are a frequent practical choice."),
    ("phonetic_matching", "Phonetic algorithms such as Soundex encode words by pronunciation patterns. They help match names that sound alike but are spelled differently. Phonetic matching is useful for people search and noisy queries."),
    ("binary_search_tree", "A binary search tree stores ordered keys with left and right children. Average search is logarithmic for random insertions, but skewed trees degrade to linear time. Balanced variants keep height logarithmic."),
    ("btree_dictionary", "B-Trees are multiway search trees optimized for block storage. High fan-out keeps tree height small. Databases and search engines use B-Trees or variants for dictionary and posting-list metadata."),
    ("heap_law", "Heaps law models vocabulary growth as a power function of collection size. As more documents are added, new unique terms appear at a decreasing rate. Heaps law guides memory planning for dictionaries."),
    ("zipf_law", "Zipf law states that term frequency is inversely proportional to rank. A few terms are very frequent while most terms are rare. This skew motivates stopword lists and compressed posting representations."),
    ("relevance_feedback", "Relevance feedback updates a query using documents marked relevant or non-relevant by the user. Rocchio feedback is a classic vector-space method. Pseudo-relevance feedback assumes top results are relevant."),
    ("query_expansion", "Query expansion adds related terms to the original query to improve recall. Sources include thesauri, word embeddings, and co-occurrence statistics. Careless expansion can introduce topic drift."),
    ("evaluation_metrics", "IR evaluation uses precision, recall, F-measure, MAP, and nDCG. Test collections provide queries, documents, and relevance judgments. Offline metrics complement online click and satisfaction signals."),
    ("precision_recall", "Precision is the fraction of retrieved documents that are relevant. Recall is the fraction of relevant documents that are retrieved. There is often a trade-off between precision and recall."),
    ("bm25", "BM25 is a probabilistic ranking function using term frequency saturation and document length normalization. It remains a strong lexical baseline and is widely used in production search systems."),
    ("language_models", "Language modeling approaches to IR estimate the probability that a document language model generates the query. Query likelihood and KL divergence ranking are common formulations."),
    ("web_crawling", "Web crawlers discover and download pages by following links. Politeness, duplicate detection, and freshness policies are essential. Crawl frontiers prioritize URLs expected to yield valuable content."),
    ("pagerank", "PageRank scores pages using the web link graph. A page is important if important pages link to it. The random surfer model underpins the classic PageRank formulation."),
    ("learning_to_rank", "Learning to rank trains machine learning models on features of query-document pairs. Pointwise, pairwise, and listwise losses optimize different notions of ranking quality."),
    ("neural_ir", "Neural IR uses dense embeddings and transformers to match queries and documents semantically. Dual encoders enable fast approximate nearest neighbor search. Cross-encoders rerank candidates with higher accuracy."),
    ("dense_retrieval", "Dense retrieval encodes queries and documents into continuous vectors. Similarity search replaces exact term matching. Hybrid systems combine dense and sparse signals for robustness."),
    ("approximate_nn", "Approximate nearest neighbor indexes such as HNSW and IVF accelerate dense retrieval at scale. They trade a small recall loss for large latency gains."),
    ("facet_search", "Faceted search lets users refine results by structured attributes such as category, price, or date. Facets are often computed from inverted indexes over metadata fields."),
    ("enterprise_search", "Enterprise search indexes internal documents, emails, wikis, and tickets. Security trimming ensures users only see permitted content. Freshness and entity linking are key challenges."),
    ("cross_lingual_ir", "Cross-lingual IR retrieves documents in a language different from the query. Approaches include translation, multilingual embeddings, and pivot languages."),
    ("multimedia_ir", "Multimedia IR retrieves images, audio, and video using content features and metadata. Multimodal models align text queries with visual or acoustic representations."),
    ("duplication_detection", "Near-duplicate detection identifies pages with similar content. Fingerprinting and shingling techniques reduce index bloat and improve result diversity."),
    ("index_compression", "Index compression reduces posting-list storage using gap encoding, variable-byte codes, and Elias codes. Smaller indexes improve cache locality and query latency."),
    ("distributed_ir", "Distributed IR partitions documents or terms across machines. Broker architectures scatter queries and gather partial results. Consistency and load balancing are critical."),
    ("session_search", "Session-aware search models sequences of queries and clicks. Context from earlier interactions can disambiguate intent and improve ranking for exploratory search."),
    ("personalization", "Personalized retrieval adapts ranking to user preferences and history. Privacy-preserving personalization balances utility with data protection requirements."),
    ("question_answering", "Open-domain question answering retrieves evidence passages and then extracts or generates answers. Retrieval quality strongly influences final answer correctness."),
    ("rag_systems", "Retrieval-augmented generation combines a retriever with a large language model. Retrieved passages ground the generator and reduce hallucinations for knowledge-intensive tasks."),
    ("knowledge_graphs", "Knowledge graphs store entities and relations that can enrich retrieval. Entity linking connects mentions in text to graph nodes for better semantic matching."),
    ("click_models", "Click models interpret user clicks as noisy relevance signals. Position bias correction is needed before using clicks for ranking supervision."),
    ("a_b_testing", "Online A/B tests compare ranking variants using live traffic. Interleaving and counterfactual evaluation help measure impact with limited risk."),
    ("cold_start", "Cold-start problems arise for new documents or users with little interaction data. Content features and exploration strategies mitigate cold start."),
    ("legal_ir", "Legal information retrieval must handle statutes, case law, and citations. Authority and recency interact with topical relevance in complex ways."),
    ("medical_ir", "Medical IR supports clinicians and researchers with literature and patient-record search. Domain vocabularies such as MeSH improve query interpretation."),
    ("scientific_search", "Scientific literature search relies on citations, authorship, and technical terminology. Phrase queries for method names are common and benefit from positional indexes."),
    ("news_retrieval", "News retrieval emphasizes freshness and event clustering. Breaking stories require rapid indexing and deduplication across agencies."),
    ("e_commerce_search", "E-commerce search blends lexical matching with business constraints such as stock and margin. Query understanding must handle brand names and product attributes."),
    ("voice_search", "Voice search queries are longer and more conversational. Automatic speech recognition errors increase the need for tolerant retrieval techniques."),
    ("mobile_search", "Mobile search is influenced by location, short sessions, and touch interfaces. Result snippets and vertical packing matter more on small screens."),
]


def write_txt(name: str, text: str) -> None:
    (OUT / f"{name}.txt").write_text(text + "\n", encoding="utf-8")


def write_docx(name: str, text: str) -> None:
    doc = Document()
    doc.add_heading(name.replace("_", " ").title(), level=1)
    doc.add_paragraph(text)
    doc.save(OUT / f"{name}.docx")


def write_pdf(name: str, text: str) -> None:
    # Minimal single-page PDF with text as a content stream (simple Latin text).
    # Using reportlab would be nicer but keep dependency light: create via pypdf page
    # by writing a tiny PDF manually.
    safe = text.replace("(", "[").replace(")", "]")[:1200]
    content = f"BT /F1 11 Tf 50 750 Td 14 TL ({name.replace('_', ' ')}) Tj T* ({safe[:90]}) Tj ET"
    # Build a very small PDF file with Helvetica
    objects = []

    def obj(n: int, body: str) -> bytes:
        return f"{n} 0 obj\n{body}\nendobj\n".encode("latin-1", errors="replace")

    objects.append(obj(1, "<< /Type /Catalog /Pages 2 0 R >>"))
    objects.append(obj(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"))
    objects.append(
        obj(
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            "/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        )
    )
    stream = f"<< /Length {len(content)} >>\nstream\n{content}\nendstream"
    objects.append(obj(4, stream))
    objects.append(obj(5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"))

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for o in objects:
        offsets.append(len(pdf))
        pdf.extend(o)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode())
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    (OUT / f"{name}.pdf").write_bytes(pdf)


def write_csv_bundle() -> None:
    rows = [
        {"topic": "ranking", "note": "Learning to rank uses labeled query document pairs."},
        {"topic": "indexing", "note": "Inverted indexes support fast Boolean retrieval."},
        {"topic": "evaluation", "note": "nDCG accounts for graded relevance and rank position."},
        {"topic": "tolerance", "note": "Edit distance helps correct spelling mistakes in queries."},
        {"topic": "phrases", "note": "Positional indexes verify exact phrase adjacency."},
    ]
    pd.DataFrame(rows).to_csv(OUT / "ir_notes.csv", index=False)


def write_xlsx_bundle() -> None:
    rows = [
        {"concept": "TF-IDF", "summary": "Term weighting using frequency and rarity."},
        {"concept": "BM25", "summary": "Probabilistic ranking with term saturation."},
        {"concept": "Soundex", "summary": "Phonetic encoding for approximate name matching."},
        {"concept": "B-Tree", "summary": "Multiway tree dictionary for external memory."},
        {"concept": "Biword", "summary": "Index of consecutive term pairs for phrases."},
    ]
    pd.DataFrame(rows).to_excel(OUT / "ir_concepts.xlsx", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.iterdir():
        if p.is_file():
            p.unlink()

    # 40 txt, 5 docx, 5 pdf from topics, plus csv/xlsx => 52 files
    for i, (name, text) in enumerate(TOPICS):
        if i < 40:
            write_txt(name, text)
        elif i < 45:
            write_docx(name, text)
        else:
            write_pdf(name, text)

    write_csv_bundle()
    write_xlsx_bundle()

    # Phrase-query demo: biword false positive without exact contiguous phrase
    write_txt(
        "biword_false_positive_demo",
        (
            "Alpha beta appears near the introduction section. "
            "Separately beta gamma appears near the conclusion section. "
            "Those pairs exist apart so the full three word phrase does not occur contiguously."
        ),
    )
    write_txt(
        "true_phrase_alpha_beta_gamma",
        "This document contains the exact phrase alpha beta gamma inside one sentence.",
    )

    files = sorted(OUT.iterdir())
    print(f"Generated {len(files)} documents in {OUT}")
    for ext in [".txt", ".docx", ".pdf", ".csv", ".xlsx"]:
        print(f"  {ext}: {sum(1 for f in files if f.suffix.lower() == ext)}")


if __name__ == "__main__":
    main()
