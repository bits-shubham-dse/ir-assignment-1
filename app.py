"""
BITS WILP — Information Retrieval Assignment 1
End-to-end Streamlit IR system: preprocess, index, phrase query, trees, tolerant retrieval.
"""

from __future__ import annotations

from pathlib import Path
import nltk
import pandas as pd
import streamlit as st

from ir_engine.indexing import (
    BiwordIndex,
    InvertedIndex,
    PositionalIndex,
    phrase_comparison_example,
)
from ir_engine.loaders import load_documents_from_paths, load_uploaded_files, summarize_docs
from ir_engine.preprocessing import PreprocessConfig, Preprocessor, compare_stem_vs_lemma
from ir_engine.tolerant import TolerantRetriever
from ir_engine.trees import compare_tree_performance

DATA_DIR = Path(__file__).parent / "data" / "documents"

st.set_page_config(page_title="IR Assignment 1 — End-to-End Retrieval", layout="wide")

@st.cache_resource(show_spinner="Downloading NLTK data")
def ensure_nltk_data() -> bool:
    for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
        nltk.download(pkg, quiet=True)

ensure_nltk_data()

# -------------------- helpers --------------------


def default_docs() -> dict:
    if not DATA_DIR.exists():
        return {}
    paths = sorted(DATA_DIR.glob("*"))
    return load_documents_from_paths(paths)


@st.cache_data(show_spinner=False)
def cached_default_docs() -> dict:
    return default_docs()


def get_session_docs() -> dict:
    if "docs" not in st.session_state:
        st.session_state.docs = cached_default_docs()
    return st.session_state.docs


def build_pipeline(docs: dict, cfg: PreprocessConfig):
    prep = Preprocessor(cfg)
    tokenized = prep.process_docs(docs, cfg)
    inv = InvertedIndex()
    inv.build(tokenized)
    bi = BiwordIndex()
    bi.build(tokenized)
    pos = PositionalIndex()
    pos.build(tokenized)
    vocab = sorted({t for toks in tokenized.values() for t in toks})
    tolerant = TolerantRetriever(vocab, k=3)
    return prep, tokenized, inv, bi, pos, vocab, tolerant


# -------------------- sidebar --------------------

st.sidebar.title("IR Controls")
st.sidebar.caption("AIMLCZG537 / DSECLZG537 — Assignment 1")

st.sidebar.header("Preprocessing")
do_lower = st.sidebar.checkbox("Lowercasing", value=True)
do_stop = st.sidebar.checkbox("Stop-word removal", value=True)
do_hyphen = st.sidebar.checkbox("Hyphen handling", value=True)
normalize = st.sidebar.selectbox(
    "Stemming / Lemmatization",
    options=["lemma", "stem", "none"],
    index=0,
    format_func=lambda x: {"lemma": "Lemmatization", "stem": "Stemming", "none": "None"}[x],
)

cfg = PreprocessConfig(
    lowercase=do_lower,
    remove_stopwords=do_stop,
    handle_hyphens=do_hyphen,
    normalize=normalize,
)

st.sidebar.header("Query")
user_query = st.sidebar.text_input("Search query", value="information retrieval")
phrase_query = st.sidebar.text_input(
    "Phrase query",
    value="alpha beta gamma",
    help="Use a 3+ word phrase to see biword false positives vs positional accuracy",
)
tolerant_query = st.sidebar.text_input(
    "Tolerant / imperfect query",
    value="retriev* speling corecton",
    help="Supports wildcards (* ?) and misspellings",
)

# -------------------- main --------------------

st.title("End-to-End Information Retrieval System")
st.write(
    "Assignment-1 : Group 26 "
)
st.write(
    "Upload a document collection, inspect preprocessing and indexes, run phrase and "
    "tolerant queries, and compare BST vs B-Tree dictionary search — all from this UI."
)

tabs = st.tabs(
    [
        "A. Documents",
        "B. Preprocessing",
        "C. Phrase Queries",
        "D. BST vs B-Tree",
        "E. Tolerant Retrieval",
        "G. Inferences",
    ]
)

# ---- A. Documents ----
with tabs[0]:
    st.subheader("Document collection")
    uploaded = st.file_uploader(
        "Upload documents (txt, csv, xlsx, docx, pdf)",
        type=["txt", "csv", "xlsx", "xls", "docx", "pdf", "md"],
        accept_multiple_files=True,
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Load bundled dataset (≥50 docs)", use_container_width=True):
            st.session_state.docs = cached_default_docs()
            st.success(f"Loaded {len(st.session_state.docs)} bundled documents.")
    with col2:
        if st.button("Use uploaded files", use_container_width=True):
            if not uploaded:
                st.warning("Please upload at least one file first.")
            else:
                st.session_state.docs = load_uploaded_files(uploaded)
                st.success(f"Loaded {len(st.session_state.docs)} uploaded documents.")
    with col3:
        if st.button("Merge upload + bundled", use_container_width=True):
            base = dict(cached_default_docs())
            if uploaded:
                base.update(load_uploaded_files(uploaded))
            st.session_state.docs = base
            st.success(f"Collection size: {len(st.session_state.docs)}")

    docs = get_session_docs()
    st.metric("Documents in collection", len(docs))
    if docs:
        summary = pd.DataFrame(summarize_docs(docs))
        st.dataframe(summary, use_container_width=True, hide_index=True)
        pick = st.selectbox("Preview document", options=sorted(docs.keys()))
        st.text_area("Content", docs[pick], height=220)
    else:
        st.info("No documents loaded yet. Click **Load bundled dataset**.")

docs = get_session_docs()
if not docs:
    st.stop()

with st.spinner("Building indexes…"):
    prep, tokenized, inv, bi, pos, vocab, tolerant = build_pipeline(docs, cfg)

# ---- B. Preprocessing ----
with tabs[1]:
    st.subheader("Preprocessing pipeline")
    sample_doc = st.selectbox("Document for step-by-step view", options=sorted(docs.keys()), key="prep_doc")
    trace = prep.process(docs[sample_doc], cfg)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1. Tokenization**")
        st.write(trace.tokens[:80])
        st.markdown("**2. After lowercasing**")
        st.write(trace.after_lowercase[:80])
        st.markdown("**3. After hyphen handling**")
        st.write(trace.after_hyphen[:80])
    with c2:
        st.markdown("**4. After stop-word removal**")
        st.write(trace.after_stopwords[:80])
        st.markdown("**5. After stemming/lemmatization**")
        st.write(trace.after_normalize[:80])
        st.markdown("**Final tokens**")
        st.write(trace.final[:80])

    st.subheader("Inverted index (sample)")
    st.dataframe(pd.DataFrame(inv.as_table(60)), use_container_width=True, hide_index=True)

    st.subheader("Query against inverted index")
    q_trace = prep.process(user_query, cfg)
    hits = sorted(inv.search(q_trace.final))
    st.write(f"Query tokens: `{q_trace.final}`")
    st.write(f"Matching documents ({len(hits)}): {hits if hits else 'None'}")

    st.subheader("Stemming vs Lemmatization comparison")
    eval_queries = [
        user_query,
        "positional index phrase",
        "stemming retrieval quality",
        "spelling correction wildcard",
        "vector space model ranking",
    ]
    cmp = compare_stem_vs_lemma(docs, eval_queries, base_config=cfg)
    st.dataframe(pd.DataFrame(cmp["rows"]), use_container_width=True, hide_index=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Avg stem Jaccard", cmp["avg_stem_jaccard"])
    m2.metric("Avg lemma Jaccard", cmp["avg_lemma_jaccard"])
    m3.metric("Winner", cmp["winner"])
    m4.metric("Vocab stem / lemma", f"{cmp['vocab_stem']} / {cmp['vocab_lemma']}")
    st.info(cmp["justification"])
    st.session_state["stem_lemma_cmp"] = cmp

# ---- C. Phrase queries ----
with tabs[2]:
    st.subheader("Biword vs Positional phrase indexing")
    phrase_tokens = prep.process(phrase_query, cfg).final
    st.write(f"Phrase tokens after preprocessing: `{phrase_tokens}`")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Biword index (sample)**")
        st.dataframe(pd.DataFrame(bi.as_table(40)), use_container_width=True, hide_index=True)
        bw_hits = sorted(bi.search_phrase(phrase_tokens))
        st.write(f"Biword hits ({len(bw_hits)}): {bw_hits if bw_hits else 'None'}")
    with c2:
        st.markdown("**Positional index (sample)**")
        st.dataframe(pd.DataFrame(pos.as_table(30)), use_container_width=True, hide_index=True)
        pos_hits = sorted(pos.search_phrase(phrase_tokens))
        st.write(f"Positional hits ({len(pos_hits)}): {pos_hits if pos_hits else 'None'}")

    comparison = phrase_comparison_example(bi, pos, phrase_tokens)
    st.subheader("Comparison & false positives")
    st.json(
        {
            "phrase": comparison["phrase"],
            "biword_hits": comparison["biword_hits"],
            "positional_hits": comparison["positional_hits"],
            "false_positives_biword_only": comparison["false_positives_biword_only"],
        }
    )
    st.warning(
        "Biword false positives: for phrases longer than 2 tokens, ANDing consecutive "
        "biwords can match documents where pairs appear without forming the exact phrase."
    )
    st.success(
        "Positional indexes are more accurate because they verify consecutive offsets "
        "inside each candidate document."
    )
    st.session_state["phrase_cmp"] = comparison

    st.markdown("**Demo of biword false-positive risk**")
    st.caption(
        "Try a 3+ word phrase. If biword returns extra docs not in positional hits, "
        "those extras are false positives."
    )

# ---- D. Trees ----
with tabs[3]:
    st.subheader("Dictionary search: Binary Search Tree vs B-Tree")
    st.write(f"Vocabulary size under current preprocessing: **{len(vocab)}** terms")

    default_terms = [
        t
        for t in [
            "retrieval",
            "index",
            "query",
            "document",
            "stem",
            "lemma",
            "phrase",
            "vector",
            "ranking",
            "precision",
            "zzz_missing_term",
        ]
        if True
    ]
    # Prefer real vocab terms + one miss
    sample_terms = [t for t in vocab if t in {"retrieval", "index", "query", "document", "phrase", "vector", "rank", "precision", "search", "model"}]
    if len(sample_terms) < 8:
        sample_terms = vocab[:10]
    tree_queries = sample_terms[:10] + ["zzz_missing_term"]

    btree_t = st.slider("B-Tree minimum degree t", min_value=2, max_value=6, value=3)
    repeats = st.slider("Timing repeats per query", min_value=3, max_value=30, value=10)

    if st.button("Run tree performance experiment", type="primary"):
        result = compare_tree_performance(vocab, tree_queries, btree_t=btree_t, repeats=repeats)
        st.session_state["tree_cmp"] = result

    result = st.session_state.get("tree_cmp")
    if result:
        st.dataframe(pd.DataFrame(result["rows"]), use_container_width=True, hide_index=True)
        a, b, c = st.columns(3)
        a.metric("Avg BST search (ms)", result["avg_bst_ms"])
        b.metric("Avg B-Tree search (ms)", result["avg_btree_ms"])
        c.metric("Faster structure", result["faster"])
        st.info(result["inference"])
    else:
        st.info("Click the button to run timed dictionary lookups.")

# ---- E. Tolerant ----
with tabs[4]:
    st.subheader("Tolerant retrieval")
    st.caption("Wildcard queries · spelling / edit-distance correction · k-gram index · Soundex phonetic matching")

    demo = tolerant.demonstrate(tolerant_query, max_dist=2)
    st.write(f"**Original:** `{demo['original_query']}`")
    st.write(f"**Corrected / expanded suggestion:** `{demo['corrected_query']}`")

    for item in demo["token_analysis"]:
        with st.expander(f"Token: {item['token']} ({item['mode']})"):
            st.json(item)

    st.markdown("**K-gram index sample**")
    st.dataframe(pd.DataFrame(tolerant.kgram_table(50)), use_container_width=True, hide_index=True)

    st.markdown("**Quick experiments**")
    e1, e2, e3 = st.columns(3)
    with e1:
        wc = st.text_input("Wildcard pattern", value="retriev*")
        st.write(tolerant.wildcard_search(wc)[:25])
    with e2:
        miss = st.text_input("Misspelling", value="retreival")
        st.write(tolerant.edit_distance_corrections(miss)[:10])
    with e3:
        pho = st.text_input("Phonetic term", value="Smith")
        # add a few name-like tokens if absent — still works on vocab soundex
        st.write(tolerant.phonetic_corrections(pho)[:10])
        st.caption("Soundex matches against vocabulary terms")

    st.session_state["tolerant_demo"] = demo

# ---- G. Inferences ----
with tabs[5]:
    st.subheader("Inferences & discussion (compulsory)")
    cmp = st.session_state.get("stem_lemma_cmp")
    phrase_cmp = st.session_state.get("phrase_cmp")
    tree_cmp = st.session_state.get("tree_cmp")

    st.markdown(
        f"""
### 1. Which preprocessing technique improved retrieval quality?
Lowercasing + stop-word removal + hyphen splitting produce a cleaner vocabulary and denser
useful postings. On this topical IR corpus, **lemmatization** (when selected) tends to keep
semantically coherent terms while still collapsing inflectional variants.

### 2. Was stemming or lemmatization better?
**{(cmp or {}).get('winner', 'Run the Preprocessing tab comparison')}**.
{(cmp or {}).get('justification', 'Open tab B to compute Jaccard comparison.')}
Avg stem Jaccard={(cmp or {}).get('avg_stem_jaccard', '—')}, avg lemma Jaccard={(cmp or {}).get('avg_lemma_jaccard', '—')}.

### 3. Which phrase query index was more accurate?
**Positional index** is more accurate. Biword AND over consecutive pairs can admit
false positives for phrases longer than two tokens
(false-positive docs for current phrase: `{(phrase_cmp or {}).get('false_positives_biword_only', [])}`).

### 4. Which tree structure was faster?
**{(tree_cmp or {}).get('faster', 'Run the BST vs B-Tree experiment in tab D')}**.
{(tree_cmp or {}).get('inference', '')}

### 5. How tolerant was the retrieval model?
The system handles imperfect input via wildcards (`*`,`?`), k-gram candidate generation,
Levenshtein edit-distance correction, and Soundex phonetic matching. Example correction:
`{(st.session_state.get('tolerant_demo') or {}).get('original_query', '')}` →
`{(st.session_state.get('tolerant_demo') or {}).get('corrected_query', '')}`.

### 6. Limitations
- Small curated corpus (educational scale), not a web-scale crawl.
- Boolean / set retrieval without BM25 or dense ranking.
- BST is memory-balanced by construction here; real systems use B+Trees on disk.
- PDF text extraction is basic; OCR is not supported.
- Phonetic matching is English-oriented (Soundex).

### 7. Improvements
- Add BM25 / learning-to-rank and result snippets with highlighting.
- Compressed positional postings and skip pointers.
- Contextual spell correction using query logs / language models.
- Hybrid sparse + dense retrieval and evaluation with qrels (MAP, nDCG).
"""
    )

st.sidebar.success(f"Ready · {len(docs)} docs · {len(vocab)} terms")
