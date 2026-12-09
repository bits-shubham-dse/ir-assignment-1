# IR Assignment 1 — Report Draft

**Course:** Information Retrieval (AIMLCZG537 / DSECLZG537) S1-26  
**Marks:** 10  
**App command:** `streamlit run app.py`

## 1. Implementation overview (Virtual Lab)

The Streamlit app (`app.py`) provides the full IR workflow from the front end:

1. Load/upload a mixed document collection (≥50 files: txt/docx/pdf/csv/xlsx)
2. Configure preprocessing in the sidebar
3. Build inverted, biword, and positional indexes
4. Run phrase queries and compare biword vs positional results
5. Benchmark BST vs B-Tree dictionary search
6. Demonstrate tolerant retrieval (wildcards, edit distance, k-grams, Soundex)
7. Show compulsory inferences in Tab G

Supporting modules live under `ir_engine/`.

## 2. Dataset

- Location: `data/documents/`
- Size: **56 documents**
- Formats: 40 `.txt`, 5 `.docx`, 9 `.pdf`, 1 `.csv`, 1 `.xlsx`
- Domain: Information Retrieval / search-systems topical short documents

Regenerate: `python3 scripts/generate_dataset.py`

## 3. Experimental results (fill screenshots from your run)

### B. Preprocessing + stem vs lemma

| Query | Stem top-3 Jaccard | Lemma top-3 Jaccard | Better |
|-------|--------------------|---------------------|--------|
| *(copy from Tab B table)* |  |  |  |

**Conclusion:** Use the **Winner** metric shown in Tab B. On the bundled corpus, stemming often improves recall via aggressive conflation; lemmatization keeps valid lemmas and may win on noisier text. Justify using the on-screen justification text.

### C. Phrase query comparison

| Phrase | Biword hits | Positional hits | Biword-only (false positives) |
|--------|-------------|-----------------|-------------------------------|
| `alpha beta gamma` (default demo) | includes false-positive doc | exact phrase only | `biword_false_positive_demo.txt` |
| e.g. `inverted index` |  |  | usually empty for 2-word phrases |

**Inference:** Positional index is more accurate; biword AND can false-positive on phrases longer than two words.

### D. BST vs B-Tree

| Query term | BST ms | B-Tree ms | Faster |
|------------|--------|-----------|--------|
| *(copy from Tab D)* |  |  |  |

| Structure | Avg search time (ms) |
|-----------|----------------------|
| BST |  |
| B-Tree |  |

**Inference:** Record which structure was faster in your Virtual Lab run. Note: B-Trees excel for disk-backed dictionaries; in-memory microbenchmarks may favor a balanced BST.

### E. Tolerant retrieval

| Imperfect query | System behavior |
|-----------------|-----------------|
| `retriev*` | Wildcard expansion via regex + k-gram candidates |
| `retreival` | Edit-distance correction → `retrieval` |
| phonetic example | Soundex code match against vocabulary |

**Inference:** The model is moderately tolerant to typos and wildcards on this vocabulary; very short tokens and OOV proper names remain harder.

## 4. Compulsory inferences (short answers)

1. **Preprocessing that helped:** lowercasing + stopword removal + hyphen split; optional lemma/stem for morphological variants.
2. **Stem vs lemma:** *(from Tab B winner)* — paste justification from UI.
3. **Phrase index accuracy:** Positional > Biword.
4. **Faster tree:** *(from Tab D)*.
5. **Tolerance:** Wildcards + edit distance + k-grams + Soundex handle imperfect queries reasonably well.
6. **Limitations:** small corpus; no BM25/neural ranker; basic PDF extraction; English-centric phonetics.
7. **Improvements:** BM25 + snippets, compressed postings, hybrid dense retrieval, proper qrel evaluation (MAP/nDCG).

## 5. Demo evidence checklist

- [ ] Screenshot: Tab A document table (≥50 docs)
- [ ] Screenshot: Tab B preprocessing steps + inverted index
- [ ] Screenshot: Tab B stem vs lemma table
- [ ] Screenshot: Tab C biword vs positional comparison
- [ ] Screenshot: Tab D timing table
- [ ] Screenshot: Tab E tolerant corrections
- [ ] Screenshot: Tab G inferences
- [ ] Optional: short screen recording of the app

## 6. Submission files

1. `app.py` + `ir_engine/` + `requirements.txt` + `README.md`
2. `data/documents/` dataset
3. This report + screenshots from Virtual Lab
4. Demo evidence
5. README with install + `streamlit run app.py`
