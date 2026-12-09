# Information Retrieval — Assignment 1

End-to-end Streamlit IR system for BITS WILP AIMLCZG537 / DSECLZG537 (S1-26).

## Features

- **A.** Upload / load document collection (txt, csv, xlsx, docx, pdf) and browse docs
- **B.** Preprocessing: tokenization, lowercasing, stop-words, hyphen handling, stemming/lemmatization + inverted index; stemming vs lemmatization comparison
- **C.** Phrase queries via **biword** and **positional** indexes (false-positive demo)
- **D.** Dictionary lookup with **Binary Search Tree** vs **B-Tree** (timed table)
- **E.** Tolerant retrieval: wildcards, edit distance, k-gram index, Soundex
- **G.** Inferences panel answering all compulsory discussion questions

## Dataset

Bundled collection under `data/documents/` (≥50 files: txt, docx, pdf, csv, xlsx).

Regenerate with:

```bash
python3 scripts/generate_dataset.py
```

## Setup

```bash
python3 -m pip install -r requirements.txt
python3 -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
python3 scripts/generate_dataset.py
```

## Run

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501).

### Suggested demo flow (Virtual Lab screenshots)

1. Tab **A** → **Load bundled dataset** → show document table  
2. Tab **B** → toggle preprocessing options → show step traces + inverted index + stem/lemma table  
3. Tab **C** → phrase `inverted index` / longer phrases → compare biword vs positional  
4. Tab **D** → run tree experiment → capture timing table  
5. Tab **E** → try `retriev*` and misspellings → show corrections  
6. Tab **G** → capture inferences for the report  

## Project layout

```
app.py                 # Streamlit front end
ir_engine/             # IR modules
  preprocessing.py
  indexing.py
  trees.py
  tolerant.py
  loaders.py
data/documents/        # Dataset
scripts/generate_dataset.py
requirements.txt
README.md
```

## Note

Do not expose notebooks as the submission UI — the full workflow runs through Streamlit only.
