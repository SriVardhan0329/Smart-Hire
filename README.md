# SmartHire

Resume classification, job matching, clustering, and shortlisting — a Python
ML project (notebooks + reusable `src/` package + a Streamlit portal),
converted from the original React/TypeScript SmartHire prototype.

## Data

Three real datasets in `data/raw/` (never edited in place):

| File | Rows | Columns |
|---|---|---|
| `naukri.csv` | ~488k | title, company, experience, salary, location, job-description, skills |
| `Linkedin_dataset.csv` | ~31k | title, description, skills |
| `Resume_25.csv` | ~2.7k | Category, Resume |

## Project structure

```
smarthire/
├── data/
│   ├── raw/          # original downloaded datasets (never edit)
│   ├── interim/       # merged / partially cleaned data
│   └── processed/     # final model-ready data (parquet)
├── notebooks/
│   ├── 01_eda.ipynb                # explore jobs + resumes
│   ├── 02_resume_classifier.ipynb  # supervised: category model
│   ├── 03_recommender.ipynb        # unsupervised: similarity ranking
│   ├── 04_clustering_topics.ipynb  # unsupervised: clusters + topics
│   └── 05_fit_predictor.ipynb      # supervised: shortlisting model
├── src/
│   ├── config.py               # paths, constants, params
│   ├── data/
│   │   ├── load_data.py        # read raw datasets
│   │   └── preprocess.py       # clean text, merge job corpus
│   ├── features/
│   │   ├── text_features.py    # TF-IDF vectorizers
│   │   └── match_features.py   # skill overlap, experience match
│   ├── models/
│   │   ├── classifier.py       # train/predict resume category
│   │   ├── recommender.py      # cosine-similarity job ranking
│   │   ├── clustering.py       # KMeans + topic modeling
│   │   └── fit_predictor.py    # shortlisting model
│   ├── parsing/
│   │   └── resume_parser.py    # extract text from PDF/DOCX
│   └── evaluate.py             # metrics for all models
├── models/               # saved .pkl model files
│   ├── classifier.pkl
│   ├── tfidf_vectorizer.pkl
│   └── fit_predictor.pkl
├── app/
│   └── streamlit_app.py  # the web portal UI
├── reports/
│   ├── figures/          # PCA/t-SNE plots, confusion matrices
│   └── final_report.md   # written project report
└── tests/
    └── test_features.py  # unit tests
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## How to run

```bash
# 1. Build model-ready data from the raw CSVs
python -m src.data.preprocess

# 2. Train models (writes models/*.pkl)
python -m src.models.classifier
python -m src.models.fit_predictor

# 3. Explore recommender / clustering ad hoc (no artifacts saved)
python -m src.models.recommender
python -m src.models.clustering

# 4. Run tests
pytest tests/ -q

# 5. Launch the web portal
streamlit run app/streamlit_app.py
```

Or work through `notebooks/01_eda.ipynb` → `05_fit_predictor.ipynb` in order —
each one is runnable top-to-bottom and saves its own figures to
`reports/figures/`.

## Models

- **Classifier** (`src/models/classifier.py`): TF-IDF + Logistic Regression,
  predicts resume category from text. ~70% held-out accuracy on `Resume_25.csv`.
- **Recommender** (`src/models/recommender.py`): TF-IDF cosine similarity,
  ranks jobs against a resume; re-ranked with skill-gap features.
- **Clustering** (`src/models/clustering.py`): KMeans over TF-IDF vectors +
  NMF topic modeling to label each cluster's top terms.
- **Fit predictor** (`src/models/fit_predictor.py`): Logistic Regression over
  match features (skill overlap, experience match, text similarity) →
  shortlist probability. Currently trained on synthesized labels — swap in
  real recruiter shortlist/reject outcomes when available.

## Notes

- `naukri.csv` is large (~70MB / 488k rows); `preprocess.py` caps rows by
  default (`nrows=20000`) for fast local iteration. Set `nrows=None` for the
  full dataset.
- `Linkedin_dataset.csv` has no `company` column — normalized to
  `"Not specified"` in `load_data.load_all_jobs`.
- `Resume_25.csv` has no candidate name column — `preprocess.build_resumes`
  assigns a generated `Candidate N` name.
