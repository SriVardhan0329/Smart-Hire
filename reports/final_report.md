# SmartHire — Final Report

## 1. Data

| Source | Rows used | Notes |
|---|---|---|
| `naukri.csv` | 20,000 (sampled; ~488k available) | title, company, experience, salary, location, description, skills |
| `Linkedin_dataset.csv` | 20,000 (sampled; ~31k available) | title, description, skills — no company/location |
| `Resume_25.csv` | 2,679 | Category, Resume text — no candidate name |

Processed to `data/processed/jobs.parquet` (40,000 rows) and
`data/processed/resumes.parquet` (2,679 rows) via `src/data/preprocess.py`.

## 2. Resume classifier (supervised)

TF-IDF (1-2 grams, 5000 features) + Logistic Regression (`class_weight="balanced"`),
80/20 stratified train/test split.

- **Held-out accuracy: 70.3%** across 25 resume categories
- Strongest categories: DevOps Engineer (F1 1.00), Testing (F1 0.97), Java Developer (F1 0.97), HR (F1 0.90)
- Weakest categories: APPAREL (F1 0.36), CONSULTANT (F1 0.39), ADVOCATE (F1 0.48) — these categories have
  vocabulary that overlaps heavily with adjacent categories in this dataset
- Confusion matrix: `reports/figures/classifier_confusion_matrix.png`

## 3. Recommender (unsupervised)

TF-IDF cosine similarity between resume text and the combined job corpus (40,000 jobs),
re-ranked with skill-gap features. Best-match similarity scores for a 200-resume sample
cluster in the 25–45 range (0–100 scale) — see `reports/figures/recommender_score_distribution.png`.
Realistic given neither corpus was hand-curated for exact skill-alignment.

## 4. Clustering & topics (unsupervised)

KMeans (k=8) over TF-IDF resume vectors, NMF for per-cluster top terms, PCA for 2D visualization
(`reports/figures/resume_clusters_pca.png`). Clusters are interpretable and map cleanly onto
real job families, e.g.:

- Cluster 5: accounting, financial, accounts, accountant, tax, finance
- Cluster 6: food, chef, kitchen, culinary, menu, restaurant
- Cluster 3: students, teacher, classroom, learning, children, school

## 5. Fit predictor (supervised)

Logistic Regression over 3 match features (skill overlap, experience match, text similarity).
Trained on labels synthesized from a weighted combination of those same features plus noise —
a placeholder for real recruiter shortlist/reject outcomes.

- **Accuracy: 89.3%**, **ROC-AUC: 0.959** (on synthetic labels — expect lower performance once
  trained on real outcome data, since real shortlisting involves signals beyond these 3 features)
- Feature coefficients: `reports/figures/fit_predictor_coefficients.png`

## 6. Limitations & next steps

- `fit_predictor` needs real labeled outcomes (actual shortlist/reject decisions) to be trustworthy in production.
- `naukri.csv` / `Linkedin_dataset.csv` are sampled (20k rows each) for iteration speed — retrain
  on the full ~519k combined rows before any production use (`nrows=None` in `preprocess.py`).
- Skill extraction is currently a raw split on the `skills` column; a dedicated skill-normalization
  step (mapping synonyms like "ML" → "Machine Learning") would improve skill-overlap accuracy.
- `Resume_25.csv` classifier categories are dataset-specific labels (e.g. "Testing", "Java Developer")
  and don't cleanly map to `naukri`/`LinkedIn` job categories — a shared taxonomy would tie the two sides together.
