"""
Central place for paths and shared constants. Every other module imports
from here instead of hardcoding paths, so the project can be moved / deployed
without touching business logic.
"""
from pathlib import Path

# --- Paths -------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _dir in (INTERIM_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, FIGURES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# --- Raw source files ---------------------------------------------------
NAUKRI_CSV = RAW_DATA_DIR / "naukri.csv"
LINKEDIN_CSV = RAW_DATA_DIR / "Linkedin_dataset.csv"
RESUME_CSV = RAW_DATA_DIR / "Resume_25.csv"

# --- Processed artifacts --------------------------------------------------
JOBS_PROCESSED = PROCESSED_DATA_DIR / "jobs.parquet"
RESUMES_PROCESSED = PROCESSED_DATA_DIR / "resumes.parquet"

# --- Model artifacts -------------------------------------------------------
CLASSIFIER_PATH = MODELS_DIR / "classifier.pkl"
TFIDF_VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
FIT_PREDICTOR_PATH = MODELS_DIR / "fit_predictor.pkl"

# --- Shared params -----------------------------------------------------
RANDOM_STATE = 42
TFIDF_MAX_FEATURES = 5000
N_CLUSTERS = 8
TEST_SIZE = 0.2

STOP_WORDS_EXTRA = {
    "email", "phone", "location", "present", "june", "july", "august", "may",
    "year", "years", "month", "months", "professional", "summary", "experience"
}
