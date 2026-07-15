"""
Cleans the raw job / resume frames and writes model-ready parquet files to
data/processed/. Run as a script to (re)build those files:

    python -m src.data.preprocess
"""
import re

import pandas as pd

from src import config
from src.data.load_data import load_all_jobs, load_resumes

SKILL_SPLIT_RE = re.compile(r"[;,]")


def _clean_text(text) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _split_skills(raw) -> list[str]:
    if not isinstance(raw, str) or not raw.strip():
        return []
    parts = SKILL_SPLIT_RE.split(raw)
    return [p.strip() for p in parts if p.strip()]


def _parse_experience(raw) -> float:
    """naukri experience column looks like '2-7 Yrs' -> take the lower bound."""
    if not isinstance(raw, str):
        return 0.0
    match = re.search(r"(\d+(\.\d+)?)", raw)
    return float(match.group(1)) if match else 0.0


def build_jobs(nrows: int | None = None) -> pd.DataFrame:
    jobs = load_all_jobs(nrows=nrows)
    jobs = jobs.dropna(subset=["title"]).copy()

    jobs["title"] = jobs["title"].map(_clean_text)
    jobs["company"] = jobs["company"].fillna("Not specified").map(_clean_text)
    jobs["location"] = jobs["location"].fillna("Not specified").map(_clean_text)
    jobs["description"] = jobs["description"].fillna("").map(_clean_text)
    jobs["salary"] = jobs["salary"].fillna("Not disclosed").map(_clean_text)
    jobs["skills_list"] = jobs["skills"].map(_split_skills)
    jobs["experience_years"] = jobs["experience_raw"].map(_parse_experience)

    jobs["text"] = (
        jobs["title"] + " " + jobs["description"] + " " + jobs["skills"].fillna("")
    ).map(_clean_text)

    jobs["job_id"] = [f"job-{i:06d}" for i in range(len(jobs))]

    return jobs[
        ["job_id", "title", "company", "location", "skills_list", "description",
         "experience_years", "salary", "source", "text"]
    ].reset_index(drop=True)


def build_resumes(nrows: int | None = None) -> pd.DataFrame:
    resumes = load_resumes(nrows=nrows)
    resumes = resumes.dropna(subset=["Resume"]).copy()

    resumes["category"] = resumes["Category"].fillna("General").map(_clean_text)
    resumes["text"] = resumes["Resume"].map(_clean_text)
    resumes["resume_id"] = [f"res-{i:06d}" for i in range(len(resumes))]
    resumes["name"] = [f"Candidate {i + 1}" for i in range(len(resumes))]

    return resumes[["resume_id", "name", "category", "text"]].reset_index(drop=True)


def run(nrows: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    jobs = build_jobs(nrows=nrows)
    resumes = build_resumes(nrows=nrows)

    jobs.to_parquet(config.JOBS_PROCESSED, index=False)
    resumes.to_parquet(config.RESUMES_PROCESSED, index=False)

    print(f"Wrote {len(jobs)} jobs -> {config.JOBS_PROCESSED}")
    print(f"Wrote {len(resumes)} resumes -> {config.RESUMES_PROCESSED}")
    return jobs, resumes


if __name__ == "__main__":
    # Full naukri.csv is ~488k rows; cap by default so this stays fast to
    # re-run locally. Pass nrows=None (or edit below) for the full dataset.
    run(nrows=20000)
