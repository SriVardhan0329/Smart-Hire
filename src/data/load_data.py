"""
Loads the three raw CSVs exactly as delivered:

- naukri.csv           title, company, experience, salary, location, job-description, skills
- Linkedin_dataset.csv  title, description, skills   (no company/location/salary)
- Resume_25.csv         Category, Resume              (resume text dump, no name column)

Nothing here cleans or merges data — that happens in preprocess.py. Keeping
loading and cleaning separate makes it easy to re-point at a different source
file later without touching the cleaning logic.
"""
import pandas as pd

from src import config


def load_naukri(nrows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(config.NAUKRI_CSV, nrows=nrows)
    df["source"] = "naukri"
    return df


def load_linkedin_jobs(nrows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(config.LINKEDIN_CSV, nrows=nrows)
    df["source"] = "linkedin"
    return df


def load_resumes(nrows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(config.RESUME_CSV, nrows=nrows)
    return df


def load_all_jobs(nrows: int | None = None) -> pd.DataFrame:
    """Naukri + LinkedIn postings normalized to a common column set."""
    naukri = load_naukri(nrows)
    linkedin = load_linkedin_jobs(nrows)

    naukri_norm = pd.DataFrame({
        "title": naukri["title"],
        "company": naukri.get("company", "Not specified"),
        "location": naukri.get("location", "Not specified"),
        "skills": naukri.get("skills", ""),
        "description": naukri.get("job-description", ""),
        "experience_raw": naukri.get("experience", ""),
        "salary": naukri.get("salary", "Not disclosed"),
        "source": "naukri",
    })

    linkedin_norm = pd.DataFrame({
        "title": linkedin["title"],
        "company": "Not specified",
        "location": "Not specified",
        "skills": linkedin.get("skills", ""),
        "description": linkedin.get("description", ""),
        "experience_raw": "",
        "salary": "Not disclosed",
        "source": "linkedin",
    })

    return pd.concat([naukri_norm, linkedin_norm], ignore_index=True)


if __name__ == "__main__":
    jobs = load_all_jobs(nrows=1000)
    resumes = load_resumes(nrows=1000)
    print(f"jobs sample shape:    {jobs.shape}")
    print(f"resumes sample shape: {resumes.shape}")
