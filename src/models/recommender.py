"""
Unsupervised model: ranks jobs against a resume by cosine similarity over a
shared TF-IDF space. No labels needed — this is pure content-based filtering.
"""
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.features.match_features import calculate_skill_gap
from src.features.skill_vocab import extract_skills
from src.features.text_features import fit_vectorizer


class JobRecommender:
    def __init__(self, jobs: pd.DataFrame):
        self.jobs = jobs.reset_index(drop=True)
        self.vectorizer, self.job_matrix = fit_vectorizer(self.jobs["text"])
        # Job postings' "skills" columns are too inconsistently delimited to
        # split reliably (naukri often has no comma/semicolon at all), so we
        # detect skills from job text using the same curated vocabulary used
        # for resumes — this keeps both sides of the comparison consistent.
        self._job_skills_cache = self.jobs["text"].apply(extract_skills)

    def recommend(self, resume_text: str, resume_skills: list[str], top_n: int = 10) -> pd.DataFrame:
        resume_vec = self.vectorizer.transform([resume_text])
        scores = cosine_similarity(resume_vec, self.job_matrix).flatten()

        results = self.jobs.copy()
        results["similarity_score"] = (scores * 100).round(2)
        results["_job_skills"] = self._job_skills_cache
        results = results.sort_values("similarity_score", ascending=False).head(top_n)

        gaps = results["_job_skills"].apply(lambda job_skills: calculate_skill_gap(resume_skills, job_skills))
        results["matching_skills"] = [g.matching for g in gaps]
        results["missing_skills"] = [g.missing for g in gaps]
        results["skill_gap_pct"] = [g.gap_percentage for g in gaps]

        return results[
            ["job_id", "title", "company", "location", "similarity_score",
             "matching_skills", "missing_skills", "skill_gap_pct"]
        ].reset_index(drop=True)


if __name__ == "__main__":
    from src import config

    jobs = pd.read_parquet(config.JOBS_PROCESSED)
    resumes = pd.read_parquet(config.RESUMES_PROCESSED)

    recommender = JobRecommender(jobs)
    sample = resumes.iloc[0]
    recs = recommender.recommend(sample["text"], resume_skills=[], top_n=5)
    print(f"Top matches for {sample['name']} ({sample['category']}):")
    print(recs[["title", "company", "similarity_score"]])
