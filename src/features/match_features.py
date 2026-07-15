"""
Job <-> resume match features: skill overlap and experience gap. These feed
the supervised fit_predictor model (src/models/fit_predictor.py) and power
the "skill gap" explanation shown in the app.
"""
from dataclasses import dataclass


@dataclass
class SkillGap:
    matching: list[str]
    missing: list[str]
    gap_percentage: float


def calculate_skill_gap(resume_skills: list[str], job_skills: list[str]) -> SkillGap:
    resume_lower = {s.lower() for s in resume_skills}
    matching = [s for s in job_skills if s.lower() in resume_lower]
    missing = [s for s in job_skills if s not in matching]
    gap_pct = round((len(missing) / len(job_skills)) * 100, 1) if len(job_skills) > 0 else 0.0
    return SkillGap(matching=matching, missing=missing, gap_percentage=gap_pct)


def skill_overlap_score(resume_skills: list[str], job_skills: list[str]) -> float:
    """Jaccard-style overlap in [0, 1]. 1.0 = every job skill is covered."""
    if len(job_skills) == 0:
        return 0.0
    resume_lower = {s.lower() for s in resume_skills}
    matched = sum(1 for s in job_skills if s.lower() in resume_lower)
    return matched / len(job_skills)


def experience_match_score(resume_years: float, required_years: float) -> float:
    """1.0 if resume meets/exceeds requirement, decays linearly if short."""
    if required_years <= 0:
        return 1.0
    if resume_years >= required_years:
        return 1.0
    return max(0.0, resume_years / required_years)


def build_match_feature_row(
    resume_skills: list[str],
    resume_years: float,
    job_skills: list[str],
    required_years: float,
    text_similarity: float,
) -> dict:
    """Single feature row consumed by fit_predictor.FitPredictor.predict()."""
    return {
        "skill_overlap": skill_overlap_score(resume_skills, job_skills),
        "experience_match": experience_match_score(resume_years, required_years),
        "text_similarity": text_similarity,
    }
