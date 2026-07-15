import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data.preprocess import _parse_experience, _split_skills
from src.features.match_features import (
    calculate_skill_gap,
    experience_match_score,
    skill_overlap_score,
)


def test_split_skills_semicolon():
    assert _split_skills("Python; SQL; Pandas") == ["Python", "SQL", "Pandas"]


def test_split_skills_comma_fallback():
    assert _split_skills("react,typescript,css") == ["react", "typescript", "css"]


def test_split_skills_empty():
    assert _split_skills("") == []
    assert _split_skills(None) == []


def test_parse_experience_range():
    assert _parse_experience("2-7 Yrs") == 2.0


def test_parse_experience_missing():
    assert _parse_experience(None) == 0.0


def test_skill_overlap_full_match():
    assert skill_overlap_score(["Python", "SQL"], ["python", "sql"]) == 1.0


def test_skill_overlap_no_job_skills():
    assert skill_overlap_score(["Python"], []) == 0.0


def test_skill_overlap_partial():
    score = skill_overlap_score(["Python"], ["Python", "SQL"])
    assert score == 0.5


def test_experience_match_meets_requirement():
    assert experience_match_score(5, 3) == 1.0


def test_experience_match_below_requirement():
    assert experience_match_score(1, 4) == 0.25


def test_experience_match_no_requirement():
    assert experience_match_score(0, 0) == 1.0


def test_calculate_skill_gap():
    gap = calculate_skill_gap(["Python", "SQL"], ["Python", "Docker", "Kubernetes"])
    assert gap.matching == ["Python"]
    assert gap.missing == ["Docker", "Kubernetes"]
    assert gap.gap_percentage == round(2 / 3 * 100, 1)
