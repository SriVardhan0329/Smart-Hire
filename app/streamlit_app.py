"""
SmartHire web portal. Run with:

    streamlit run app/streamlit_app.py

Expects data/processed/*.parquet (run `python -m src.data.preprocess` first)
and models/*.pkl (run the training scripts in src/models/, or notebooks
02/05, first).
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src import config
from src.features.match_features import build_match_feature_row, calculate_skill_gap
from src.features.skill_vocab import extract_skills
from src.models.classifier import ResumeClassifier
from src.models.fit_predictor import FEATURE_COLUMNS, FitPredictor
from src.models.recommender import JobRecommender
from src.parsing.resume_parser import parse_resume

st.set_page_config(page_title="SmartHire", page_icon="🧑‍💼", layout="wide")


@st.cache_data
def load_data():
    jobs = pd.read_parquet(config.JOBS_PROCESSED)
    resumes = pd.read_parquet(config.RESUMES_PROCESSED)
    return jobs, resumes


@st.cache_resource
def load_models(_jobs: pd.DataFrame):
    classifier = ResumeClassifier.load() if config.CLASSIFIER_PATH.exists() else None
    fit_predictor = FitPredictor.load() if config.FIT_PREDICTOR_PATH.exists() else None
    recommender = JobRecommender(_jobs)
    return classifier, fit_predictor, recommender


st.title("🧑‍💼 SmartHire")
st.caption("Resume classification, job matching, and shortlisting — all model-driven.")

if not config.JOBS_PROCESSED.exists() or not config.RESUMES_PROCESSED.exists():
    st.error(
        "No processed data found. Run `python -m src.data.preprocess` from the "
        "project root first."
    )
    st.stop()

jobs, resumes = load_data()
classifier, fit_predictor, recommender = load_models(jobs)

tab_upload, tab_matches, tab_explore = st.tabs(["📄 Upload Resume", "🎯 Job Matches", "📊 Explore Data"])

with tab_upload:
    st.subheader("Upload a resume")
    uploaded = st.file_uploader("PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
    pasted_text = st.text_area("...or paste resume text directly", height=200)

    resume_text = ""
    if uploaded is not None:
        import tempfile
        tmp_path = Path(tempfile.gettempdir()) / uploaded.name
        tmp_path.write_bytes(uploaded.read())
        resume_text = parse_resume(tmp_path)
    elif pasted_text.strip():
        resume_text = pasted_text.strip()

    if resume_text:
        st.session_state["resume_text"] = resume_text

        resume_skills = extract_skills(resume_text)
        st.session_state["resume_skills"] = resume_skills

        st.text_area("Extracted text preview", resume_text[:1500], height=150, disabled=True)

        if resume_skills:
            st.markdown("**Skills detected:** " + ", ".join(resume_skills))
        else:
            st.caption("No skills from the known vocabulary were detected in this text.")

        if classifier is not None:
            proba = classifier.predict_proba([resume_text])[0]
            top_idx = proba.argsort()[::-1][:3]
            top_categories = [(classifier.classes_[i], proba[i]) for i in top_idx]

            st.markdown("**Top predicted categories:**")
            for cat, p in top_categories:
                st.write(f"- {cat} — {p:.0%}")

            st.caption(
                "⚠️ This classifier was trained on 25 broad job-family labels "
                "(HR, Designer, Information-Technology, etc.) from the Resume_25.csv "
                "dataset — there's no fine-grained label like 'Frontend Developer'. "
                "Low confidence usually means the resume doesn't map cleanly onto any "
                "single label in that taxonomy, not that the model is malfunctioning."
            )
        else:
            st.info("Train the classifier (src/models/classifier.py) to see category predictions.")

with tab_matches:
    st.subheader("Top job matches")
    resume_text = st.session_state.get("resume_text", "")
    resume_skills = st.session_state.get("resume_skills", [])
    if not resume_text:
        st.info("Upload or paste a resume in the first tab to see matches.")
    else:
        top_n = st.slider("Number of matches", 5, 30, 10)
        recs = recommender.recommend(resume_text, resume_skills=resume_skills, top_n=top_n)

        from urllib.parse import quote
        recs = recs.copy()
        recs["search_link"] = recs.apply(
            lambda r: f"https://www.google.com/search?q={quote(r['title'] + ' ' + r['company'] + ' job')}",
            axis=1,
        )
        st.caption(
            "The source datasets don't include real job posting URLs, so 'Search' "
            "opens a Google search for the title + company instead of a direct link."
        )
        st.dataframe(
            recs,
            use_container_width=True,
            column_config={
                "search_link": st.column_config.LinkColumn("Search", display_text="🔗 Search")
            },
        )

        if fit_predictor is not None and not recs.empty:
            feature_rows = [
                build_match_feature_row(
                    resume_skills=resume_skills,
                    resume_years=0,
                    job_skills=list(row.matching_skills) + list(row.missing_skills),
                    required_years=0,
                    text_similarity=row.similarity_score / 100,
                )
                for row in recs.itertuples()
            ]
            feature_df = pd.DataFrame(feature_rows)[FEATURE_COLUMNS]
            recs = recs.copy()
            recs["shortlist_probability"] = fit_predictor.predict_proba(feature_df).round(3)
            st.markdown("**Shortlist probability** (fit_predictor model)")
            st.dataframe(
                recs[["title", "company", "similarity_score", "shortlist_probability"]],
                use_container_width=True,
            )

with tab_explore:
    st.subheader("Dataset overview")
    col1, col2 = st.columns(2)
    col1.metric("Jobs loaded", len(jobs))
    col2.metric("Resumes loaded", len(resumes))

    st.markdown("**Resumes by category**")
    st.bar_chart(resumes["category"].value_counts())

    st.markdown("**Jobs by source**")
    st.bar_chart(jobs["source"].value_counts())
