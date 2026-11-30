"""Multi-page Streamlit dashboard for the AI-Powered Resume Analyzer."""

from collections import Counter
from pathlib import Path
import pandas as pd
import streamlit as st

from src.pdf_parser import extract_text_from_pdf
from src.recommender import load_jobs, recommend_jobs
from src.skills import extract_skills
from src.ui import (
    inject_custom_css,
    render_hero,
    render_job_card,
    render_skill_pills,
    render_stat_card,
)

SAMPLE_PDF_PATH = Path("data/sample_resume.pdf")


@st.cache_data
def get_job_catalog() -> list[dict[str, str]]:
    """Load and cache job postings from data/jobs.json."""
    return load_jobs()


def init_session_state() -> None:
    """Initialize shared resume and scoring state across all pages."""
    if "resume_text" not in st.session_state:
        if SAMPLE_PDF_PATH.exists():
            st.session_state["resume_text"] = extract_text_from_pdf(SAMPLE_PDF_PATH)
            st.session_state["resume_source"] = "Sample Resume (Alex Rivera)"
        else:
            st.session_state["resume_text"] = ""
            st.session_state["resume_source"] = "None"

    if "tfidf_weight" not in st.session_state:
        st.session_state["tfidf_weight"] = 0.6

    if "selected_mode" not in st.session_state:
        st.session_state["selected_mode"] = "Try Sample Resume"


def require_resume_text() -> str | None:
    """Return active resume text or prompt the user to add one first."""
    resume_text = st.session_state.get("resume_text", "").strip()
    if not resume_text:
        st.warning("No resume loaded yet. Go to **Resume Studio** to add a resume.")
        return None
    return resume_text


def page_resume_studio() -> None:
    """Page 1: Upload or load a resume and inspect extracted skills."""
    render_hero(
        "📄 AI Resume Analyzer",
        "Step 1: Add your resume below, then explore Job Matches, Custom Checks, and Career Insights in the top bar.",
    )

    modes = ["Try Sample Resume", "Upload PDF", "Paste Text"]
    mode = st.radio(
        "Choose how to load your resume",
        modes,
        index=modes.index(st.session_state["selected_mode"]),
        horizontal=True,
    )
    st.session_state["selected_mode"] = mode

    if mode == "Upload PDF":
        uploaded_file = st.file_uploader("Drop your PDF resume here", type=["pdf"])
        if uploaded_file is not None:
            try:
                st.session_state["resume_text"] = extract_text_from_pdf(uploaded_file)
                st.session_state["resume_source"] = uploaded_file.name
                st.success(f"Loaded `{uploaded_file.name}` successfully!")
            except ValueError as err:
                st.error(str(err))
    elif mode == "Paste Text":
        pasted = st.text_area(
            "Paste your resume text",
            height=180,
            placeholder="Paste your skills, projects, and experience...",
        )
        if st.button("Analyze Pasted Resume", type="primary"):
            if pasted.strip():
                st.session_state["resume_text"] = pasted.strip()
                st.session_state["resume_source"] = "Pasted Resume Text"
                st.success("Resume text updated!")
            else:
                st.warning("Please paste some text before clicking Analyze.")
    else:
        if SAMPLE_PDF_PATH.exists():
            st.session_state["resume_text"] = extract_text_from_pdf(SAMPLE_PDF_PATH)
            st.session_state["resume_source"] = "Sample Resume (Alex Rivera)"

    resume_text = require_resume_text()
    if not resume_text:
        return

    jobs = get_job_catalog()
    detected_skills = sorted(extract_skills(resume_text))
    word_count = len(resume_text.split())
    top_rec = recommend_jobs(
        resume_text,
        jobs,
        top_n=1,
        tfidf_weight=st.session_state["tfidf_weight"],
        skill_weight=1.0 - st.session_state["tfidf_weight"],
    )[0]

    st.caption(f"Active resume: **{st.session_state['resume_source']}**")

    c1, c2, c3 = st.columns(3)
    with c1:
        render_stat_card("Skills Found", str(len(detected_skills)))
    with c2:
        render_stat_card("Resume Words", str(word_count))
    with c3:
        render_stat_card("Best Match", f"{top_rec.overall_score:.0f}%")

    st.markdown("### Detected Skills")
    render_skill_pills(
        detected_skills,
        variant="info",
        empty_text="No skills from our catalog were detected yet.",
    )

    st.info(
        f"Top recommended role right now: **{top_rec.title}** ({top_rec.overall_score:.0f}% match). "
        "Click **Job Matches** in the top bar to view all ranked roles!"
    )

    with st.expander("Preview extracted resume text"):
        st.write(resume_text)


def page_job_matches() -> None:
    """Page 2: Filter and explore ranked job recommendations."""
    render_hero(
        "💼 Recommended Jobs",
        "Ranked by combining TF-IDF text similarity and exact technical skill overlap.",
    )

    resume_text = require_resume_text()
    if not resume_text:
        return

    jobs = get_job_catalog()

    col1, col2, col3 = st.columns(3)
    locations = ["All"] + sorted({job["location"] for job in jobs})
    selected_location = col1.selectbox("Work mode", locations)
    top_n = col2.slider("Max jobs", 1, len(jobs), len(jobs))
    min_score = col3.slider("Min match %", 0, 80, 0, step=5)

    with st.expander("⚙️ Adjust TF-IDF vs Skill scoring weights"):
        tfidf_weight = st.slider(
            "TF-IDF weight",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state["tfidf_weight"],
            step=0.1,
        )
        st.session_state["tfidf_weight"] = tfidf_weight
        st.caption(
            f"Current formula: **{tfidf_weight:.0%} TF-IDF** + **{1 - tfidf_weight:.0%} Exact Skills**"
        )

    filtered_jobs = (
        jobs
        if selected_location == "All"
        else [job for job in jobs if job["location"] == selected_location]
    )

    recommendations = recommend_jobs(
        resume_text,
        filtered_jobs,
        top_n=top_n,
        tfidf_weight=st.session_state["tfidf_weight"],
        skill_weight=1.0 - st.session_state["tfidf_weight"],
    )
    visible_recs = [rec for rec in recommendations if rec.overall_score >= min_score]

    if not visible_recs:
        st.info("No jobs matched your current filter settings. Try lowering Min match %.")
        return

    for rank, rec in enumerate(visible_recs, start=1):
        render_job_card(rank, rec)


def page_custom_job_check() -> None:
    """Page 3: Check resume fit against any user-pasted job posting."""
    render_hero(
        "🎯 Custom Job Checker",
        "Paste any real job description to measure your fit and see missing skills immediately.",
    )

    resume_text = require_resume_text()
    if not resume_text:
        return

    job_title = st.text_input("Job Title", value="Python Backend Developer")
    job_desc = st.text_area(
        "Paste Job Description",
        height=180,
        placeholder="Paste responsibilities, required skills, and tech stack here...",
    )

    if st.button("Check Match", type="primary", use_container_width=True):
        if not job_desc.strip():
            st.warning("Please paste a job description first.")
            return

        custom_job = [
            {
                "id": "custom",
                "title": job_title or "Custom Role",
                "company": "Target Company",
                "location": "Custom Posting",
                "level": "Any",
                "description": job_desc,
            }
        ]
        result = recommend_jobs(
            resume_text,
            custom_job,
            tfidf_weight=st.session_state["tfidf_weight"],
            skill_weight=1.0 - st.session_state["tfidf_weight"],
        )[0]
        render_job_card(1, result)


def page_career_insights() -> None:
    """Page 4: Visual comparison charts and top missing skills to learn."""
    render_hero(
        "📊 Career Insights & Skill Gaps",
        "Visual overview of how your resume scores across roles and which skills unlock the most jobs.",
    )

    resume_text = require_resume_text()
    if not resume_text:
        return

    jobs = get_job_catalog()
    recs = recommend_jobs(
        resume_text,
        jobs,
        tfidf_weight=st.session_state["tfidf_weight"],
        skill_weight=1.0 - st.session_state["tfidf_weight"],
    )

    st.subheader("Match Score Across All Roles (%)")
    score_df = pd.DataFrame(
        {
            "Role": [rec.title for rec in recs],
            "Overall Match %": [round(rec.overall_score, 1) for rec in recs],
        }
    ).set_index("Role")
    st.bar_chart(score_df)

    missing_counts = Counter(
        skill for rec in recs for skill in rec.missing_skills
    )
    st.subheader("Most In-Demand Missing Skills")
    if missing_counts:
        top_missing = missing_counts.most_common(8)
        missing_df = pd.DataFrame(
            {
                "Skill": [skill for skill, _ in top_missing],
                "Jobs Requiring It": [count for _, count in top_missing],
            }
        ).set_index("Skill")
        st.bar_chart(missing_df)

        best_next_skill, best_count = top_missing[0]
        st.success(
            f"Learning **{best_next_skill}** would boost your eligibility across **{best_count}** jobs in this catalog!"
        )
    else:
        st.success("Awesome! You already match every skill across all jobs in the catalog.")


def main() -> None:
    """Configure multi-page top navigation and render the selected page."""
    st.set_page_config(
        page_title="AI Resume Analyzer",
        page_icon="📄",
        layout="centered",
    )
    inject_custom_css()
    init_session_state()

    nav = st.navigation(
        [
            st.Page(page_resume_studio, title="Resume Studio", icon="📄", url_path="resume", default=True),
            st.Page(page_job_matches, title="Job Matches", icon="💼", url_path="jobs"),
            st.Page(page_custom_job_check, title="Custom Check", icon="🎯", url_path="custom-check"),
            st.Page(page_career_insights, title="Insights", icon="📊", url_path="insights"),
        ],
        position="top",
    )
    nav.run()


if __name__ == "__main__":
    main()
